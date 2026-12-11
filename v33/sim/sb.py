"""S-B: when does moving lambda beat holding cash? Two-fund separation predicts: for budgets below
the volatility of the best (max-Sharpe) lambda portfolio, cash on that portfolio is optimal; above
it, moving to riskier lambda helps only if risk is rewarded. Tested in three premium regimes."""
import numpy as np
import torch

from market import Market
from models import SeqPolicy, train


def make_market(cfg, regime, rng):
    p = dict(cfg['market'])
    p.update(cfg['sb']['market'])
    p['premium_slope'] = {'plus': 1.0, 'zero': 0.0, 'minus': -1.0}[regime]
    return Market(p, rng)


def build_data(cfg, mkt, n_panels, rng):
    b = cfg['sb']
    lams = np.repeat(cfg['train_lambdas'], 2)
    skills = np.tile([0.8, 1.0], len(cfg['train_lambdas']))
    X, Y = [], []
    for _ in range(n_panels):
        s = mkt.init(1)
        for _ in range(cfg['sd']['burn_in']):
            _, s = mkt.step(s)
        feats, acts = [], []
        for _ in range(b['path_length']):
            feats.append(mkt.features(s)[0])
            w = mkt.teacher(mkt.copy(s, len(lams)), lams, skills, cfg['gamma0'], total=0.95, inequality=False)
            acts.append(w)
            _, s = mkt.step(s)
        feats = np.array(feats, np.float32)
        lab = np.log10(lams)
        X.append(np.concatenate([np.repeat(feats[None], len(lams), 0),
                                 np.repeat(lab[:, None, None], len(feats), 1)], -1))
        Y.append(np.stack(acts, 1))
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)


def sampler(X, Y, C, batch):
    n, L, F = X.shape

    def draw(rng, size=batch):
        i, t = rng.integers(0, n, size), rng.integers(0, L, size)
        x = np.zeros((size, C, F), np.float32)
        m = np.zeros((size, C), np.float32)
        for j in range(size):
            b = max(0, t[j]-C+1)
            k = t[j]-b+1
            x[j, C-k:] = X[i[j], b:t[j]+1]
            m[j, C-k:] = 1
        return torch.from_numpy(x), torch.from_numpy(m), torch.from_numpy(Y[i, t])
    return draw


def targets(cfg, mkt, model, worlds, steps, rng):
    """Policy weights for every dense lambda along common paths (lambda-only: no path dependence)."""
    lams = np.array(cfg['dense_lambdas'])
    G, C = len(lams), cfg['sb']['context']
    s = mkt.init(worlds)
    for _ in range(cfg['sd']['burn_in']):
        _, s = mkt.step(s)
    n = worlds*G
    hist = np.zeros((n, C, mkt.features(s).shape[1]+1), np.float32)
    mask = np.zeros((n, C), np.float32)
    W = np.zeros((worlds, steps, G, mkt.N+1), np.float32)
    T = np.zeros_like(W)
    R = np.zeros((worlds, steps, mkt.N+1), np.float32)
    lab = np.tile(np.log10(lams), worlds)
    for t in range(steps):
        f = np.repeat(mkt.features(s), G, 0)
        hist = np.roll(hist, -1, 1)
        mask = np.roll(mask, -1, 1)
        hist[:, -1] = np.concatenate([f, lab[:, None]], -1)
        mask[:, -1] = 1
        with torch.no_grad():
            W[:, t] = model(torch.from_numpy(hist), torch.from_numpy(mask)).numpy().reshape(worlds, G, -1)
        T[:, t] = mkt.teacher(mkt.copy(s, G), np.tile(lams, worlds), np.ones(n), cfg['gamma0'],
                              total=0.95, inequality=False).reshape(worlds, G, -1)
        r, s = mkt.step(s)
        R[:, t, :-1] = r
    return W, T, R


def portfolio_returns(W, R):
    return np.einsum('wtgi,wti->wtg', W, R)            # (worlds, steps, G)


def interp(P, lams, lam):
    """Return path for a (possibly off-grid) lambda per (world, step): linear in log-lambda."""
    x = np.log(lams)
    v = np.clip(np.log(lam), x[0], x[-1])
    j = np.clip(np.searchsorted(x, v)-1, 0, len(x)-2)
    a = (v-x[j])/(x[j+1]-x[j])
    return j, a


def replay(cfg, P, lams, budget, mode, lam_star):
    """Exact closed-loop replay of one controller on portfolio return paths P (worlds, steps, G).
    V33 fix: the state is NOT clipped at the safe (all-cash) end, so every excess loss stays on the
    record, as the conformal bound requires; actions saturate at all cash. Mode suffix '_clipped'
    reproduces the V32 behaviour for comparison."""
    c = cfg['controllers']
    eta, cap = c['eta_variance'], c['variance_cap']
    clipped = mode.endswith('_clipped')
    mode = mode.replace('_clipped', '')
    worlds, steps, _ = P.shape
    lmin, lmax = lams[0], lams[-1]
    span = np.log(lam_star/lmin)
    if mode == 'lambda_cash':
        u = np.full(worlds, np.log(c['start_lambda'])); lo, hi = np.log(lmin), np.log(lmax)+c['cash_extension']
    elif mode == 'two_fund':
        u = np.ones(worlds); lo, hi = 0.0, 1.0+span
    else:
        u = np.ones(worlds); lo, hi = 0.0, 1.0
    width = hi-lo
    out = np.zeros((worlds, steps))
    L = np.zeros((worlds, steps))
    for t in range(steps):
        if mode == 'lambda_cash':
            lam = np.exp(np.minimum(u, np.log(lmax))); cash = np.clip((u-np.log(lmax))/c['cash_extension'], 0, 1)
        elif mode == 'two_fund':
            lam = np.where(u > 1, lam_star*np.exp(-np.maximum(u-1, 0)), lam_star); cash = np.clip(1-u, 0, 1)
        elif mode == 'cash_only':
            lam = np.full(worlds, lam_star); cash = np.clip(1-u, 0, 1)
        elif mode == 'cash_only_lmin':
            lam = np.full(worlds, lmin); cash = np.clip(1-u, 0, 1)
        else:  # fixed
            lam = np.full(worlds, lam_star); cash = np.zeros(worlds)
        j, a = interp(P, lams, lam)
        pr = (1-a)*P[np.arange(worlds), t, j] + a*P[np.arange(worlds), t, j+1]
        r = (1-cash)*pr
        out[:, t] = r
        loss = np.minimum(r**2/(budget**2/252), cap)
        L[:, t] = loss
        if mode == 'lambda_cash':
            u = u + eta*(loss-1)
            u = np.clip(u, lo, hi) if clipped else np.maximum(u, lo)
        elif mode != 'fixed':
            u = u - eta*(loss-1)
            u = np.clip(u, lo, hi) if clipped else np.minimum(u, hi)
    return out, L, width


def run(cfg, task, seed):
    torch.set_num_threads(1)
    rng = np.random.default_rng([seed, 11])
    b = cfg['sb']
    mkt = make_market(cfg, task['regime'], np.random.default_rng([seed, 5]))
    X, Y = build_data(cfg, mkt, b['train_panels'], rng)
    Xv, Yv = build_data(cfg, mkt, 1, rng)
    model = SeqPolicy(X.shape[-1], Y.shape[-1], 'tf', b['context'], cfg['sd']['hidden'], 2, 'simplex', fixed_cash=0.05)
    vx, vm, vy = sampler(Xv, Yv, b['context'], 2048)(np.random.default_rng(3))
    train(model, sampler(X, Y, b['context'], cfg['sd']['batch']), lambda: ((model(vx, vm)-vy)**2).sum(-1).mean(),
          b['updates'], cfg['sd']['lr'], seed=seed)
    lams = np.array(cfg['dense_lambdas'])
    rows = []
    Wv, Tv, Rv = targets(cfg, mkt, model, 1, b['validation_steps'], np.random.default_rng([seed, 21]))
    Wt, Tt, Rt = targets(cfg, mkt, model, b['test_worlds'], b['test_steps'], np.random.default_rng([seed, 22]))
    for family in ['student', 'teacher']:
        Pv = portfolio_returns(Wv if family == 'student' else Tv, Rv)[0]       # (steps, G)
        sharpe = Pv.mean(0)/Pv.std(0)
        star = int(np.argmax(sharpe))
        lam_star, vol_star = lams[star], Pv[:, star].std()*np.sqrt(252)
        P = portfolio_returns(Wt if family == 'student' else Tt, Rt)
        fixed_curve = [(float(lams[g]), float(P[..., g].std()*np.sqrt(252)), float(P[..., g].mean()*252)) for g in range(len(lams))]
        for mult in b['budget_multiples']:
            budget = mult*vol_star
            for mode in ['fixed', 'cash_only', 'two_fund', 'lambda_cash', 'cash_only_lmin',
                         'cash_only_clipped', 'two_fund_clipped', 'lambda_cash_clipped']:
                r, L, width = replay(cfg, P, lams, budget, mode, lam_star)
                eta, cap = cfg['controllers']['eta_variance'], cfg['controllers']['variance_cap']
                rows.append(dict(regime=task['regime'], seed=seed, family=family, budget_multiple=mult,
                                 budget=budget, lam_star=lam_star, vol_star=vol_star, mode=mode,
                                 rms_vol=float(np.sqrt((r**2).mean()*252)), ann_return=float(r.mean()*252),
                                 sharpe=float(r.mean()/r.std()*np.sqrt(252)),
                                 mean_loss=float(L.mean()), guarantee_bound=1+(width+eta*cap)/(eta*r.shape[1]),
                                 within_guarantee=bool((L.mean(1) <= 1+(width+eta*cap)/(eta*r.shape[1])).all())))
        rows.append(dict(regime=task['regime'], seed=seed, family=family, mode='frontier', frontier=fixed_curve,
                         lam_star=lam_star, vol_star=vol_star))
    return dict(task=task['id'], rows=rows)
