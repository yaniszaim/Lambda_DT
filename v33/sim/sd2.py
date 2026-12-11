"""S-D2 (V33): the controllability law WITHIN a label, and Yubo's Q6.

S-D2  The market's amount of predictable alpha (alpha_sd), its factor (market) volatility and the
      label horizon are varied so that the reliability rho of each RETURN label spans a wide range
      within the label. Labels: rtg (realized return-to-go), atg (alpha-to-go = realized return minus
      the portfolio's beta x factor return, Yubo's R6), prt (planned return-to-go), and vtg. The law
      predicts achieved-vs-requested slope = rho within each label, and atg > rtg (market noise removed).
Q6    Teachers differ in market beta (a style tilt independent of skill). The factor's expected
      return in the CRISIS regime differs between training (d_tr) and deployment (d_te). R3 predicts
      the RTG slope in crisis states is negative iff d_tr*d_te < -Var(alpha)/Var(beta) (Cov = 0 here),
      and that alpha-to-go removes this regime dependence.
"""
import zlib

import numpy as np
import torch

from market import Market, solve_mv
from models import SeqPolicy, train

RISK = {'vtg'}


class Market2(Market):
    """Market with (i) the realized factor return kept in the state, (ii) a regime-dependent factor
    drift, (iii) optional teacher style tilts toward high/low-beta assets."""

    def __init__(self, p, rng):
        super().__init__(p, rng)
        self.drift = np.asarray(p.get('factor_drift', [0.0, 0.0]), float)
        self.tilt_scale = float(p.get('tilt_scale', 0.0))

    def init(self, n):
        s = super().init(n)
        s['f'] = np.zeros(n)
        return s

    def step(self, s, rng=None):
        rng = rng or self.rng
        n = len(s['regime'])
        g = self.mult[s['regime']]
        f = self.drift[s['regime']] + rng.normal(0, self.sf, n)*g
        eps = rng.normal(0, 1, (n, self.N))*self.idio*g[:, None]
        r = self.m + s['alpha'] + f[:, None]*self.beta + eps
        alpha = self.phi*s['alpha'] + np.sqrt(1-self.phi**2)*rng.normal(0, self.sa, (n, self.N))
        u = rng.random(n)
        regime = np.where(s['regime'] == 0, (u < self.p_enter).astype(int), (u >= self.p_exit).astype(int))
        z = alpha + rng.normal(0, self.sz, (n, self.N))
        ewma = 0.94*s['ewma'] + 0.06*r**2
        return r, dict(alpha=alpha, regime=regime, z=z, ewma=ewma, last=r, f=f)

    def teacher2(self, s, lam, skill, tilt, gamma0):
        n = len(s['regime'])
        risk = (self.beta - self.beta.mean())/max(np.abs(self.beta - self.beta.mean()).max(), 1e-9)
        mu_hat = self.m + np.asarray(skill).reshape(-1, 1)*self.kstar*s['z'] + \
            np.asarray(tilt).reshape(-1, 1)*self.tilt_scale*risk[None]
        gamma = gamma0*np.broadcast_to(np.asarray(lam, float), (n,))
        w = solve_mv(mu_hat, self.covariance(s), gamma, 1.0, True)
        return np.concatenate([w, 1 - w.sum(-1, keepdims=True)], -1)


def skills(rng, dispersion, size):
    lo, hi = {'none': (0.5, 0.5), 'low': (0.35, 0.65), 'high': (0.0, 1.0)}[dispersion]
    return rng.uniform(lo, hi, size)


def market_params(cfg, cell, phase='train'):
    p = dict(cfg['market'])
    p.update(cfg['sd2'].get('market', {}))
    for k in ['alpha_sd', 'factor_vol']:
        if k in cell:
            p[k] = cell[k]
    if 'd_tr' in cell:
        p['factor_drift'] = [0.0, cell['d_tr'] if phase == 'train' else cell['d_te']]
        p['tilt_scale'] = cfg['q6']['tilt_scale']
    return p


def build_panels(cfg, cell, n, rng):
    s_cfg = cfg['sd2']
    H = cell['horizon']
    L = (s_cfg['path_length']//H)*H
    lams = np.repeat(cfg['train_lambdas'], s_cfg['teachers']//len(cfg['train_lambdas']))
    M = len(lams)
    out = []
    for _ in range(n):
        mkt = Market2(market_params(cfg, cell, 'train'), rng)
        s = mkt.init(1)
        for _ in range(s_cfg['burn_in']):
            _, s = mkt.step(s)
        skill = skills(rng, cell.get('dispersion', 'high'), M)
        tilt = rng.uniform(-1, 1, M) if 'd_tr' in cell else np.zeros(M)
        feats, port, plans, fac, bw, acts, regime = [], [], [], [], [], [], []
        for t in range(L):
            k = t % H
            feats.append(mkt.features(s, extra=[np.array([(H-k)/H])])[0])
            rep = mkt.copy(s, M)
            w = mkt.teacher2(rep, lams, skill, tilt, cfg['gamma0'])
            plans.append((w[:, :-1]*(mkt.m + mkt.kstar*s['z'][0])).sum(-1))
            bw.append(w[:, :-1]@mkt.beta)
            regime.append(int(s['regime'][0]))
            r, s = mkt.step(s)
            acts.append(w)
            port.append((w[:, :-1]*r[0]).sum(-1))
            fac.append(float(s['f'][0]))
        out.append(dict(features=np.array(feats, np.float32), actions=np.stack(acts, 1).astype(np.float32),
                        port=np.stack(port, 1), plan=np.stack(plans, 1), bw=np.stack(bw, 1), fac=np.array(fac),
                        regime=np.array(regime), lam=lams, skill=skill, tilt=tilt, H=H, E=L//H))
    return out


def increments(panel, name):
    if name == 'rtg':
        return panel['port']
    if name == 'atg':
        return panel['port'] - panel['bw']*panel['fac'][None]
    if name == 'prt':
        return panel['plan']
    if name == 'vtg':
        return panel['port']**2
    raise ValueError(name)


def labels(panel, name):
    H, E = panel['H'], panel['E']
    M, L = panel['port'].shape
    inc = increments(panel, name).reshape(M, E, H)
    lab = np.flip(np.cumsum(np.flip(inc, -1), -1), -1).reshape(M, L)
    r = panel['port'].reshape(M, E, H)
    q = (r**2).sum(-1) if name in RISK else r.sum(-1)
    return lab, q


def rho_true(cfg, cell, name, rng):
    """Within-start reliability by forks: Var(part of the label the behavior controls)/Var(label)."""
    r_cfg = cfg['sd2']['rho']
    S, B, F, H = r_cfg['starts'], r_cfg['behaviors'], r_cfg['forks'], cell['horizon']
    mkt = Market2(market_params(cfg, cell, 'train'), rng)
    s = mkt.init(S)
    for _ in range(cfg['sd2']['burn_in']):
        _, s = mkt.step(s)
    lam = rng.choice(cfg['train_lambdas'], B)
    skill = skills(rng, cell.get('dispersion', 'high'), B)
    tilt = rng.uniform(-1, 1, B) if 'd_tr' in cell else np.zeros(B)
    world = mkt.copy(s, F)
    Q = np.zeros((S*F, B))
    for _ in range(H):
        rep = mkt.copy(world, B)
        w = mkt.teacher2(rep, np.tile(lam, S*F), np.tile(skill, S*F), np.tile(tilt, S*F), cfg['gamma0'])
        plan = (w[:, :-1]*np.repeat(mkt.m + mkt.kstar*world['z'], B, 0)).sum(-1).reshape(S*F, B)
        bw = (w[:, :-1]@mkt.beta).reshape(S*F, B)
        r, world = mkt.step(world)
        pr = (w[:, :-1]*np.repeat(r, B, 0)).sum(-1).reshape(S*F, B)
        if name == 'vtg':
            Q += pr**2
        elif name == 'prt':
            Q += plan
        elif name == 'atg':
            Q += pr - bw*world['f'][:, None]
        else:
            Q += pr
    Q = Q.reshape(S, F, B)
    c = Q.mean(1)
    within = Q.var(1, ddof=1).mean(1)
    var_c = c.var(1, ddof=1) - within/F
    total = Q.transpose(0, 2, 1).reshape(S, -1).var(1, ddof=1)
    return float(np.maximum(var_c, 0).mean()/total.mean())


def dataset(panels, name, context, stats=None):
    X, Y, starts = [], [], []
    labs = [labels(p, name)[0] for p in panels]
    stack = np.concatenate([l.ravel() for l in labs])
    mean, std = stats if stats else (float(stack.mean()), float(stack.std() + 1e-12))
    for p, lab in zip(panels, labs):
        M, L = lab.shape
        feats = np.repeat(p['features'][None], M, 0)
        X.append(np.concatenate([feats, ((lab-mean)/std)[..., None]], -1).astype(np.float32))
        Y.append(p['actions'])
        starts.append(np.repeat((np.arange(L)//p['H']*p['H'])[None], M, 0))
    return dict(X=np.concatenate(X), Y=np.concatenate(Y), start=np.concatenate(starts), mean=mean, std=std, context=context)


def sampler(data, batch):
    X, Y, S, C = data['X'], data['Y'], data['start'], data['context']
    n, L, F = X.shape

    def draw(rng, size=batch):
        i = rng.integers(0, n, size)
        t = rng.integers(0, L, size)
        x = np.zeros((size, C, F), np.float32)
        m = np.zeros((size, C), np.float32)
        for j in range(size):
            b = max(S[i[j], t[j]], t[j]-C+1)
            k = t[j]-b+1
            x[j, C-k:] = X[i[j], b:t[j]+1]
            m[j, C-k:] = 1
        return torch.from_numpy(x), torch.from_numpy(m), torch.from_numpy(Y[i, t])
    return draw


def evaluate(cfg, cell, name, model, data, train_panels, rng, crisis_start=False):
    """Closed loop, label-only student (as in V32 S-D): S starts x F forks x 5 requests at the 10-90%
    quantiles of the pooled training label. Achieved = realized return (variance for vtg)."""
    e_cfg = cfg['sd2']['eval']
    S, F, H, C = e_cfg['starts'], e_cfg['forks'], cell['horizon'], data['context']
    mkt = Market2(market_params(cfg, cell, 'test'), rng)
    s = mkt.init(S)
    for _ in range(cfg['sd2']['burn_in']):
        _, s = mkt.step(s)
    if crisis_start:
        s['regime'][:] = 1
    lab_all = []
    for p in train_panels:
        lab, _ = labels(p, name)
        lab_all.append(lab[:, ::p['H']].ravel())
    lab_all = np.concatenate(lab_all)
    req = np.quantile(lab_all, [.1, .3, .5, .7, .9])
    Q = len(req)
    world = mkt.copy(s, F)
    n = S*F*Q
    hist = np.zeros((n, C, data['X'].shape[-1]), np.float32)
    mask = np.zeros((n, C), np.float32)
    remaining = np.repeat(req[None], S*F, 0).ravel()
    achieved = np.zeros(n)
    for k in range(H):
        f = np.repeat(mkt.features(world, extra=[np.full(S*F, (H-k)/H)]), Q, 0)
        x = np.concatenate([f, ((remaining-data['mean'])/data['std'])[:, None]], -1).astype(np.float32)
        expected = np.repeat(mkt.m + mkt.kstar*world['z'], Q, 0)
        hist = np.roll(hist, -1, 1); mask = np.roll(mask, -1, 1)
        hist[:, -1], mask[:, -1] = x, 1
        with torch.no_grad():
            w = model(torch.from_numpy(hist), torch.from_numpy(mask)).numpy()
        r, world = mkt.step(world)
        pr = (w[:, :-1]*np.repeat(r, Q, 0)).sum(-1)
        bw = w[:, :-1]@mkt.beta
        if name == 'vtg':
            inc, out = pr**2, pr**2
        elif name == 'prt':
            inc, out = (w[:, :-1]*expected).sum(-1), pr
        elif name == 'atg':
            inc, out = pr - bw*np.repeat(world['f'], Q), pr
        else:
            inc, out = pr, pr
        remaining = remaining - inc
        achieved += out
    ach = achieved.reshape(S, F, Q).mean(1)
    rq = req - req.mean()
    slope = float((rq[None]*(ach - ach.mean(1, keepdims=True))).sum()/(S*(rq**2).sum()))
    return dict(slope=slope, requested=req.tolist(), achieved=ach.mean(0).tolist())


def beta_alpha(panels, crisis_only=False):
    """Per-teacher alpha and beta from regressing episode returns on episode factor returns (all
    teachers, as the label-only student selects among all of them), plus the training drift d_tr."""
    G, M = [], []
    for p in panels:
        H, E = p['H'], p['E']
        r = p['port'].reshape(len(p['lam']), E, H).sum(-1)
        fac = p['fac'].reshape(E, H).sum(-1)
        start_regime = p['regime'].reshape(E, H)[:, 0]
        keep = start_regime == 1 if crisis_only else np.ones(E, bool)
        G.append(r[:, keep]); M.append(fac[keep])
    G, M = np.concatenate(G, 1), np.concatenate(M)
    if len(M) < 3 or M.var() <= 0:
        return dict(var_alpha=np.nan, var_beta=np.nan, cov=np.nan, d=np.nan, episodes=int(len(M)))
    X = np.column_stack([np.ones(len(M)), M])
    coef = np.linalg.lstsq(X, G.T, rcond=None)[0]
    a, b = coef[0], coef[1]
    return dict(var_alpha=float(a.var(ddof=1)), var_beta=float(b.var(ddof=1)), cov=float(np.cov(a, b)[0, 1]),
                d=float(M.mean()), episodes=int(len(M)))


def run(cfg, task, rng_seed):
    torch.set_num_threads(1)
    cell, name = task['cell'], task['label']
    s_cfg = cfg['sd2']
    seed_key = zlib.crc32(repr(sorted(cell.items())).encode())
    data_rng = np.random.default_rng([seed_key, task['seed'], 1])
    train_panels = build_panels(cfg, cell, s_cfg['train_panels'], data_rng)
    val_panels = build_panels(cfg, cell, s_cfg['val_panels'], data_rng)
    context = min(s_cfg['context'], cell['horizon'])
    tr = dataset(train_panels, name, context)
    va = dataset(val_panels, name, context, stats=(tr['mean'], tr['std']))
    model = SeqPolicy(tr['X'].shape[-1], tr['Y'].shape[-1], 'tf', context, s_cfg['hidden'], 2, 'simplex')
    vx, vm, vy = sampler(va, 512)(np.random.default_rng(7), 2048)
    info = train(model, sampler(tr, s_cfg['batch']), lambda: ((model(vx, vm)-vy)**2).sum(-1).mean(), s_cfg['updates'], s_cfg['lr'],
                 seed=task['seed'])
    q6 = 'd_tr' in cell
    ev = evaluate(cfg, cell, name, model, tr, train_panels, np.random.default_rng([seed_key, task['seed'], 2]), crisis_start=q6)
    out = dict(task=task['id'], module=task['module'], label=name, seed=task['seed'], best_validation=info['best_validation'],
               **{k: v for k, v in cell.items()}, **ev)
    out['rho_true'] = rho_true(cfg, cell, name, np.random.default_rng([seed_key, 99]))
    if q6:
        ba = beta_alpha(train_panels, crisis_only=True)
        d_te_ep = cell['d_te']*cell['horizon']
        N = ba['var_alpha'] + (ba['d'] + d_te_ep)*ba['cov'] + ba['d']*d_te_ep*ba['var_beta']
        out.update(q6_var_alpha=ba['var_alpha'], q6_var_beta=ba['var_beta'], q6_cov=ba['cov'], q6_d_tr_episode=ba['d'],
                   q6_d_te_episode=d_te_ep, q6_N=N, q6_crisis_train_episodes=ba['episodes'],
                   q6_predicted_sign=float(np.sign(N)) if np.isfinite(N) else np.nan,
                   q6_sign_match=bool(np.sign(N) == np.sign(ev['slope'])) if np.isfinite(N) else None)
    return out
