"""S-D: controllability law. Does a conditioning label's achieved-vs-requested slope equal its
reliability rho (Section 2.3, P2)? Four labels: lambda (intent, risk), planned return-to-go
(intent, return: the ex-ante expected return of the teacher's own trades, decremented by expected
rather than realized returns), realized variance-to-go (outcome, risk), return-to-go (outcome, return)."""
import numpy as np
import torch

from market import Market
from models import SeqPolicy, train

RISK_LABELS = {'lam', 'vtg'}


def cell_params(cfg, cell):
    p = dict(cfg['market'])
    p['noise'] = cell['noise']
    return p


def cell_seed(cell):
    import zlib
    return zlib.crc32(f"{cell['dispersion']}|{cell['persistence']}|{cell['noise']}|{cell['horizon']}".encode())


def draw_skill(rng, dispersion, size):
    lo, hi = {'none': (0.5, 0.5), 'low': (0.35, 0.65), 'high': (0.0, 1.0)}[dispersion]
    return rng.uniform(lo, hi, size)


def build_panels(cfg, cell, n_panels, rng):
    """Teachers share each panel's market path (like the historical teacher bank)."""
    p = cell_params(cfg, cell)
    s_cfg = cfg['sd']
    H, L, M = cell['horizon'], s_cfg['path_length'], s_cfg['teachers']
    L = (L//H)*H
    lams = np.repeat(cfg['train_lambdas'], M//len(cfg['train_lambdas']))
    M = len(lams)
    out = []
    for _ in range(n_panels):
        mkt = Market(p, rng)
        s = mkt.init(1)
        for _ in range(s_cfg['burn_in']):
            _, s = mkt.step(s)
        feats, rets, acts, plans = [], [], [], []
        E = L//H
        skill_fixed = draw_skill(rng, cell['dispersion'], M)
        skill_ep = draw_skill(rng, cell['dispersion'], (M, E)) if cell['persistence'] == 0 else np.repeat(skill_fixed[:, None], E, 1)
        for t in range(L):
            e, k = t//H, t % H
            time_left = (H-k)/H
            feats.append(mkt.features(s, extra=[np.array([time_left])])[0])
            rep = mkt.copy(s, M)
            w = mkt.teacher(rep, lams, skill_ep[:, e], cfg['gamma0'])
            plans.append((w[:, :-1]*(mkt.m + mkt.kstar*s['z'][0])).sum(-1))
            r, s = mkt.step(s)
            acts.append(w)
            rets.append((w[:, :-1]*r[0]).sum(-1))
        feats = np.array(feats, np.float32)
        acts = np.stack(acts, 1).astype(np.float32)        # (M, L, N+1)
        port = np.stack(rets, 1)                          # (M, L) portfolio returns
        out.append(dict(features=feats, actions=acts, port=port, plan=np.stack(plans, 1), lam=lams, skill=skill_ep, H=H, E=E))
    return out


def labels(panel, name):
    """Per-step conditioning label (M, L) and episode-level outcome Q (M, E)."""
    H, E = panel['H'], panel['E']
    M, L = panel['port'].shape
    r = panel['port'].reshape(M, E, H)
    q_ret, q_var = r.sum(-1), (r**2).sum(-1)
    if name == 'lam':
        lab = np.repeat(np.log10(panel['lam'])[:, None], L, 1)
    elif name == 'prt':
        pl = panel['plan'].reshape(M, E, H)
        lab = np.flip(np.cumsum(np.flip(pl, -1), -1), -1).reshape(M, L)
    elif name == 'rtg':
        lab = np.flip(np.cumsum(np.flip(r, -1), -1), -1).reshape(M, L)
    else:
        lab = np.flip(np.cumsum(np.flip(r**2, -1), -1), -1).reshape(M, L)
    q = q_var if name in RISK_LABELS else q_ret
    return lab, q


def rho_estimate(panels, name):
    """The historical (V31) estimator: share of outcome variance that persists into the next episode."""
    vals = []
    for panel in panels:
        _, q = labels(panel, name)
        total = q.var()
        D = q - q.mean(0, keepdims=True)
        if q.shape[1] < 2 or total <= 0:
            continue
        vals.append(np.mean([np.mean(D[:, e]*D[:, e+1]) for e in range(q.shape[1]-1)])/total)
    return float(np.mean(vals)) if vals else float('nan')


def rho_true(cfg, cell, name, rng):
    """Within-start reliability of a to-go label: Var(controllable part)/Var(label), by forks."""
    p = cell_params(cfg, cell)
    r_cfg = cfg['sd']['rho']
    S, B, F, H = r_cfg['starts'], r_cfg['behaviors'], r_cfg['forks'], cell['horizon']
    mkt = Market(p, rng)
    s = mkt.init(S)
    for _ in range(cfg['sd']['burn_in']):
        _, s = mkt.step(s)
    lam = rng.choice(cfg['train_lambdas'], B)
    skill = draw_skill(rng, cell['dispersion'], B)
    world = mkt.copy(s, F)                                     # (S*F)
    Q = np.zeros((S*F, B))
    for _ in range(H):
        rep = mkt.copy(world, B)                               # (S*F*B)
        w = mkt.teacher(rep, np.tile(lam, S*F), np.tile(skill, S*F), cfg['gamma0'])
        plan = (w[:, :-1]*np.repeat(mkt.m + mkt.kstar*world['z'], B, 0)).sum(-1).reshape(S*F, B)
        r, world = mkt.step(world)
        pr = (w[:, :-1]*np.repeat(r, B, 0)).sum(-1).reshape(S*F, B)
        Q += pr**2 if name in RISK_LABELS else (plan if name == 'prt' else pr)
    Q = Q.reshape(S, F, B)
    c = Q.mean(1)                                               # (S, B)
    within = Q.var(1, ddof=1).mean(1)                           # mean over behaviors of fork variance, (S,)
    var_c = c.var(1, ddof=1) - within/F
    total = Q.transpose(0, 2, 1).reshape(S, -1).var(1, ddof=1)
    return float(np.maximum(var_c, 0).mean()/total.mean())


def expected_outcome(cfg, cell, name, values, rng):
    """E[Q | label value] for an INTENT label, by simulating teachers with that label (the other
    behaviour attribute drawn from its distribution) over many starts and forked futures."""
    p = cell_params(cfg, cell)
    r_cfg = cfg['sd']['mapping']
    S, B, F, H = r_cfg['starts'], r_cfg['behaviors'], r_cfg['forks'], cell['horizon']
    mkt = Market(p, rng)
    s = mkt.init(S)
    for _ in range(cfg['sd']['burn_in']):
        _, s = mkt.step(s)
    V = len(values)
    if name == 'lam':
        lam = np.repeat(10**np.asarray(values), B)
        skill = np.tile(draw_skill(rng, cell['dispersion'], B), V)
    else:
        lam = np.tile(rng.choice(cfg['train_lambdas'], B), V)
        skill = np.repeat(np.asarray(values), B)
    world = mkt.copy(s, F)
    Q = np.zeros((S*F, V*B))
    for _ in range(H):
        rep = mkt.copy(world, V*B)
        w = mkt.teacher(rep, np.tile(lam, S*F), np.tile(skill, S*F), cfg['gamma0'])
        r, world = mkt.step(world)
        pr = (w[:, :-1]*np.repeat(r, V*B, 0)).sum(-1).reshape(S*F, V*B)
        Q += pr**2 if name in RISK_LABELS else pr
    return Q.reshape(S*F, V, B).mean((0, 2))


def dataset(panels, name, context, stats=None):
    X, Y, starts = [], [], []
    labs = [labels(panel, name)[0] for panel in panels]
    stack = np.concatenate([l.ravel() for l in labs])
    mean, std = stats if stats else (float(stack.mean()), float(stack.std() + 1e-12))
    for panel, lab in zip(panels, labs):
        M, L = lab.shape
        feats = np.repeat(panel['features'][None], M, 0)
        X.append(np.concatenate([feats, ((lab-mean)/std)[..., None]], -1).astype(np.float32))
        Y.append(panel['actions'])
        starts.append(np.repeat((np.arange(L)//panel['H']*panel['H'])[None], M, 0))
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


def evaluate(cfg, cell, name, model, data, train_panels, rng):
    """Closed loop: S starts x F forks x Q requests, common shocks across requests."""
    p = cell_params(cfg, cell)
    e_cfg = cfg['sd']['eval']
    S, F, H, C = e_cfg['starts'], e_cfg['forks'], cell['horizon'], data['context']
    mkt = Market(p, rng)
    s = mkt.init(S)
    for _ in range(cfg['sd']['burn_in']):
        _, s = mkt.step(s)
    # Requests and their meaning in outcome units (Q).
    lab_all, q_all = [], []
    for panel in train_panels:
        lab, q = labels(panel, name)
        lab_all.append(lab[:, ::panel['H']].ravel())             # label at each episode start
        q_all.append(q.ravel())
    lab_all, q_all = np.concatenate(lab_all), np.concatenate(q_all)
    if name == 'lam':
        req_lab = np.log10(np.array(cfg['train_lambdas']))
        req_q = expected_outcome(cfg, cell, name, req_lab, np.random.default_rng([cell_seed(cell), 77]))
    else:
        req_lab = np.quantile(lab_all, [.1, .3, .5, .7, .9])
        req_q = req_lab.copy()
    Q = len(req_lab)
    world = mkt.copy(s, F)                                       # S*F base worlds
    n = S*F*Q
    hist = np.zeros((n, C, data['X'].shape[-1]), np.float32)
    mask = np.zeros((n, C), np.float32)
    remaining = np.repeat(req_lab[None], S*F, 0).ravel()          # request per (world, q)
    achieved = np.zeros(n)
    for k in range(H):
        f = mkt.features(world, extra=[np.full(S*F, (H-k)/H)])
        f = np.repeat(f, Q, 0)
        cond = remaining if name in ('rtg', 'vtg', 'prt') else np.repeat(req_lab[None], S*F, 0).ravel()
        expected = np.repeat(mkt.m + mkt.kstar*world['z'], Q, 0)
        x = np.concatenate([f, ((cond-data['mean'])/data['std'])[:, None]], -1).astype(np.float32)
        hist = np.roll(hist, -1, 1)
        mask = np.roll(mask, -1, 1)
        hist[:, -1], mask[:, -1] = x, 1
        with torch.no_grad():
            w = model(torch.from_numpy(hist), torch.from_numpy(mask)).numpy()
        r, world = mkt.step(world)
        pr = (w[:, :-1]*np.repeat(r, Q, 0)).sum(-1)
        inc = pr**2 if name in RISK_LABELS else pr
        achieved += inc
        if name in ('rtg', 'vtg'):
            remaining = remaining - inc
        elif name == 'prt':
            remaining = remaining - (w[:, :-1]*expected).sum(-1)
    ach = achieved.reshape(S, F, Q).mean(1)                       # (S, Q)
    rq = req_q - req_q.mean()
    slope = float((rq[None]*(ach - ach.mean(1, keepdims=True))).sum()/(S*(rq**2).sum()))
    return dict(slope=slope, requested_q=req_q.tolist(), achieved_q=ach.mean(0).tolist())


def run(cfg, task, rng_seed):
    torch.set_num_threads(1)
    rng = np.random.default_rng(rng_seed)
    cell, name = task['cell'], task['label']
    s_cfg = cfg['sd']
    # Market/teacher data depend on the cell and seed only, so all labels of a cell+seed share them.
    data_rng = np.random.default_rng([task['cell_index'], task['seed'], 1])
    train_panels = build_panels(cfg, cell, s_cfg['train_panels'], data_rng)
    val_panels = build_panels(cfg, cell, s_cfg['val_panels'], data_rng)
    context = min(s_cfg['context'], cell['horizon'])
    tr = dataset(train_panels, name, context)
    va = dataset(val_panels, name, context, stats=(tr['mean'], tr['std']))
    model = SeqPolicy(tr['X'].shape[-1], tr['Y'].shape[-1], 'tf', context, s_cfg['hidden'], 2, 'simplex')
    draw_tr = sampler(tr, s_cfg['batch'])
    draw_va = sampler(va, 512)
    val_rng = np.random.default_rng(7)
    vx, vm, vy = draw_va(val_rng, 2048)
    info = train(model, draw_tr, lambda: ((model(vx, vm)-vy)**2).sum(-1).mean(), s_cfg['updates'], s_cfg['lr'],
                 seed=task['seed'])
    ev = evaluate(cfg, cell, name, model, tr, train_panels, rng)
    out = dict(task=task['id'], label=name, kind='outcome' if name in ('rtg', 'vtg') else 'intent',
               quantity='risk' if name in RISK_LABELS else 'return', **{k: cell[k] for k in cell},
               seed=task['seed'], best_validation=info['best_validation'], **ev)
    if name in ('rtg', 'vtg', 'prt'):
        out['rho_true'] = rho_true(cfg, cell, name, np.random.default_rng([task['cell_index'], 99]))
    if name in ('rtg', 'vtg'):
        out['rho_estimator'] = rho_estimate(train_panels, name)
    return out
