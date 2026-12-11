"""S-F: trading costs with a known optimum (Garleanu-Pedersen linear-quadratic setting).
Per-step objective: x'Bf - gamma/2 x'Sx - 1/2 dx'(kappa*gamma*S)dx with AR(1) signals f.
The exact optimal policy x_t = Kx x_{t-1} + Kf f_t comes from iterating the Riccati recursion.
Compares (lambda,kappa)-conditioned students with/without previous holdings, Transformer vs MLP,
one DAgger round, and a lambda-only student executed with a partial-adjustment rule."""
import numpy as np
import torch

from models import SeqPolicy, train


def theta_random_walk(ratio):
    """Optimal partial-adjustment rate toward a random-walk aim when trading cost = ratio x risk cost
    (derived from the scalar Bellman equation with no discounting); used by the historical H2 teachers."""
    ratio = np.asarray(ratio, float)
    v = (-1 + np.sqrt(1 + 4*ratio))/2
    return (1 + v)/(1 + v + ratio)


def lq(gamma, kappa, S, B, Phi, delta, iters=20000, tol=1e-12):
    N, K = B.shape
    Lam = kappa*gamma*S
    P = np.zeros((N+K, N+K))
    Sx = np.hstack([np.eye(N), np.zeros((N, K))])
    Sf = np.hstack([np.zeros((K, N)), np.eye(K)])
    for _ in range(iters):
        Pxx, Pxf = P[:N, :N], P[:N, N:]
        A = gamma*S + Lam - delta*Pxx
        Kx = np.linalg.solve(A, Lam)
        Kf = np.linalg.solve(A, B + delta*Pxf@Phi)
        G = np.hstack([Kx, Kf])
        H = np.vstack([G, Phi@Sf])
        M = (G.T@B@Sf + (G.T@B@Sf).T) - gamma*G.T@S@G - (G-Sx).T@Lam@(G-Sx)
        newP = M + delta*H.T@P@H
        if np.abs(newP-P).max() < tol:
            P = newP
            break
        P = newP
    return Kx, Kf


class LQMarket:
    def __init__(self, cfg, rng):
        f = cfg['sf']
        N, K = f['assets'], 2
        b = np.linspace(0.6, 1.4, N)
        self.S = f['vol']**2*(np.outer(b, b) + np.diag(np.linspace(0.5, 1.5, N)))
        B = np.stack([np.where(np.arange(N) % 2 == 0, 1.0, -1.0), np.linspace(-1, 1, N)], 1)
        self.B = B/np.sqrt((B**2).sum(1, keepdims=True))*f['mu_sd']
        self.phi = np.array(f['phi'])
        self.Phi = np.diag(self.phi)
        self.delta = f['delta']
        self.N, self.K = N, K
        self.rng = rng
        self.chol = np.linalg.cholesky(self.S)

    def signals(self, n, T, rng):
        f = np.zeros((n, T, self.K))
        f[:, 0] = rng.normal(size=(n, self.K))
        for t in range(1, T):
            f[:, t] = self.phi*f[:, t-1] + np.sqrt(1-self.phi**2)*rng.normal(size=(n, self.K))
        noise = rng.normal(size=(n, T, self.N))@self.chol.T
        r = np.einsum('ik,ntk->nti', self.B, f) + noise
        return f, r

    def utility(self, x, x_prev, f, gamma, kappa):
        mu = f@self.B.T
        dx = x - x_prev
        return (x*mu).sum(-1) - 0.5*gamma*np.einsum('ni,ij,nj->n', x, self.S, x) \
            - 0.5*kappa*gamma*np.einsum('ni,ij,nj->n', dx, self.S, dx)


def feat(m, f, x_prev, r_last, gamma, kappa, use_prev, use_kappa=True):
    """Scaled inputs; positions enter as gamma*x (risk-adjusted)."""
    n = len(f)
    cols = [f, r_last/np.sqrt(np.diag(m.S))]
    if use_prev:
        cols.append(x_prev*gamma[:, None]/m.scale)
    cols.append(np.log(gamma)[:, None])
    if use_kappa:
        cols.append(np.log1p(kappa)[:, None])
    return np.concatenate(cols, -1).astype(np.float32)


def rollout_teacher(m, gamma, kappa, n, T, rng, explore):
    Kx, Kf = m.policies[(gamma, kappa)]
    f, r = m.signals(n, T, rng)
    x = np.zeros((n, m.N))
    xs_prev, xs_opt, fs, rl = [], [], [], []
    r_last = np.zeros((n, m.N))
    for t in range(T):
        opt = x@Kx.T + f[:, t]@Kf.T
        xs_prev.append(x.copy()); xs_opt.append(opt); fs.append(f[:, t]); rl.append(r_last)
        x = opt + rng.normal(0, explore*m.scale/gamma, opt.shape)
        r_last = r[:, t]
    return np.stack(fs, 1), np.stack(xs_prev, 1), np.stack(xs_opt, 1), np.stack(rl, 1)


def build(m, cfg, rng, kappas, use_prev, use_kappa):
    s = cfg['sf']
    X, Y = [], []
    for g in s['gammas']:
        for k in kappas:
            f, xp, xo, rl = rollout_teacher(m, g, k, s['train_paths'], s['path_length'], rng, s['explore'])
            n, T = f.shape[:2]
            gam, kap = np.full(n*T, g, float), np.full(n*T, k, float)
            x = feat(m, f.reshape(n*T, -1), xp.reshape(n*T, -1), rl.reshape(n*T, -1), gam, kap, use_prev, use_kappa)
            X.append(x.reshape(n, T, -1)); Y.append((xo*g/m.scale).astype(np.float32))
    return np.concatenate(X), np.concatenate(Y)


def sampler(X, Y, C, batch):
    n, T, F = X.shape

    def draw(rng, size=batch):
        i, t = rng.integers(0, n, size), rng.integers(0, T, size)
        x = np.zeros((size, C, F), np.float32)
        mk = np.zeros((size, C), np.float32)
        for j in range(size):
            b = max(0, t[j]-C+1)
            k = t[j]-b+1
            x[j, C-k:] = X[i[j], b:t[j]+1]
            mk[j, C-k:] = 1
        return torch.from_numpy(x), torch.from_numpy(mk), torch.from_numpy(Y[i, t])
    return draw


def closed_loop(m, model, gamma, kappa, f, r, C, use_prev, use_kappa, rule=None, record=False):
    """Run a student in closed loop; rule=theta for the lambda-only + partial-adjustment baseline.
    With record=True also returns the visited input sequences Z (n,T,F), holdings XP and signals."""
    n, T, _ = f.shape
    x = np.zeros((n, m.N))
    r_last = np.zeros((n, m.N))
    hist = mask = None
    U, Z, XP = [], [], []
    gam, kap = np.full(n, gamma, float), np.full(n, kappa, float)
    for t in range(T):
        z = feat(m, f[:, t], x, r_last, gam, kap, use_prev, use_kappa)
        if hist is None:
            hist = np.zeros((n, C, z.shape[1]), np.float32); mask = np.zeros((n, C), np.float32)
        hist = np.roll(hist, -1, 1); mask = np.roll(mask, -1, 1)
        hist[:, -1], mask[:, -1] = z, 1
        if record:
            Z.append(z); XP.append(x.copy())
        with torch.no_grad():
            y = model(torch.from_numpy(hist), torch.from_numpy(mask)).numpy()
        new = y*m.scale/gamma
        if rule is not None:
            new = x + rule*(new - x)
        U.append(m.utility(new, x, f[:, t], gamma, kappa))
        x, r_last = new, r[:, t]
    U = np.stack(U, 1)
    if record:
        return U, (np.stack(Z, 1), np.stack(XP, 1))
    return U, None


def run(cfg, task, seed):
    torch.set_num_threads(1)
    s = cfg['sf']
    rng = np.random.default_rng([seed, 41])
    m = LQMarket(cfg, rng)
    m.scale = s['mu_sd']/(s['vol']**2)
    m.policies = {(g, k): lq(g, k, m.S, m.B, m.Phi, m.delta) for g in s['gammas'] for k in s['kappas']}
    arm = task['arm']
    use_prev = arm in ('tf_prev', 'mlp_prev', 'tf_prev_dagger')
    use_kappa = arm != 'lam_rule'
    kappas = [0.0] if arm == 'lam_rule' else s['kappas']
    X, Y = build(m, cfg, rng, kappas, use_prev, use_kappa)
    Xv, Yv = build(m, cfg, np.random.default_rng([seed, 42]), kappas, use_prev, use_kappa)
    C = s['context']
    model = SeqPolicy(X.shape[-1], m.N, 'mlp' if arm == 'mlp_prev' else 'tf', C, cfg['sd']['hidden'], 2, 'linear')
    vx, vm, vy = sampler(Xv, Yv, C, 2048)(np.random.default_rng(5))
    val = lambda: ((model(vx, vm)-vy)**2).sum(-1).mean()
    train(model, sampler(X, Y, C, cfg['sd']['batch']), val, s['updates'], cfg['sd']['lr'], seed=seed)
    if arm == 'tf_prev_dagger':
        # One DAgger round: relabel the states the student itself visits with the optimal action there.
        DX, DY = [X], [Y]
        for g in s['gammas']:
            for k in s['kappas']:
                f, r = m.signals(s['train_paths'], s['path_length'], np.random.default_rng([seed, 43, int(g), int(10*k)]))
                _, (Z, XP) = closed_loop(m, model, g, k, f, r, C, use_prev, use_kappa, record=True)
                Kx, Kf = m.policies[(g, k)]
                DX.append(Z.astype(np.float32))
                DY.append(((XP@Kx.T + f@Kf.T)*g/m.scale).astype(np.float32))
        train(model, sampler(np.concatenate(DX), np.concatenate(DY), C, cfg['sd']['batch']), val,
              s['updates']//2, cfg['sd']['lr']/3, seed=seed+1)
    rows = []
    for g in s['gammas']:
        for k in s['kappas']:
            f, r = m.signals(s['test_paths'], s['test_length'], np.random.default_rng([seed, 44, int(g), int(10*k)]))
            Kx, Kf = m.policies[(g, k)]
            x = np.zeros((len(f), m.N)); Uo = []
            for t in range(f.shape[1]):
                new = x@Kx.T + f[:, t]@Kf.T
                Uo.append(m.utility(new, x, f[:, t], g, k)); x = new
            Uo = np.stack(Uo, 1)[:, s['burn_in']:].mean()
            rule = None
            if arm == 'lam_rule':
                fv, rv = m.signals(s['train_paths'], s['test_length'], np.random.default_rng([seed, 45, int(g), int(10*k)]))
                scores = {th: closed_loop(m, model, g, k, fv, rv, C, False, False, rule=th)[0][:, s['burn_in']:].mean()
                          for th in s['rule_thetas']}
                rule = max(scores, key=scores.get)
            U, _ = closed_loop(m, model, g, k, f, r, C, use_prev, use_kappa, rule=rule)
            U = U[:, s['burn_in']:].mean()
            Kx_scalar = float(np.trace(Kx)/m.N)
            rows.append(dict(arm=arm, seed=seed, gamma=g, kappa=k, utility=float(U), utility_optimal=float(Uo),
                             efficiency=float(U/Uo) if Uo > 0 else float('nan'), rule_theta=rule,
                             optimal_trade_rate=1-Kx_scalar, theta_formula=float(theta_random_walk(k))))
    return dict(task=task['id'], rows=rows)
