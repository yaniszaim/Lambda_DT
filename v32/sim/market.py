"""Shared synthetic market: one factor with calm/crisis regimes, heterogeneous assets, persistent
signals observed with noise, and cash. Vectorized over many parallel 'worlds'."""
import numpy as np


def project_simplex(v, total=1.0, inequality=False):
    """Row-wise Euclidean projection onto {w >= 0, sum w = total} (or <= total if inequality)."""
    v = np.asarray(v, float)
    if inequality:
        clipped = np.maximum(v, 0)
        inside = clipped.sum(-1) <= total
        out = project_simplex(v, total, False)
        out[inside] = clipped[inside]
        return out
    n = v.shape[-1]
    u = -np.sort(-v, axis=-1)
    css = np.cumsum(u, -1) - total
    idx = np.arange(1, n+1)
    cond = u - css/idx > 0
    rho = n - 1 - np.argmax(cond[..., ::-1], axis=-1)
    theta = css[np.arange(len(v)), rho]/(rho+1)
    return np.maximum(v - theta[:, None], 0)


def solve_mv(mu, cov, gamma, total=1.0, inequality=True, iters=150, w0=None):
    """max mu'w - gamma/2 w'Cov w  s.t. w >= 0, sum w (<)= total. mu (B,N), cov (B,N,N), gamma (B,)."""
    B, N = mu.shape
    gamma = np.broadcast_to(np.asarray(gamma, float), (B,))
    L = gamma*np.linalg.eigvalsh(cov)[:, -1] + 1e-12
    step = 1.0/L
    w = np.full((B, N), total/N) if w0 is None else w0.copy()
    for _ in range(iters):
        grad = mu - gamma[:, None]*np.einsum('bij,bj->bi', cov, w)
        w = project_simplex(w + step[:, None]*grad, total, inequality)
    return w


class Market:
    def __init__(self, p, rng):
        self.N = p['assets']
        self.beta = np.linspace(p['beta'][0], p['beta'][1], self.N)
        self.idio = np.linspace(p['idio'][0], p['idio'][1], self.N)*p.get('noise', 1.0)
        self.sf = p['factor_vol']
        self.mult = np.array([1.0, p['crisis_mult']])
        self.p_enter, self.p_exit = p['p_crisis'], p['p_calm']
        risk = self.beta - self.beta.mean()
        self.m = p['premium']*(1 + p.get('premium_slope', 1.0)*risk/np.maximum(np.abs(risk).max(), 1e-9)) \
            if p.get('premium_mode', 'slope') == 'slope' else np.full(self.N, p['premium'])
        self.phi, self.sa, self.sz = p['alpha_phi'], p['alpha_sd'], p['signal_noise']
        self.kstar = self.sa**2/(self.sa**2 + self.sz**2)
        self.cov = np.stack([(m**2)*(self.sf**2*np.outer(self.beta, self.beta) + np.diag(self.idio**2)) for m in self.mult])
        self.rng = rng

    def init(self, n):
        rng = self.rng
        s = dict(alpha=rng.normal(0, self.sa, (n, self.N)), regime=(rng.random(n) < self.p_enter/(self.p_enter+self.p_exit)).astype(int))
        s['z'] = s['alpha'] + rng.normal(0, self.sz, (n, self.N))
        vol = np.sqrt(np.diagonal(self.cov[s['regime']], axis1=1, axis2=2))
        s['ewma'] = vol**2
        s['last'] = np.zeros((n, self.N))
        return s

    def copy(self, s, reps=1):
        return {k: np.repeat(v, reps, axis=0) for k, v in s.items()}

    def mean(self, s):
        return self.m + s['alpha']

    def covariance(self, s):
        return self.cov[s['regime']]

    def step(self, s, rng=None):
        """Realize r_{t+1} from the current state, then advance the state. Returns (r, s)."""
        rng = rng or self.rng
        n = len(s['regime'])
        g = self.mult[s['regime']]
        f = rng.normal(0, self.sf, n)*g
        eps = rng.normal(0, 1, (n, self.N))*self.idio*g[:, None]
        r = self.m + s['alpha'] + f[:, None]*self.beta + eps
        alpha = self.phi*s['alpha'] + np.sqrt(1-self.phi**2)*rng.normal(0, self.sa, (n, self.N))
        u = rng.random(n)
        regime = np.where(s['regime'] == 0, (u < self.p_enter).astype(int), (u >= self.p_exit).astype(int))
        z = alpha + rng.normal(0, self.sz, (n, self.N))
        ewma = 0.94*s['ewma'] + 0.06*r**2
        return r, dict(alpha=alpha, regime=regime, z=z, ewma=ewma, last=r)

    def features(self, s, extra=()):
        scale = self.sf
        mkt = np.sqrt(s['ewma'].mean(-1, keepdims=True))/scale
        cols = [s['z']/self.sz, s['last']/scale, np.sqrt(s['ewma'])/scale, mkt]
        cols += [np.asarray(e, float).reshape(len(s['regime']), -1) for e in extra]
        return np.concatenate(cols, -1).astype(np.float32)

    def teacher(self, s, lam, skill, gamma0, total=1.0, inequality=True):
        """Markowitz on a forecast that uses `skill` (0..1) of the optimal signal shrinkage."""
        n = len(s['regime'])
        mu_hat = self.m + np.asarray(skill).reshape(-1, 1)*self.kstar*s['z']
        gamma = gamma0*np.broadcast_to(np.asarray(lam, float), (n,))
        w = solve_mv(mu_hat, self.covariance(s), gamma, total, inequality)
        cash = 1 - w.sum(-1, keepdims=True)
        return np.concatenate([w, cash], -1)
