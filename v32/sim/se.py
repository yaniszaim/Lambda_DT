"""S-E: can risk aversion be recovered from quarterly holdings when funds' beliefs differ?
Synthetic funds hold long-only, fully invested Markowitz portfolios on their OWN beliefs
(consensus + persistent fund-specific tilt of size h). Estimators: realized return risk,
holdings-implied risk with an estimated covariance, and inverse optimization on consensus beliefs."""
import numpy as np
from scipy.stats import spearmanr

from market import solve_mv


def run(cfg, task, seed):
    e = cfg['se']
    rng = np.random.default_rng([seed, 51, int(100*task['heterogeneity'])])
    N, F, Q = e['assets'], e['funds'], e['quarters']
    beta = rng.uniform(0.5, 1.5, N)
    idio = rng.uniform(0.06, 0.14, N)                      # quarterly idiosyncratic vol
    S = e['factor_vol']**2*np.outer(beta, beta) + np.diag(idio**2)
    mu_bar = 0.015 + 0.01*(beta-1)                         # quarterly expected returns
    sd_mu = e['mu_sd']
    lam = np.exp(rng.uniform(np.log(0.05), np.log(20), F))
    gamma = e['gamma0']*lam
    h = task['heterogeneity']
    tilt = rng.normal(0, 1, (F, N))
    mu_t = np.zeros((Q, N))
    cs = rng.normal(0, 1, N)
    holdings = np.zeros((Q, F, N))
    for q in range(Q):
        cs = 0.7*cs + np.sqrt(1-0.7**2)*rng.normal(0, 1, N)
        mu_t[q] = mu_bar + sd_mu*cs
        tilt = 0.8*tilt + np.sqrt(1-0.8**2)*rng.normal(0, 1, (F, N))
        beliefs = mu_t[q] + h*sd_mu*tilt
        holdings[q] = solve_mv(beliefs, np.broadcast_to(S, (F, N, N)), gamma, 1.0, False, iters=e['iters'])
    # Monthly fund returns from drifting holdings; asset returns ~ N(mu/3, S/3) per month.
    chol = np.linalg.cholesky(S/3)
    monthly = []
    rets_all = []
    for q in range(Q):
        w = holdings[q].copy()
        for _ in range(3):
            r = mu_t[q]/3 + chol@rng.normal(size=N)
            rets_all.append(r)
            pr = w@r
            monthly.append(pr)
            w = w*(1+r)/(1+pr)[:, None]
    monthly = np.array(monthly).T                           # (F, months)
    S_hat = np.cov(np.array(rets_all).T)*3                   # estimated quarterly covariance
    est = {}
    est['realized_risk'] = -monthly.var(1)
    est['holdings_risk'] = -np.einsum('qfi,ij,qfj->f', holdings, S_hat, holdings)/Q
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), e['grid']))
    consensus = mu_t + rng.normal(0, e['consensus_noise']*sd_mu, mu_t.shape)
    err = np.zeros((F, len(grid)))
    for k, l in enumerate(grid):
        w_star = solve_mv(np.repeat(consensus, 1, 0), np.broadcast_to(S_hat, (Q, N, N)), e['gamma0']*l, 1.0, False, iters=e['iters'])
        err[:, k] = ((holdings - w_star[:, None, :])**2).sum((0, 2))
    est['inverse_optimization'] = grid[err.argmin(1)]
    rows = []
    for name, value in est.items():
        rho = spearmanr(value, lam).correlation
        rows.append(dict(heterogeneity=h, seed=seed, estimator=name, spearman=float(rho)))
    return dict(task=task['id'], rows=rows)
