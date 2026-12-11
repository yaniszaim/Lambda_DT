"""Direction B: online risk-budget controllers for a trained lambda-policy (pure numpy).

Each controller keeps one scalar state u and updates it once per day from the realized
portfolio return r_t, in the conformal-decision-theory / adaptive-conformal form

    u_{t+1} = clip(u_t + eta * (L_t - eps), u_lo, u_hi),

with a bounded loss L_t. If losses are bounded by B and the top of the range is a safe
action (all cash), the long-run average loss satisfies
    (1/T) sum_t L_t <= eps + (u_hi - u_lo + eta * B) / (eta * T)
for ANY return sequence (Lekeufack et al., 2024). The report checks this bound.

Modes
- lambda_cash: u = log(lambda). Above log(lambda_max) the extra state moves into cash.
- cash_only:   lambda fixed at base_lambda; the same kind of update moves only the cash share.
               This is the key comparison: does moving lambda beat just holding more cash
               at equal realized risk?
- exante:      no feedback; scale exposure so that the policy's ex-ante volatility equals the
               target (classic volatility targeting). No guarantee; a strong baseline.

Losses (target is an annualized volatility)
- variance: L = min(r^2 / (target^2/252), cap), eps = 1. Long-run mean r^2 <= target^2/252.
- breach:   L = 1{r < -z * target / sqrt(252)}, eps = alpha (a VaR-style breach rate).
"""
import math

import numpy as np

Z_95 = 1.6448536269514722


def build(config, lam_min, lam_max):
    """Expand the controller grid from config['controllers'] into a flat list of dicts."""
    c = config['controllers']
    out = []
    for target in c['targets']:
        for loss in c['losses']:
            for eta in c['eta'][loss]:
                common = dict(target=float(target), loss=loss, eta=float(eta))
                out.append(dict(mode='lambda_cash', base_lambda=None, **common))
                for base in c['cash_only_lambdas']:
                    out.append(dict(mode='cash_only', base_lambda=float(base), **common))
        out.append(dict(mode='exante', base_lambda=float(c['exante_lambda']), target=float(target),
                        loss='none', eta=0.0))
    for item in out:
        tag = f"{item['mode']}_{item['loss']}_vol{round(100*item['target'])}"
        if item['mode'] != 'exante':
            tag += f"_eta{item['eta']:g}"
        if item['base_lambda'] is not None:
            tag += f"_lam{item['base_lambda']:g}"
        item['id'] = 'ctrl_' + tag
    return out


class ControllerBank:
    def __init__(self, configs, lam_min, lam_max, config):
        c = config['controllers']
        self.configs = configs
        self.n = len(configs)
        self.alpha = float(c['breach_alpha'])
        self.cap = float(c['variance_cap'])
        self.ext = float(c['cash_extension'])
        self.mode = np.array([x['mode'] for x in configs])
        self.loss = np.array([x['loss'] for x in configs])
        self.eta = np.array([x['eta'] for x in configs], float)
        self.target = np.array([x['target'] for x in configs], float)
        self.base = np.array([x['base_lambda'] if x['base_lambda'] is not None else np.nan for x in configs], float)
        self.u_min, self.u_max = math.log(lam_min), math.log(lam_max)
        lam_cash = self.mode == 'lambda_cash'
        # Both feedback modes use a state range of the same width.
        width = (self.u_max - self.u_min) + self.ext
        self.lo = np.where(lam_cash, self.u_min, 0.0)
        self.hi = np.where(lam_cash, self.u_max + self.ext, width)
        self.width = width
        start = math.log(float(c['start_lambda']))
        self.u = np.where(lam_cash, start, 0.0)
        self.eps = np.where(self.loss == 'variance', 1.0, np.where(self.loss == 'breach', self.alpha, 0.0))
        self.bound = np.where(self.loss == 'variance', self.cap, 1.0)

    def lambdas(self):
        lam = np.where(self.mode == 'lambda_cash', np.exp(np.minimum(self.u, self.u_max)), self.base)
        return lam

    def cash(self, exante_vol=None):
        """Extra cash share in [0,1]. exante_vol: annualized ex-ante vol of each row's policy weights."""
        c = np.zeros(self.n)
        lc = self.mode == 'lambda_cash'
        c[lc] = np.clip((self.u[lc] - self.u_max)/self.ext, 0, 1)
        co = self.mode == 'cash_only'
        c[co] = np.clip(self.u[co]/self.width, 0, 1)
        ex = self.mode == 'exante'
        if ex.any():
            if exante_vol is None:
                raise ValueError('ex-ante controllers need the ex-ante volatility of their policy weights.')
            c[ex] = 1 - np.minimum(1.0, self.target[ex]/np.maximum(exante_vol[ex], 1e-8))
        return c

    def losses(self, r):
        r = np.asarray(r, float)
        daily_var = self.target**2/252
        variance = np.minimum(r*r/daily_var, self.cap)
        breach = (r < -Z_95*self.target/np.sqrt(252)).astype(float)
        return np.where(self.loss == 'variance', variance, np.where(self.loss == 'breach', breach, 0.0))

    def update(self, r):
        L = self.losses(r)
        feedback = self.mode != 'exante'
        self.u = np.where(feedback, np.clip(self.u + self.eta*(L - self.eps), self.lo, self.hi), self.u)
        return L


def guarantee_slack(loss_type, eta, horizon_days, width, cap):
    """Finite-sample term of the long-run loss bound: (range + eta*B) / (eta*T)."""
    if loss_type not in ('variance', 'breach') or eta <= 0:
        return float('nan')
    bound = cap if loss_type == 'variance' else 1.0
    return (width + eta*bound)/(eta*max(horizon_days, 1))
