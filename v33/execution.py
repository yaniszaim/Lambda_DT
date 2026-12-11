"""Execution layer (direction F, no training): turn a policy's daily TARGET weights into holdings
with cheaper trading rules. Pure numpy; vectorized over rows (lambdas or controller configs).

Weights include a final CASH column. The lambda-DT always targets 5% cash, so after every
trade the risky sleeve is rescaled to (1 - cash) of the portfolio."""
import numpy as np


def rule_name(r):
    parts = []
    if r.get('ema'):
        parts.append(f"ema{r['ema']}")
    if r.get('every'):
        parts.append(f"every{r['every']}")
    if r.get('partial', 1.0) != 1.0:
        parts.append(f"partial{r['partial']:g}")
    if r.get('band'):
        parts.append(f"band{r['band']:g}")
    return '_'.join(parts) or 'daily'


def drift(W, R):
    """Holdings after one session's returns R (same columns as W, cash return in the last column)."""
    gross = 1 + (W*R).sum(-1, keepdims=True)
    return W*(1+R)/np.maximum(gross, 1e-12)


def clean(D, mask, cash):
    """Force-sell non-tradable assets and rescale the risky sleeve to (1 - cash)."""
    W = D*mask
    W[..., -1] = 0
    risky = W.sum(-1, keepdims=True)
    fallback = mask.copy().astype(float) if np.ndim(mask) == W.ndim else np.broadcast_to(mask, W.shape).astype(float).copy()
    fallback[..., -1] = 0
    fallback = fallback/np.maximum(fallback.sum(-1, keepdims=True), 1)
    W = np.where(risky > 1e-12, W/np.maximum(risky, 1e-12), fallback)*(1-cash)
    W[..., -1] = cash
    return W


class Executor:
    """Stateful execution of one rule for n parallel rows (e.g. 13 lambdas)."""

    def __init__(self, rule, n, A, cash=0.05):
        self.rule, self.cash = rule, cash
        self.W = np.zeros((n, A)); self.W[:, -1] = 1.0     # start in cash
        self.S = None
        self.day = 0
        self.a = 1-0.5**(1/rule['ema']) if rule.get('ema') else None

    def step(self, T, R_prev, mask, theta=None):
        """T: targets (n, A) for today; R_prev: yesterday's asset returns (A,) or None; mask (A,).
        theta overrides the partial rate (online turnover control). Returns (W, turnover)."""
        D_raw = self.W if R_prev is None else drift(self.W, R_prev)
        D = clean(D_raw, mask, self.cash)
        target = T
        if self.a is not None:
            self.S = T.copy() if self.S is None else (1-self.a)*clean(self.S, mask, self.cash) + self.a*T
            target = clean(self.S, mask, self.cash)
        if self.day == 0:
            W = target.copy()                                        # initial entry: trade to target
        elif self.rule.get('every') and self.day % self.rule['every'] != 0:
            W = D
        else:
            th = self.rule.get('partial', 1.0) if theta is None else theta
            th = np.asarray(th, float).reshape(-1, 1) if np.ndim(th) else th
            W = D + th*(target - D)
            if self.rule.get('band'):
                move = np.abs(target - D) > self.rule['band']
                move[:, -1] = True
                W = np.where(move, W, D)
            W = clean(W, mask, self.cash)
        turnover = np.abs(W - D_raw)[:, :-1].sum(-1)
        self.W = W
        self.day += 1
        return W, turnover


def portfolio_risk(W, idio, beta, fvar):
    return ((W*W*idio).sum(-1) + fvar*(W@beta)**2)/252


# ----------------------------------------------------------------------------- V33: variable cash
def clean_var(D, mask):
    """Variable-cash version of clean(): non-tradable risky positions are sold into cash, and the
    weights are renormalized to one (cash is a decision, not a fixed 5%)."""
    W = np.maximum(np.asarray(D, float), 0.0)
    m = np.broadcast_to(mask, W.shape).astype(float)
    m = m.copy(); m[..., -1] = 1.0
    sold = (W*(1-m))[..., :-1].sum(-1)
    W = W*m
    W[..., -1] += sold
    return W/np.maximum(W.sum(-1, keepdims=True), 1e-12)


class VarExecutor(Executor):
    """Executor for policies that choose their own cash weight (two-fund lambda-DT, V33 2.1/2.2).
    Same rules (partial, band, every-k, EMA), applied to the full weight vector including cash."""

    def __init__(self, rule, n, A):
        super().__init__(rule, n, A, cash=None)

    def step(self, T, R_prev, mask, theta=None):
        D_raw = self.W if R_prev is None else drift(self.W, R_prev)
        D = clean_var(D_raw, mask)
        target = clean_var(T, mask)
        if self.a is not None:
            self.S = target.copy() if self.S is None else (1-self.a)*clean_var(self.S, mask) + self.a*target
            target = clean_var(self.S, mask)
        if self.day == 0:
            W = target.copy()
        elif self.rule.get('every') and self.day % self.rule['every'] != 0:
            W = D
        else:
            th = self.rule.get('partial', 1.0) if theta is None else theta
            th = np.asarray(th, float).reshape(-1, 1) if np.ndim(th) else th
            W = D + th*(target - D)
            if self.rule.get('band'):
                move = np.abs(target - D) > self.rule['band']
                W = np.where(move, W, D)
            W = clean_var(W, mask)
        turnover = np.abs(W - D_raw)[:, :-1].sum(-1)
        self.W = W
        self.day += 1
        return W, turnover
