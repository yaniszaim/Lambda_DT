"""S-A: goal-conditioned control with a known optimum. Objective: maximize P(W_T >= G) by choosing
exposure e in [0,1] to one risky (tangency) portfolio; the exact policy comes from dynamic
programming. Compare a goal-conditioned DT whose label is the INTENDED goal (a progress meter
updated with wealth) against one trained on HINDSIGHT goals (realized outcome, RTG-style)."""
import numpy as np
import torch

from models import SeqPolicy, train


def dp(mu, sigma, T, G, e_grid, logw):
    """Backward induction. Returns policy[t, i] (exposure) on the log-wealth grid and value V0."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(21)
    weights = weights/weights.sum()
    r = mu + sigma*nodes                                     # per-step return nodes
    V = (logw >= np.log(G)-1e-12).astype(float)
    policy = np.zeros((T, len(logw)))
    w = np.exp(logw)
    for t in reversed(range(T)):
        Q = np.empty((len(e_grid), len(logw)))
        for k, e in enumerate(e_grid):
            nxt = np.log(np.maximum(w[:, None]*(1+e*r[None, :]), 1e-9))
            Q[k] = (np.interp(nxt, logw, V)*weights).sum(1)
        best = Q.argmax(0)
        policy[t] = e_grid[best]
        V = Q[best, np.arange(len(logw))]
    return policy, V


def lookup(policy, logw, t, w):
    return np.interp(np.log(w), logw, policy[t])


class Problem:
    def __init__(self, cfg, market):
        a = cfg['sa']
        self.mu = a['markets'][market]['mu']/252
        self.sigma = a['markets'][market]['sigma']/np.sqrt(252)
        self.T = a['horizon']
        self.e_grid = np.linspace(0, 1, a['exposures'])
        self.logw = np.linspace(np.log(a['wealth_range'][0]), np.log(a['wealth_range'][1]), a['wealth_points'])
        self.cache = {}

    def policy(self, G):
        key = round(float(G), 6)
        if key not in self.cache:
            self.cache[key] = dp(self.mu, self.sigma, self.T, G, self.e_grid, self.logw)
        return self.cache[key]

    def episodes(self, goals, rng, noise):
        n, T = len(goals), self.T
        W = np.ones(n)
        feats, acts, wealth = [], [], []
        shocks = rng.normal(self.mu, self.sigma, (n, T))
        last = np.zeros(n)
        pol = {g: self.policy(g)[0] for g in np.unique(goals)}
        for t in range(T):
            e = np.empty(n)
            for g in pol:
                idx = goals == g
                e[idx] = lookup(pol[g], self.logw, t, W[idx])
            e = np.clip(e + rng.normal(0, noise, n), 0, 1)
            feats.append(np.stack([np.log(W), np.full(n, t/T), last/self.sigma], -1))
            acts.append(e)
            wealth.append(W.copy())
            W = W*(1+e*shocks[:, t])
            last = shocks[:, t]
        return np.stack(feats, 1), np.stack(acts, 1), np.stack(wealth, 1), W


def features(base, cond, T):
    """base (n, t, 3): log W, t/T, last return; cond (n, t): log(goal / W_t)."""
    left = 1-base[..., 1]
    return np.concatenate([base, cond[..., None], left[..., None]], -1).astype(np.float32)


def run(cfg, task, seed):
    torch.set_num_threads(1)
    a = cfg['sa']
    rng = np.random.default_rng([seed, 31])
    prob = Problem(cfg, task['market'])
    goals = rng.choice(a['train_goals'], a['episodes'])
    base, act, wealth, final = prob.episodes(goals, rng, a['teacher_noise'])
    target = goals[:, None] if task['arm'] == 'intent' else final[:, None]
    cond = np.log(target/wealth)
    X = features(base, cond, prob.T)
    Y = act[..., None].astype(np.float32)
    C = a['context']
    n, T, F = X.shape
    val = slice(int(0.9*n), n)
    trn = slice(0, int(0.9*n))

    def make_sampler(sl):
        Xs, Ys = X[sl], Y[sl]

        def draw(r, size=cfg['sd']['batch']):
            i, t = r.integers(0, len(Xs), size), r.integers(0, T, size)
            x = np.zeros((size, C, F), np.float32)
            m = np.zeros((size, C), np.float32)
            for j in range(size):
                b = max(0, t[j]-C+1)
                k = t[j]-b+1
                x[j, C-k:] = Xs[i[j], b:t[j]+1]
                m[j, C-k:] = 1
            return torch.from_numpy(x), torch.from_numpy(m), torch.from_numpy(Ys[i, t])
        return draw
    model = SeqPolicy(F, 1, 'tf', C, cfg['sd']['hidden'], 2, 'exposure')
    vx, vm, vy = make_sampler(val)(np.random.default_rng(5), 2048)
    train(model, make_sampler(trn), lambda: ((model(vx, vm)-vy)**2).sum(-1).mean(), a['updates'], cfg['sd']['lr'], seed=seed)

    rows = []
    for G in a['eval_goals']:
        er = np.random.default_rng([seed, int(G*1000)])
        shocks = er.normal(prob.mu, prob.sigma, (a['eval_paths'], prob.T))
        pol = prob.policy(G)[0]

        def simulate(rule):
            W = np.ones(len(shocks))
            hist = np.zeros((len(W), C, F), np.float32)
            mask = np.zeros((len(W), C), np.float32)
            last = np.zeros(len(W))
            es = []
            for t in range(prob.T):
                b = np.stack([np.log(W), np.full(len(W), t/prob.T), last/prob.sigma], -1)[:, None]
                x = features(b, np.log(G/W)[:, None], prob.T)[:, 0]
                hist = np.roll(hist, -1, 1); mask = np.roll(mask, -1, 1)
                hist[:, -1], mask[:, -1] = x, 1
                e = rule(t, W, hist, mask)
                es.append(e)
                W = W*(1+e*shocks[:, t])
                last = shocks[:, t]
            return float((W >= G).mean()), float(np.mean(es))

        def student(t, W, hist, mask):
            with torch.no_grad():
                return model(torch.from_numpy(hist), torch.from_numpy(mask)).numpy()[:, 0]
        hit_s, e_s = simulate(student)
        hit_opt, e_opt = simulate(lambda t, W, h, m: lookup(pol, prob.logw, t, W))
        const = {float(e): simulate(lambda t, W, h, m, e=e: np.full(len(W), e)) for e in np.linspace(0, 1, 11)}
        best_e = max(const, key=lambda k: const[k][0])
        hit_matched, _ = simulate(lambda t, W, h, m: np.full(len(W), e_s))
        denom = hit_opt - const[best_e][0]
        rows.append(dict(market=task['market'], arm=task['arm'], seed=seed, goal=G, hit_student=hit_s,
                         exposure_student=e_s, hit_optimal=hit_opt, exposure_optimal=e_opt,
                         hit_best_constant=const[best_e][0], best_constant=best_e, hit_matched_constant=hit_matched,
                         efficiency=(hit_s-const[best_e][0])/denom if abs(denom) > 1e-6 else float('nan')))
    return dict(task=task['id'], rows=rows)
