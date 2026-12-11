"""V32 historical blocks (CBS): H1 execution layer, B2 controllers, A1 goal scheduler (all on
stored target weights), D2 horizon-21 controllability fits, H2 cost-aware lambda-DT.

V30 and V31 checkpoints and prepared folds are READ ONLY; every output goes under this campaign."""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from runtime import ROOT, atomic_json, complete, lock, mark_complete, read, PauseRun
from execution import Executor, rule_name, drift, clean, portfolio_risk
from analysis import metrics
import historical as h31

sys.path.insert(0, str(ROOT/'payload/legacy'))
import rtg_data_v26 as data  # noqa: E402
import lambda_rtg_v27 as base  # noqa: E402
import rtg_evaluation_v26 as inference  # noqa: E402

_PREPARED = {}


def load_prepared(path):
    """Keep at most one prepared file (about 1 GB) in memory per process."""
    path = str(path)
    if path not in _PREPARED:
        _PREPARED.clear()
        print(f'Loading {path}', flush=True)
        _PREPARED[path] = torch.load(path, map_location='cpu', weights_only=False)
    return _PREPARED[path]


# ----------------------------------------------------------------------------- sources
def v31_paths(config):
    v = config['v31']
    return Path(v['root'])/'results'/v['campaign']


def sources(config):
    """The lambda-only checkpoints that H1/B2/A1 re-use (no retraining)."""
    out = []
    v30_root, v30_results, v30_prep = h31.v30_paths(config)
    v30 = config['v30']
    for arch in ['transformer', 'mlp']:
        for s in v30['seeds']:
            out.append(dict(id=f'v30_{arch}_s{s}', source='v30', architecture=arch, seed=s, fold='v30',
                            fit=str(v30_results/'fits'/f'historical_{arch}_lambda_s{s}'),
                            prepared=str(v30_prep/'prepared.pt'), prepared_dir=str(v30_prep),
                            settings_from=str(v30_root/'config.json'),
                            window=[v30['validation_start'], v30['validation_end'], v30['test_start'], v30['test_end']]))
    res = v31_paths(config)
    for fold in config['folds']:
        for arch, arm in [('transformer', 'tf_lambda'), ('mlp', 'mlp_lambda')]:
            for s in config['seeds']:
                out.append(dict(id=f'{fold["name"]}_{arm}_s{s}', source='v31', architecture=arch, seed=s, fold=fold['name'],
                                fit=str(res/'fits'/f'{fold["name"]}_{arm}_s{s}'),
                                prepared=str(res/'prepared'/fold['name']/'prepared.pt'), prepared_dir=str(res/'prepared'/fold['name']),
                                settings_from=str(res/'prepared'/fold['name']/'settings.json'),
                                window=[fold['validation_start'], fold['validation_end'], fold['test_start'], fold['test_end']]))
    return out


def source_settings(src):
    if src['source'] == 'v30':
        return h31.v30_settings(read(src['settings_from']))
    return read(src['settings_from'])


def lambda_policy(src, p, settings, device):
    fit = Path(src['fit'])
    if not complete(fit):
        raise RuntimeError(f'Checkpoint not complete/verified: {fit}')
    spec = dict(id=src['id'], architecture=src['architecture'], use_lambda=True, use_rtg=False, corruption=None)
    policy = base.Policy(spec, p, settings).to(device)
    state = torch.load(fit/'best.pt', map_location='cpu', weights_only=False)
    policy.load_state_dict(state['model'])
    policy.eval()
    return policy, read(fit/'complete.json')['signature']


def window_steps(d, window):
    """Action sessions from validation start to test end whose next-session outcome is inside the
    window, tagged 0 = validation (outcome by validation end), 1 = test (action on/after test start), 2 = gap."""
    vs, ve, ts, te = map(pd.Timestamp, window)
    dates = pd.DatetimeIndex(d.dates)
    idx = np.flatnonzero((dates >= vs) & (dates <= te))
    idx = idx[idx+1 < len(dates)]
    idx = idx[dates[idx+1] <= te]
    tag = np.full(len(idx), 2)
    tag[dates[idx+1] <= ve] = 0
    tag[dates[idx] >= ts] = 1
    return idx, tag


@torch.no_grad()
def rollout_targets(policy, p, settings, steps, lams, device, chunk, deadline=float('inf')):
    d = p['dataset']
    G, A = len(lams), d.action_dim
    out = np.zeros((len(steps), G, A), np.float32)
    starts = d.starts[steps]
    pos = 0
    for start in pd.unique(starts):
        if time.monotonic() >= deadline:
            raise PauseRun('H1 rollout reached its time budget.')
        ix = steps[starts == start]
        for t in range(len(ix)):
            begin = max(0, t-settings['context']+1)
            budgets = np.zeros((G, t+1-begin))
            for a in range(0, G, chunk):
                z = slice(a, a+chunk)
                batch = inference.model_batch(p, ix[begin:t+1], budgets[z], np.asarray(lams)[z])
                out[pos+t, z] = policy({k: v.to(device) for k, v in batch.items()})[:, -1].float().cpu().numpy()
        pos += len(ix)
    return out


def market_arrays(p, steps):
    b = p['bundle']
    return dict(R=np.asarray(b['forward_returns'][steps], np.float64), mask=np.asarray(b['tradable_mask'][steps], float),
                idio=np.asarray(b['ex_ante_idiosyncratic_variance'][steps], np.float64),
                beta=np.asarray(b['ex_ante_factor_beta'][steps], np.float64),
                fvar=np.asarray(b['ex_ante_factor_variance'][steps], np.float64).reshape(len(steps), -1)[:, 0])


def run_rules(targets, mk, rules, cash=0.05):
    """targets (D, G, A). Returns ret/turnover/exvar/track arrays of shape (rules, G, D)."""
    D, G, A = targets.shape
    nR = len(rules)
    ret, turn, exv, track = (np.zeros((nR, G, D), np.float32) for _ in range(4))
    for k, rule in enumerate(rules):
        ex = Executor(rule, G, A, cash)
        for t in range(D):
            W, tau = ex.step(targets[t].astype(np.float64), None if t == 0 else mk['R'][t-1], mk['mask'][t])
            ret[k, :, t] = W@mk['R'][t]
            turn[k, :, t] = tau
            exv[k, :, t] = portfolio_risk(W, mk['idio'][t], mk['beta'][t], mk['fvar'][t])
            track[k, :, t] = np.abs(W - targets[t])[:, :-1].sum(-1)
    return ret, turn, exv, track


def summarize_rules(name, rules, lams, ret, turn, track, cash_ret, tag, costs, kind):
    rows = []
    for k, rule in enumerate(rules):
        for g, lam in enumerate(lams):
            for wname, wcode in [('validation', 0), ('test', 1)]:
                m = tag == wcode
                if m.sum() < 20:
                    continue
                row = dict(model=name, kind=kind, rule=rule_name(rule), lambda_value=float(lam), window=wname)
                row.update(metrics(ret[k, g, m], turn[k, g, m], cash_ret[m], costs))
                row['mean_tracking_l1'] = float(track[k, g, m].mean())
                rows.append(row)
    return rows


def h1(config, src, root, signature, device, deadline):
    out = Path(root)/'h1'/src['id']
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        settings = source_settings(src)
        p = load_prepared(src['prepared'])
        d = p['dataset']
        policy, fit_sig = lambda_policy(src, p, settings, device)
        steps, tag = window_steps(d, src['window'])
        lams = config['dense_lambdas']
        started = time.monotonic()
        T = rollout_targets(policy, p, settings, steps, lams, device, config['runtime']['inference_batch_size'], deadline)
        mk = market_arrays(p, steps)
        np.savez_compressed(out/'market.npz', **mk)                      # licensed-data derived: never exported
        np.savez_compressed(out/'targets.npz', targets=T.astype(np.float16))
        rules = config['h1']['rules']
        ret, turn, exv, track = run_rules(T, mk, rules)
        dates = np.array([str(x.date()) for x in pd.DatetimeIndex(d.dates)[steps]])
        cash_ret = mk['R'][:, -1].astype(np.float32)
        np.savez_compressed(out/'rules.npz', ret=ret, turnover=turn, exvar=exv, track=track, dates=dates, tag=tag,
                            cash_return=cash_ret, lambdas=np.array(lams), rules=np.array([rule_name(r) for r in rules]))
        rows = summarize_rules(src['id'], rules, lams, ret, turn, track, cash_ret, tag, config['costs_bps'], 'policy')
        pd.DataFrame(rows).to_csv(out/'summary.csv', index=False)
        atomic_json(out/'info.json', dict(source=src, fit_signature=fit_sig, sessions=len(steps),
                                          seconds=time.monotonic()-started))
        mark_complete(out, signature, [out/'targets.npz', out/'market.npz', out/'rules.npz', out/'summary.csv', out/'info.json'])


def h1_bench(config, window_name, root, signature):
    """Same execution rules applied to the teachers' average portfolio (per lambda) and to equal weight."""
    out = Path(root)/'h1bench'/window_name
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        src = [s for s in sources(config) if s['fold'] == window_name][0]
        p = load_prepared(src['prepared'])
        d, b = p['dataset'], p['bundle']
        steps, tag = window_steps(d, src['window'])
        mk = market_arrays(p, steps)
        lams = sorted({t['trajectory_lambda'] for t in p['teachers']})
        T = np.stack([np.mean([np.asarray(t['actions'][steps], np.float64) for t in p['teachers']
                               if t['trajectory_lambda'] == lam], 0) for lam in lams], 1)
        ew = data.fixed_cash(b['tradable_mask'][steps], b['tradable_mask'][steps])
        T = np.concatenate([T, ew[:, None]], 1)
        names = [f'teacher_mean_lam{l:g}' for l in lams] + ['equal_weight_95_5']
        rules = config['h1']['rules']
        ret, turn, exv, track = run_rules(T, mk, rules)
        cash_ret = mk['R'][:, -1].astype(np.float32)
        np.savez_compressed(out/'rules.npz', ret=ret, turnover=turn, names=np.array(names), tag=tag, cash_return=cash_ret,
                            rules=np.array([rule_name(r) for r in rules]),
                            dates=np.array([str(x.date()) for x in pd.DatetimeIndex(d.dates)[steps]]))
        rows = []
        for k, rule in enumerate(rules):
            for g, name in enumerate(names):
                for wname, wcode in [('validation', 0), ('test', 1)]:
                    m = tag == wcode
                    row = dict(window_name=window_name, benchmark=name, rule=rule_name(rule), window=wname)
                    row.update(metrics(ret[k, g, m], turn[k, g, m], cash_ret[m], config['costs_bps']))
                    rows.append(row)
        pd.DataFrame(rows).to_csv(out/'summary.csv', index=False)
        mark_complete(out, signature, [out/'rules.npz', out/'summary.csv'])


# ----------------------------------------------------------------------------- selection
def select_rule_lambda(rules_npz, primary_bps):
    """Best (rule, lambda) and best lambda under daily trading, both on VALIDATION net Sharpe only."""
    z = rules_npz
    val = z['tag'] == 0
    rf = z['cash_return'][val]
    x = z['ret'][:, :, val] - primary_bps/1e4*z['turnover'][:, :, val] - rf
    sharpe = x.mean(-1)/np.maximum(x.std(-1), 1e-12)
    k, g = np.unravel_index(int(np.argmax(sharpe)), sharpe.shape)
    daily = list(z['rules']).index('daily')
    g_daily = int(np.argmax(sharpe[daily]))
    return dict(rule_index=int(k), lambda_index=int(g), daily_lambda_index=g_daily,
                rule=str(z['rules'][k]), lam=float(z['lambdas'][g]), lam_daily=float(z['lambdas'][g_daily]),
                validation_sharpe=float(sharpe[k, g]))


def interp_targets(T_t, lams, lam_rows):
    x = np.log(lams)
    v = np.clip(np.log(lam_rows), x[0], x[-1])
    j = np.clip(np.searchsorted(x, v)-1, 0, len(x)-2)
    a = ((v-x[j])/(x[j+1]-x[j]))[:, None]
    return (1-a)*T_t[j] + a*T_t[j+1]


# ----------------------------------------------------------------------------- B2
def b2_configs(config, sel):
    c, b = config['controllers'], config['b2']
    cfgs = [dict(mode='fixed_star', budget=np.nan, loss='none', eta=0.0, group='star')]
    for budget in b['budgets']:
        for loss, eta in [('variance', b['eta_variance']), ('breach', b['eta_breach'])]:
            for mode, group in [('cash_only_star', 'star'), ('two_fund', 'star'), ('lambda_cash', 'star'),
                                ('two_fund_daily', 'daily'), ('lambda_cash_daily', 'daily'), ('ew_cash', 'ew')]:
                cfgs.append(dict(mode=mode, budget=budget, loss=loss, eta=eta, group=group))
        cfgs.append(dict(mode='two_fund_losslimit', budget=budget, loss='variance', eta=b['eta_variance'], group='star'))
        for tb in b['turnover_budgets']:
            cfgs.append(dict(mode='two_fund_turnover', budget=budget, loss='variance', eta=b['eta_variance'], group='star',
                             turnover_budget=tb))
    for i, x in enumerate(cfgs):
        x['id'] = f"{x['mode']}_{x['loss']}_vol{'' if np.isnan(x['budget']) else round(100*x['budget'])}" + \
                  (f"_tb{x['turnover_budget']}" if 'turnover_budget' in x else '')
    return cfgs


def b2(config, src, root, signature):
    out = Path(root)/'b2'/src['id']
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        h1dir = Path(root)/'h1'/src['id']
        if not complete(h1dir, signature):
            raise RuntimeError('H1 output missing.')
        z = dict(np.load(h1dir/'rules.npz'))
        T = np.load(h1dir/'targets.npz')['targets']
        mk = dict(np.load(h1dir/'market.npz'))
        prim = config['primary_cost_bps']
        sel = select_rule_lambda(z, prim)
        rules = {rule_name(r): r for r in config['h1']['rules']}
        lams = np.array(config['dense_lambdas'])
        cfgs = b2_configs(config, sel)
        c, bb = config['controllers'], config['b2']
        Dn, G, A = T.shape
        n = len(cfgs)
        mode = np.array([x['mode'] for x in cfgs]); group = np.array([x['group'] for x in cfgs])
        budget = np.array([x['budget'] for x in cfgs], float); eta = np.array([x['eta'] for x in cfgs])
        loss_kind = np.array([x['loss'] for x in cfgs])
        tb = np.array([x.get('turnover_budget', np.nan) for x in cfgs], float)
        lam_star, lam_daily = sel['lam'], sel['lam_daily']
        lmin, lmax = lams[0], lams[-1]
        star_l = np.where(np.isin(mode, ['two_fund_daily', 'lambda_cash_daily']), lam_daily, lam_star)
        span = np.log(star_l/lmin)
        # risk state u: two-fund ladder [0, 1+span]; cash-only [0, 1]; lambda_cash log(lambda) range
        is_tf = np.char.startswith(mode.astype(str), 'two_fund')
        is_lc = np.char.startswith(mode.astype(str), 'lambda_cash')
        is_co = np.isin(mode, ['cash_only_star', 'ew_cash'])
        u = np.where(is_lc, np.log(c['start_lambda']), 1.0)
        lo = np.where(is_lc, np.log(lmin), 0.0)
        hi = np.where(is_lc, np.log(lmax)+c['cash_extension'], np.where(is_tf, 1+span, 1.0))
        v = np.ones(n)                                     # loss-limit state (1 = no extra cash)
        q = np.full(n, rules[sel['rule']].get('partial', 1.0))   # turnover-controlled trade rate
        execs = {}
        for gname in ['star', 'daily', 'ew']:
            idx = np.flatnonzero(group == gname)
            rule = rules[sel['rule']] if gname == 'star' else rules['daily']
            execs[gname] = (idx, Executor(rule, len(idx), A))
        Hprev = np.zeros((n, A)); Hprev[:, -1] = 1
        rec = {k: np.zeros((n, Dn), np.float32) for k in ['ret', 'turnover', 'cash', 'lam', 'theta', 'loss', 'loss2', 'loss3']}
        trail = np.zeros((n, bb['loss_limit_window']))
        zq = 1.6448536269514722
        ew_target = data.fixed_cash(mk['mask'], mk['mask'])
        for t in range(Dn):
            lam_row = np.where(is_lc, np.exp(np.minimum(u, np.log(lmax))),
                               np.where(is_tf & (u > 1), star_l*np.exp(-(u-1)), star_l))
            cash = np.where(is_lc, np.clip((u-np.log(lmax))/c['cash_extension'], 0, 1),
                            np.where(mode == 'fixed_star', 0.0, np.clip(1-u, 0, 1)))
            cash = np.where(mode == 'two_fund_losslimit', np.maximum(cash, 1-v), cash)
            S = np.zeros((n, A)); stau = np.zeros(n)
            for gname, (idx, ex) in execs.items():
                if not len(idx):
                    continue
                tgt = np.repeat(ew_target[t][None], len(idx), 0) if gname == 'ew' else interp_targets(T[t].astype(np.float64), lams, lam_row[idx])
                theta = q[idx] if gname == 'star' else None
                Sg, tau = ex.step(tgt, None if t == 0 else mk['R'][t-1], mk['mask'][t], theta=theta)
                S[idx], stau[idx] = Sg, tau
            H = (1-cash)[:, None]*S
            H[:, -1] += cash
            Dprev = Hprev if t == 0 else drift(Hprev, mk['R'][t-1])
            turn = np.abs(H - Dprev)[:, :-1].sum(-1)
            r = H@mk['R'][t]
            daily_var = budget**2/252
            L = np.where(loss_kind == 'variance', np.minimum(r*r/np.where(np.isnan(daily_var), 1, daily_var), c['variance_cap']),
                         np.where(loss_kind == 'breach', (r < -zq*budget/np.sqrt(252)).astype(float), 0.0))
            eps = np.where(loss_kind == 'variance', 1.0, c['breach_alpha'])
            trail = np.roll(trail, -1, 1); trail[:, -1] = np.log1p(r)
            L2 = (np.expm1(trail.sum(1)) < -bb['loss_limit']).astype(float) if t >= trail.shape[1]-1 else np.zeros(n)
            disc = (1-cash)*stau
            L3 = np.minimum(disc/np.where(np.isnan(tb), 1, tb/252), bb['turnover_cap'])
            # updates
            active = mode != 'fixed_star'
            u = np.where(active & is_lc, np.clip(u + eta*(L-eps), lo, hi), u)
            u = np.where(active & ~is_lc, np.clip(u - eta*(L-eps), lo, hi), u)
            v = np.where(mode == 'two_fund_losslimit', np.clip(v - bb['eta_loss_limit']*(L2 - bb['loss_limit_alpha']), 0, 1), v)
            q = np.where(mode == 'two_fund_turnover', np.clip(q - bb['eta_turnover']*(L3 - 1), 0, 1), q)
            for key, val in [('ret', r), ('turnover', turn), ('cash', cash), ('lam', lam_row), ('theta', q), ('loss', L), ('loss2', L2), ('loss3', L3)]:
                rec[key][:, t] = val
            Hprev = H
        tag = z['tag']
        cash_ret = z['cash_return']
        rows = []
        for i, x in enumerate(cfgs):
            for wname, wcode in [('validation', 0), ('test', 1)]:
                m = tag == wcode
                if m.sum() < 20:
                    continue
                row = dict(model=src['id'], config=x['id'], mode=x['mode'], loss=x['loss'], budget=x['budget'],
                           turnover_budget=x.get('turnover_budget'), window=wname, rule=sel['rule'], lam_star=lam_star,
                           lam_daily=lam_daily)
                row.update(metrics(rec['ret'][i, m], rec['turnover'][i, m], cash_ret[m], config['costs_bps']))
                Tn = int(m.sum())
                width = hi[i]-lo[i]
                if x['loss'] in ('variance', 'breach') and x['mode'] != 'fixed_star':
                    eps_i = 1.0 if x['loss'] == 'variance' else c['breach_alpha']
                    B = c['variance_cap'] if x['loss'] == 'variance' else 1.0
                    row.update(mean_loss=float(rec['loss'][i, m].mean()), loss_target=eps_i,
                               guarantee_bound=eps_i + (width + x['eta']*B)/(x['eta']*Tn))
                    row['within_guarantee'] = bool(row['mean_loss'] <= row['guarantee_bound'] + 1e-9)
                if x['mode'] == 'two_fund_losslimit':
                    row.update(loss_limit_rate=float(rec['loss2'][i, m].mean()),
                               loss_limit_bound=bb['loss_limit_alpha'] + (1 + bb['eta_loss_limit'])/(bb['eta_loss_limit']*Tn))
                if x['mode'] == 'two_fund_turnover':
                    row.update(turnover_ratio=float(rec['loss3'][i, m].mean()),
                               turnover_bound=1 + (1 + bb['eta_turnover']*bb['turnover_cap'])/(bb['eta_turnover']*Tn))
                row.update(mean_cash=float(rec['cash'][i, m].mean()), mean_lambda=float(rec['lam'][i, m].mean()),
                           mean_theta=float(rec['theta'][i, m].mean()))
                rows.append(row)
        np.savez_compressed(out/'daily.npz', ret=rec['ret'], turnover=rec['turnover'], cash=rec['cash'], tag=tag,
                            cash_return=cash_ret, dates=z['dates'], configs=np.array([x['id'] for x in cfgs]))
        pd.DataFrame(rows).to_csv(out/'summary.csv', index=False)
        atomic_json(out/'selection.json', sel)
        mark_complete(out, signature, [out/'daily.npz', out/'summary.csv', out/'selection.json'])


# ----------------------------------------------------------------------------- A1
def dp_goal(mus, sigmas, T, G, logw):
    """Max P(W_T >= G); action k has per-step return N(mus[k], sigmas[k]). Returns policy index table, V."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(21)
    weights = weights/weights.sum()
    V = (logw >= np.log(G)-1e-12).astype(float)
    pol = np.zeros((T, len(logw)), int)
    w = np.exp(logw)
    for t in reversed(range(T)):
        Q = np.empty((len(mus), len(logw)))
        for k, (mu, sd) in enumerate(zip(mus, sigmas)):
            nxt = np.log(np.maximum(w[:, None]*(1 + mu + sd*nodes[None, :]), 1e-9))
            Q[k] = (np.interp(nxt, logw, V)*weights).sum(1)
        best = Q.argmax(0)
        pol[t] = best
        V = Q[best, np.arange(len(logw))]
    return pol, V


def a1(config, src, root, signature):
    out = Path(root)/'a1'/src['id']
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        a = config['a1']
        z = dict(np.load(Path(root)/'h1'/src['id']/'rules.npz'))
        prim = config['primary_cost_bps']/1e4
        sel = select_rule_lambda(z, config['primary_cost_bps'])
        k, g = sel['rule_index'], sel['lambda_index']
        tag, rf = z['tag'], z['cash_return'].astype(float)
        s, tau = z['ret'][k, g].astype(float), z['turnover'][k, g].astype(float)
        val, test = tag == 0, tag == 1
        prior = a['prior_annual_return']/252
        mu = a['shrink']*s[val].mean() + (1-a['shrink'])*prior
        sd = s[val].std()
        rf_mean = rf[val].mean()
        e_grid = np.linspace(0, 1, a['exposures'])
        logw = np.linspace(np.log(a['wealth_range'][0]), np.log(a['wealth_range'][1]), a['wealth_points'])
        lam_mu = a['shrink']*z['ret'][k][:, val].mean(-1) + (1-a['shrink'])*prior
        lam_sd = z['ret'][k][:, val].std(-1)
        idx_test = np.flatnonzero(test)
        rows = []
        for H_str, goals in a['goals'].items():
            H = int(H_str)
            starts = idx_test[:len(idx_test)-H:a['start_every']] if len(idx_test) > H else []
            for goal in goals:
                G = 1 + goal
                pol_e, V_e = dp_goal(e_grid*mu + (1-e_grid)*rf_mean, e_grid*sd, H, G, logw)
                pol_l, V_l = dp_goal(lam_mu, lam_sd, H, G, logw)
                results = {}
                for name in ['dp_exposure', 'full', 'dp_lambda']:
                    hits, exps, vols = [], [], []
                    for st in starts:
                        W, e_prev, path = 1.0, 0.0, []
                        for t in range(H):
                            j = st + t
                            if name == 'dp_exposure':
                                e = e_grid[pol_e[t, np.clip(np.searchsorted(logw, np.log(W)), 0, len(logw)-1)]]
                                r = e*s[j] + (1-e)*rf[j] - prim*(e*tau[j] + abs(e-e_prev))
                            elif name == 'full':
                                e = 1.0
                                r = s[j] - prim*(tau[j] + (1.0 if t == 0 else 0.0))
                            else:
                                gi = pol_l[t, np.clip(np.searchsorted(logw, np.log(W)), 0, len(logw)-1)]
                                e = 1.0
                                r = z['ret'][k, gi, j] - prim*z['turnover'][k, gi, j]
                            W *= 1+r
                            path.append(r); exps.append(e); e_prev = e
                        hits.append(W >= G); vols.append(np.std(path)*np.sqrt(252))
                    results[name] = (float(np.mean(hits)) if hits else np.nan, float(np.mean(exps)) if exps else np.nan,
                                     float(np.mean(vols)) if vols else np.nan)
                # constant exposure matched to the DP policy's average exposure
                e_m = results['dp_exposure'][1]
                hits = []
                for st in starts:
                    W = 1.0
                    for t in range(H):
                        j = st+t
                        W *= 1 + e_m*s[j] + (1-e_m)*rf[j] - prim*(e_m*tau[j] + (e_m if t == 0 else 0))
                    hits.append(W >= G)
                i0 = np.clip(np.searchsorted(logw, 0.0), 0, len(logw)-1)
                rows.append(dict(model=src['id'], horizon=H, goal=goal, episodes=len(starts), rule=sel['rule'], lam_star=sel['lam'],
                                 hit_dp_exposure=results['dp_exposure'][0], exposure_dp=results['dp_exposure'][1],
                                 vol_dp=results['dp_exposure'][2], predicted_hit_dp=float(V_e[i0]),
                                 hit_full=results['full'][0], vol_full=results['full'][2],
                                 hit_matched_constant=float(np.mean(hits)) if hits else np.nan,
                                 hit_dp_lambda=results['dp_lambda'][0], predicted_hit_dp_lambda=float(V_l[i0])))
        pd.DataFrame(rows).to_csv(out/'summary.csv', index=False)
        atomic_json(out/'model.json', dict(mu=mu, sd=sd, selection=sel))
        mark_complete(out, signature, [out/'summary.csv', out/'model.json'])


# ----------------------------------------------------------------------------- D2
def fold_settings(config, fold):
    return read(v31_paths(config)/'prepared'/fold/'settings.json')


def relabel_horizon(p, settings, label, H):
    """Rebuild episodes, the remaining-horizon state column, and the to-go label at horizon H."""
    d, b = p['dataset'], p['bundle']
    dates = pd.DatetimeIndex(d.dates)
    s = dict(settings, horizon=H)
    fit, vs, ve = data.partition_bounds(dates, s)
    ds = int(dates.searchsorted(pd.Timestamp(s['development_start'])))
    de = int(dates.searchsorted(pd.Timestamp(s['development_end']), side='right'))-1
    starts, ends, horizon = data.episode_arrays(dates, H, [fit, vs, ve, ds, de])
    states = np.column_stack([b['states'], np.repeat((horizon/252)[:, None], len(b['permnos']), axis=1)]).astype(np.float32)
    items = []
    for t in p['teachers']:
        r = np.asarray(t['rewards'], np.float64)
        v = r if label == 'return' else r*r
        raw = data.segmented_sum(v, starts, ends)
        items.append(dict(t, raw_rtg=raw, returns_to_go=raw.astype(np.float32), goal_rewards=v.astype(np.float32)))
    tables = {}
    for lam in sorted({t['trajectory_lambda'] for t in items}):
        tables[lam] = np.concatenate([np.column_stack([horizon[:fit], t['raw_rtg'][:fit]]) for t in items if t['trajectory_lambda'] == lam])
    codec = data.RTGCodec('raw', horizon, p['codec'].features, tables, {}, {})
    vals = np.concatenate([t['returns_to_go'][:fit] for t in items])
    codec.mean, codec.std = float(vals.mean()), max(float(vals.std()), 1e-12)
    opt = dict(d.options, horizon=H)
    dataset = base.RepresentativeDataset(b, items, states, codec, starts, ends, s, opt)
    q = {k: v for k, v in p.items() if not k.startswith('_v27_')}
    q.update(teachers=items, codec=codec, dataset=dataset)
    return q, s


class D2Engine(h31.Engine):
    def __init__(self, config, fold, label, horizon):
        f = h31.fold_by_name(config, fold)
        base_settings = fold_settings(config, fold)
        p = load_prepared(v31_paths(config)/'prepared'/fold/'prepared.pt')
        self.p, self.settings = relabel_horizon(p, base_settings, label, horizon)
        self.config, self.label, self.window, self.name = config, label, (f['test_start'], f['test_end']), fold
        self.d = self.p['dataset']
        self.utility_scale = max(float(np.std(np.concatenate([np.asarray(t['rewards'][:self.d.fit_stop]) for t in self.p['teachers']]))), 1e-6)
        self.deadline = float('inf')


def d2_diag(config, fold, root, signature):
    out = Path(root)/'d2diag'/fold
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        eng = D2Engine(config, fold, 'return', config['d2']['horizon'])
        files = h31.diagnostics(eng.p, eng.window, out)
        mark_complete(out, signature, files, horizon=config['d2']['horizon'])


# ----------------------------------------------------------------------------- H2
def theta_random_walk(ratio):
    """Optimal partial-adjustment rate toward a persistent aim when trading cost = ratio x risk cost
    (validated against the exact linear-quadratic optimum in the simulator, S-F)."""
    ratio = np.asarray(ratio, float)
    v = (-1 + np.sqrt(1 + 4*ratio))/2
    return (1 + v)/(1 + v + ratio)


_SHARED = {}


def _aim_job(job):
    import masked_full_universe as m
    variant, lam, iters_first, iters_warm, stock_cap, last = job
    b = _SHARED['bundle']
    forecast = _SHARED['forecasts'][tuple(variant)]
    mask = b['tradable_mask']
    A = mask.shape[1]
    out = np.zeros((last+1, A), np.float32)
    x = None
    for t in range(last+1):
        active = mask[t, :-1] > 0.5
        cap = max(stock_cap/0.95, 1/max(int(active.sum()), 1))
        caps = np.where(active, cap, 0.0)
        if x is None:
            init, iters = active/max(active.sum(), 1), iters_first
        else:
            init = np.where(active, x, 0.0)
            init = init/init.sum() if init.sum() > 0 else active/max(active.sum(), 1)
            iters = iters_warm
        x = m._solve_factor_utility_portfolio(forecast[t, :-1], b['ex_ante_idiosyncratic_variance'][t, :-1],
                                              b['ex_ante_factor_beta'][t, :-1],
                                              float(np.asarray(b['ex_ante_factor_variance'][t]).reshape(-1)[0]),
                                              6*lam*0.95, caps, init, iters, 1e-6)
        out[t, :-1] = 0.95*x
        out[t, -1] = 0.05
    return out


def h2_prep(config, fold, root, signature):
    """Cost-aware teachers: a daily mean-variance AIM per (forecast variant, lambda), then partial
    trading toward it at the Garleanu-Pedersen rate theta(kappa / (6 lambda)) for every kappa."""
    import multiprocessing as mp
    out = Path(root)/'h2prep'/fold
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        h = config['h2']
        f = h31.fold_by_name(config, fold)
        p = load_prepared(v31_paths(config)/'prepared'/fold/'prepared.pt')
        b, d = p['bundle'], p['dataset']
        dates = pd.DatetimeIndex(d.dates)
        last = int(dates.searchsorted(pd.Timestamp(f['test_end']), side='right'))-1
        last = min(last, len(dates)-2)
        variants = [(sig, nz, seed) for sig in h['signals'] for nz in h['noise'] for seed in h['behavior_seeds']]
        started = time.monotonic()
        _SHARED['bundle'] = b
        _SHARED['forecasts'] = {v: data.causal_forecasts(b, *v) for v in variants}
        jobs = [(list(v), lam, h['iterations_first'], h['iterations_warm'], 0.04, last) for v in variants for lam in config['train_lambdas']]
        ctx = mp.get_context('fork')
        with ctx.Pool(h['processes']) as pool:
            aims = pool.map(_aim_job, jobs, chunksize=1)
        print(f'[{fold}] {len(jobs)} daily aim series in {(time.monotonic()-started)/60:.1f} min', flush=True)
        kappas = h['kappas']
        n_teachers = len(jobs)*len(kappas)
        A = b['tradable_mask'].shape[1]
        n_dates = len(dates)
        actions = np.lib.format.open_memmap(out/'actions.tmp.npy', mode='w+', dtype=np.float16, shape=(n_teachers, n_dates, A))
        meta = []
        R = np.asarray(b['forward_returns'], np.float64)
        mask = np.asarray(b['tradable_mask'], float)
        j = 0
        for (variant, lam, *_), aim in zip(jobs, aims):
            for kappa in kappas:
                theta = float(theta_random_walk(kappa/(6*lam)))
                x = aim[0].astype(np.float64)
                path = np.zeros((n_dates, A), np.float32)
                path[0] = x
                for t in range(1, last+1):
                    D = clean(drift(x[None], R[t-1])[0][None], mask[t], 0.05)[0]
                    x = clean((D + theta*(aim[t] - D))[None], mask[t], 0.05)[0]
                    path[t] = x
                path[last+1:] = path[last]
                actions[j] = path.astype(np.float16)
                meta.append(dict(index=j, signal=variant[0], noise=variant[1], behavior_seed=variant[2], lam=lam, kappa=kappa, theta=theta))
                j += 1
        actions.flush()
        del actions
        (out/'actions.tmp.npy').replace(out/'actions.npy')
        atomic_json(out/'teachers.json', meta)
        # Teacher-average benchmark per (lambda, kappa) on the fold's test window.
        acts = np.load(out/'actions.npy', mmap_mode='r')
        steps = h31.test_steps(d, (f['test_start'], f['test_end']))
        rows = []
        for lam in config['train_lambdas']:
            for kappa in kappas:
                ids = [m_['index'] for m_ in meta if m_['lam'] == lam and m_['kappa'] == kappa]
                Wm = np.mean([np.asarray(acts[i][steps], np.float64) for i in ids], 0)
                ret = (Wm*R[steps]).sum(-1)
                turn = h31.drifted_turnover(Wm, R[steps])
                row = dict(fold=fold, lam=lam, kappa=kappa, theta=float(theta_random_walk(kappa/(6*lam))))
                row.update(metrics(ret, turn, R[steps, -1], config['costs_bps']))
                rows.append(row)
        pd.DataFrame(rows).to_csv(out/'teacher_benchmark.csv', index=False)
        mark_complete(out, signature, [out/'actions.npy', out/'teachers.json', out/'teacher_benchmark.csv'],
                      seconds=time.monotonic()-started)


class H2Dataset(base.RepresentativeDataset):
    """Previous-action input = the teacher's DRIFTED previous executed holdings (continuous across episodes)."""

    def sample(self, teacher, step, factual=False, paired=False):
        result = super().sample(teacher, step, factual=True)
        C = self.context_length
        begin = max(int(self.starts[step]), step-C+1)
        valid = step-begin+1
        acts = self.trajectories[teacher]['actions']
        prev = np.zeros((valid, self.action_dim), np.float32)
        lo = max(begin, 1)
        if lo <= step:
            w = np.asarray(acts[lo-1:step], np.float64)
            R = np.asarray(self.forward_returns[lo-1:step], np.float64)
            prev[lo-begin:] = (w*(1+R)/(1+(w*R).sum(-1, keepdims=True))).astype(np.float32)
        result['prev_actions'][C-valid:] = torch.from_numpy(prev)
        return result


class H2Policy(base.Policy):
    def __init__(self, spec, prepared, settings, use_prev):
        super().__init__(spec, prepared, settings)
        self.use_prev = use_prev
        self.core.condition_on_previous_action = bool(use_prev)

    def forward(self, batch):
        prev = batch['prev_actions'] if self.use_prev else torch.zeros_like(batch['prev_actions'])
        return self.core(states=batch['states'], prev_actions=prev, returns_to_go=batch['returns_to_go'],
                         timesteps=batch['timesteps'], attention_mask=batch['attention_mask'],
                         action_mask=batch['action_mask'], lambdas=batch['lambdas'])


class H2Engine(h31.Engine):
    def __init__(self, config, fold, root, use_prev):
        f = h31.fold_by_name(config, fold)
        self.config, self.label, self.window, self.name = config, 'kappa', (f['test_start'], f['test_end']), fold
        self.settings = fold_settings(config, fold)
        self.use_prev = use_prev
        p = load_prepared(v31_paths(config)/'prepared'/fold/'prepared.pt')
        d, b = p['dataset'], p['bundle']
        prep = Path(root)/'h2prep'/fold
        meta = read(prep/'teachers.json')
        acts = np.load(prep/'actions.npy', mmap_mode='r')
        n = len(d.dates)
        horizon = d.ends - np.arange(n)
        items = []
        for m_ in meta:
            label = np.full(n, np.log1p(m_['kappa']), np.float32)
            items.append(dict(id=f"h2_{m_['index']}", strategy_name='h2', variant=m_, trajectory_lambda=m_['lam'],
                              actions=acts[m_['index']], raw_rtg=label.astype(np.float64), returns_to_go=label,
                              lambdas=np.full(n, m_['lam'], np.float32), rewards=np.zeros(n, np.float32)))
        fit = d.fit_stop
        tables = {lam: np.concatenate([np.column_stack([horizon[:fit], t['raw_rtg'][:fit]]) for t in items if t['trajectory_lambda'] == lam])
                  for lam in sorted({t['trajectory_lambda'] for t in items})}
        codec = data.RTGCodec('raw', horizon, p['codec'].features, tables, {}, {})
        vals = np.concatenate([t['returns_to_go'][:fit] for t in items])
        codec.mean, codec.std = float(vals.mean()), max(float(vals.std()), 1e-12)
        dataset = H2Dataset(b, items, d.states, codec, d.starts, d.ends, self.settings, d.options)
        self.p = {k: v for k, v in p.items() if not k.startswith('_v27_')}
        self.p.update(teachers=items, codec=codec, dataset=dataset)
        self.d = dataset
        self.utility_scale = 1.0
        self.deadline = float('inf')

    def policy(self, task):
        spec = dict(id=task['id'], architecture='transformer', use_lambda=True, use_rtg=True, corruption=None)
        return H2Policy(spec, self.p, self.settings, self.use_prev)

    def evaluation(self, policy, device, destination, task, max_days=None):
        return h2_evaluate(self, policy, device, Path(destination), max_days)


@torch.no_grad()
def h2_evaluate(eng, policy, device, destination, max_days=None):
    cfg, h = eng.config, eng.config['h2']
    p, d, b = eng.p, eng.d, eng.p['bundle']
    codec = p['codec']
    steps = h31.test_steps(d, eng.window)
    if max_days:
        steps = steps[:max_days]
    reqs = [dict(id=f'lam{l:g}_kappa{k:g}', lam=l, kappa=k, kind='fixed') for l in cfg['train_lambdas'] for k in h['kappas']]
    for l in h['controller_lambdas']:
        for tb in h['turnover_budgets']:
            reqs.append(dict(id=f'ctrl_lam{l:g}_tb{tb:g}', lam=l, kappa=float(np.median(h['kappas'])), kind='turnover', budget=tb))
    R_, A = len(reqs), d.action_dim
    lam = np.array([r['lam'] for r in reqs], float)
    u = np.log1p(np.array([r['kappa'] for r in reqs], float))
    umax = np.log1p(max(h['kappas']))
    is_ctrl = np.array([r['kind'] == 'turnover' for r in reqs])
    tbud = np.array([r.get('budget', np.nan) for r in reqs], float)
    C = eng.settings['context']
    Hold = np.zeros((R_, A)); Hold[:, -1] = 1
    prevR = None
    rec = {k: np.zeros((R_, len(steps)), np.float32) for k in ['ret', 'turnover', 'kappa', 'exvar']}
    starts = d.starts[steps]
    pos = 0
    lam_norm = ((np.log10(lam) - d.normalizer.lambda_mean)/d.normalizer.lambda_std).astype(np.float32)
    for start in pd.unique(starts):
        if time.monotonic() >= eng.deadline:
            raise PauseRun('H2 evaluation stopped (time budget or stop request); resubmit to redo it.')
        ix = steps[starts == start]
        prev_seq = np.zeros((R_, len(ix), A), np.float32)
        for t, step in enumerate(ix):
            Dprev = Hold if prevR is None else drift(Hold, prevR)
            prev_seq[:, t] = Dprev
            begin = max(0, t-C+1)
            sl = ix[begin:t+1]
            L = len(sl)
            states = (d.states[sl]-d.normalizer.state_mean)/d.normalizer.state_std
            kappa_now = np.expm1(u)
            rtg = ((np.log1p(kappa_now) - codec.mean)/codec.std).astype(np.float32)
            batch = dict(states=torch.as_tensor(np.broadcast_to(states, (R_, L, states.shape[1])).astype(np.float32)),
                         prev_actions=torch.as_tensor(prev_seq[:, begin:t+1]),
                         returns_to_go=torch.as_tensor(np.broadcast_to(rtg[:, None, None], (R_, L, 1)).copy()),
                         action_mask=torch.as_tensor(np.broadcast_to(b['tradable_mask'][sl], (R_, L, A)).astype(np.float32)),
                         attention_mask=torch.ones((R_, L)),
                         timesteps=torch.as_tensor(np.broadcast_to(sl-d.starts[sl], (R_, L)).copy()),
                         lambdas=torch.as_tensor(np.broadcast_to(lam_norm[:, None, None], (R_, L, 1)).copy()))
            W = np.zeros((R_, A))
            for a in range(0, R_, cfg['runtime']['inference_batch_size']):
                z = slice(a, a+cfg['runtime']['inference_batch_size'])
                W[z] = policy({k: v[z].to(device) for k, v in batch.items()})[:, -1].double().cpu().numpy()
            Rt = np.asarray(b['forward_returns'][step], np.float64)
            turn = np.abs(W - Dprev)[:, :-1].sum(-1)
            col = pos+t
            rec['ret'][:, col] = W@Rt
            rec['turnover'][:, col] = turn
            rec['kappa'][:, col] = kappa_now
            rec['exvar'][:, col] = portfolio_risk(W, b['ex_ante_idiosyncratic_variance'][step], b['ex_ante_factor_beta'][step],
                                                  float(np.asarray(b['ex_ante_factor_variance'][step]).reshape(-1)[0]))
            Lt = np.minimum(turn/np.where(np.isnan(tbud), 1, tbud/252), h['turnover_cap'])
            u = np.where(is_ctrl, np.clip(u + h['eta_turnover']*(Lt-1), 0, umax), u)
            Hold, prevR = W, Rt
        pos += len(ix)
    destination.mkdir(parents=True, exist_ok=True)
    cash_ret = np.asarray(b['forward_returns'][steps, -1], np.float32)
    dates = np.array([str(x.date()) for x in pd.DatetimeIndex(d.dates)[steps]])
    np.savez_compressed(destination/'daily.npz', **rec, cash_return=cash_ret, dates=dates)
    atomic_json(destination/'requests.json', reqs)
    rows = []
    for j, r in enumerate(reqs):
        row = dict(request=r['id'], lam=r['lam'], kappa=r['kappa'], kind=r['kind'], budget=r.get('budget'))
        row.update(metrics(rec['ret'][j], rec['turnover'][j], cash_ret, cfg['costs_bps']))
        row.update(mean_kappa=float(rec['kappa'][j].mean()), turnover_per_year=float(rec['turnover'][j].mean()*252),
                   mean_exante_vol=float(np.sqrt(np.maximum(rec['exvar'][j], 0)*252).mean()))
        rows.append(row)
    pd.DataFrame(rows).to_csv(destination/'summary.csv', index=False)
    return [destination/'daily.npz', destination/'requests.json', destination/'summary.csv']
