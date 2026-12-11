"""V33 Phase 0: corrections to the V32 replays. No training.

0.1  Online controllers without clipping at the SAFE end. The conformal (CDT) bound
     mean(L) <= eps + (width + eta*B)/(eta*T) needs the state to keep a record of every excess
     loss; clipping at the all-cash end silently forgives losses and can break the bound. The
     risky end may still be clipped (that only removes credit, which is conservative).
0.2  Goal scheduler (A1): the wealth -> action lookup interpolates (V32 rounded UP to the next grid
     point, so the scheduler 'believed' it was further ahead than it was).
0.3  Loss limit that cash cuts immediately (memoryless daily breach of loss_limit/sqrt(21)); the
     21-day loss frequency is reported as observed only. Drawdown 'cushion' rule (exposure falls
     linearly to zero as the drawdown from the trailing one-year peak approaches its limit; the peak
     resets after a year so the rule can re-risk), reported as observed only.
1.3  Volatility-targeting baselines (EWMA vol targeting; Moreira-Muir variance scaling) on the
     same underlying strategies, for a like-for-like comparison with the controllers.

Inputs: the V32 export (rules.npz, h1bench) and, for the controller replays, the V32 target
weights and market arrays copied from CBS (cbs_mirror/v32_h1/<source>/). Outputs: results/<campaign>/p0*/.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from runtime import atomic_json, complete, lock, mark_complete, read, sha
from execution import Executor, VarExecutor, rule_name, drift
from analysis import metrics, block_bootstrap, sharpe
import hist32 as H32

ZQ = 1.6448536269514722


# ----------------------------------------------------------------------------- inputs
def export_dir(config):
    return Path(config['v32']['export'])


def mirror_dir(config, src_id):
    return Path(config['v32']['mirror'])/src_id


def v32_sources(config):
    """The 30 V32 H1 sources (V30 + V31 lambda-only checkpoints), read from the export."""
    base = export_dir(config)/'h1'
    out = []
    for d in sorted(base.iterdir()):
        info = read(d/'info.json')['source']
        out.append(dict(id=info['id'], architecture=info['architecture'], seed=info['seed'], fold=info['fold'],
                        window=info['window']))
    return out


def mirror_ready(config, src_id):
    """True when targets.npz and market.npz were copied from CBS and match V32's own hashes."""
    d = mirror_dir(config, src_id)
    meta_path = d/'complete.json'
    if not meta_path.exists():
        return False
    files = read(meta_path)['files']
    for name in ['targets.npz', 'market.npz']:
        if not (d/name).exists() or sha(d/name) != files.get(name):
            return False
    return True


def rules_npz(config, src_id):
    return dict(np.load(export_dir(config)/'h1'/src_id/'rules.npz'))


def bench_npz(config, window_name):
    return dict(np.load(export_dir(config)/'h1bench'/window_name/'rules.npz'))


# ----------------------------------------------------------------------------- B2 (fixed)
def b2_configs(config):
    b = config['b2']
    cfgs = [dict(mode='fixed_star', budget=np.nan, loss='none', eta=0.0, group='star')]
    for budget in b['budgets']:
        for loss, eta in [('variance', b['eta_variance']), ('breach', b['eta_breach'])]:
            for mode, group in [('cash_only_star', 'star'), ('two_fund', 'star'), ('lambda_cash', 'star'),
                                ('two_fund_daily', 'daily'), ('lambda_cash_daily', 'daily'), ('ew_cash', 'ew')]:
                cfgs.append(dict(mode=mode, budget=budget, loss=loss, eta=eta, group=group))
            for mode, group in [('cash_only_star', 'star'), ('two_fund', 'star'), ('ew_cash', 'ew')]:
                cfgs.append(dict(mode=mode, budget=budget, loss=loss, eta=eta, group=group, clipped=True))
        cfgs.append(dict(mode='two_fund_losslimit', budget=budget, loss='variance', eta=b['eta_variance'], group='star'))
        for tb in b['turnover_budgets']:
            cfgs.append(dict(mode='two_fund_turnover', budget=budget, loss='variance', eta=b['eta_variance'],
                             group='star', turnover_budget=tb))
        for mode, group in [('voltarget_star', 'star'), ('voltarget_ew', 'ew'), ('mmvar_star', 'star'), ('mmvar_ew', 'ew')]:
            cfgs.append(dict(mode=mode, budget=budget, loss='variance', eta=0.0, group=group))
    for dd in b['cushion_limits']:
        for mode, group in [('cushion_star', 'star'), ('cushion_ew', 'ew')]:
            cfgs.append(dict(mode=mode, budget=np.nan, loss='none', eta=0.0, group=group, dd_limit=dd))
    for x in cfgs:
        x.setdefault('clipped', False)
        tag = f"_vol{round(100*x['budget'])}" if np.isfinite(x['budget']) else ''
        x['id'] = f"{x['mode']}_{x['loss']}{tag}" + (f"_tb{x['turnover_budget']}" if 'turnover_budget' in x else '') + \
                  (f"_dd{round(100*x['dd_limit'])}" if 'dd_limit' in x else '') + ('_clipped' if x['clipped'] else '')
    return cfgs


def replay_controllers(config, T, mk, z, sel, cfgs, var_cash=False):
    """Exact closed-loop replay (holdings, turnover) of every controller config on stored targets.
    T (D, G, A) student targets per dense lambda; mk market arrays; z rules.npz; sel selection."""
    c, bb = config['controllers'], config['b2']
    rules = {rule_name(r): r for r in config['h1']['rules']}
    lams = np.array(config['dense_lambdas'])
    Dn, G, A = T.shape
    n = len(cfgs)
    mode = np.array([x['mode'] for x in cfgs])
    group = np.array([x['group'] for x in cfgs])
    budget = np.array([x['budget'] for x in cfgs], float)
    eta = np.array([x['eta'] for x in cfgs], float)
    loss_kind = np.array([x['loss'] for x in cfgs])
    clipped = np.array([x['clipped'] for x in cfgs])
    tb = np.array([x.get('turnover_budget', np.nan) for x in cfgs], float)
    ddlim = np.array([x.get('dd_limit', np.nan) for x in cfgs], float)
    lam_star, lam_daily = sel['lam'], sel['lam_daily']
    lmin, lmax = lams[0], lams[-1]
    ms = mode.astype(str)
    is_tf = np.char.startswith(ms, 'two_fund')
    is_lc = np.char.startswith(ms, 'lambda_cash')
    is_co = np.isin(mode, ['cash_only_star', 'ew_cash'])
    is_vt = np.char.startswith(ms, 'voltarget')
    is_mm = np.char.startswith(ms, 'mmvar')
    is_cu = np.char.startswith(ms, 'cushion')
    controlled = is_tf | is_lc | is_co
    star_l = np.where(np.isin(mode, ['two_fund_daily', 'lambda_cash_daily']), lam_daily, lam_star)
    span = np.log(star_l/lmin)
    u = np.where(is_lc, np.log(c['start_lambda']), 1.0)
    lo = np.where(is_lc, np.log(lmin), 0.0)
    hi = np.where(is_lc, np.log(lmax)+c['cash_extension'], np.where(is_tf, 1+span, 1.0))
    v = np.ones(n)                                   # loss-limit state (1 = no extra cash)
    q = np.full(n, rules[sel['rule']].get('partial', 1.0))
    execs = {}
    for gname in ['star', 'daily', 'ew']:
        idx = np.flatnonzero(group == gname)
        rule = rules[sel['rule']] if gname == 'star' else rules['daily']
        execs[gname] = (idx, VarExecutor(rule, len(idx), A) if (var_cash and gname != 'ew') else Executor(rule, len(idx), A))
    Hprev = np.zeros((n, A)); Hprev[:, -1] = 1
    rec = {k: np.zeros((n, Dn), np.float32) for k in ['ret', 'turnover', 'cash', 'lam', 'loss', 'loss2', 'loss3', 'under']}
    from rtg_data_v26 import fixed_cash
    ew_target = fixed_cash(mk['mask'], mk['mask'])
    ew_var = np.full(n, 0.15**2)                       # EWMA variance of the underlying (annualized)
    sq = np.zeros((n, 21))                           # trailing squared underlying returns (Moreira-Muir)
    wealth, peak = np.ones(n), np.ones(n)
    whist = np.ones((n, 252))                           # trailing wealth (peak resets after one year)
    daily_ll = bb['loss_limit']/np.sqrt(21)
    for t in range(Dn):
        lam_row = np.where(is_lc, np.exp(np.minimum(u, np.log(lmax))),
                           np.where(is_tf & (u > 1), star_l*np.exp(-np.maximum(u-1, 0)), star_l))
        cash = np.where(is_lc, np.clip((u-np.log(lmax))/c['cash_extension'], 0, 1),
                        np.where(controlled, np.clip(1-u, 0, 1), 0.0))
        cash = np.where(mode == 'two_fund_losslimit', np.maximum(cash, np.clip(1-v, 0, 1)), cash)
        bud = np.where(np.isfinite(budget), budget, 1.0)
        cash = np.where(is_vt, 1-np.minimum(1.0, bud/np.sqrt(np.maximum(ew_var, 1e-12))), cash)
        mm_var = sq.mean(1)*252 if t >= 21 else ew_var
        cash = np.where(is_mm, 1-np.minimum(1.0, bud**2/np.maximum(mm_var, 1e-12)), cash)
        dd = 1-wealth/peak
        cash = np.where(is_cu, 1-np.clip(1-dd/np.where(np.isfinite(ddlim), ddlim, 1.0), 0, 1), cash)
        S = np.zeros((n, A)); stau = np.zeros(n)
        for gname, (idx, ex) in execs.items():
            if not len(idx):
                continue
            tgt = np.repeat(ew_target[t][None], len(idx), 0) if gname == 'ew' else H32.interp_targets(T[t].astype(np.float64), lams, lam_row[idx])
            theta = np.maximum(q[idx], 0.0) if gname == 'star' else None
            Sg, tau = ex.step(tgt, None if t == 0 else mk['R'][t-1], mk['mask'][t], theta=theta)
            S[idx], stau[idx] = Sg, tau
        Hh = (1-cash)[:, None]*S
        Hh[:, -1] += cash
        Dprev = Hprev if t == 0 else drift(Hprev, mk['R'][t-1])
        turn = np.abs(Hh - Dprev)[:, :-1].sum(-1)
        r = Hh@mk['R'][t]
        rs = S@mk['R'][t]
        daily_var = np.where(np.isfinite(budget), budget**2/252, 1.0)
        L = np.where(loss_kind == 'variance', np.minimum(r*r/daily_var, c['variance_cap']),
                     np.where(loss_kind == 'breach', (r < -ZQ*np.where(np.isfinite(budget), budget, 1)/np.sqrt(252)).astype(float), 0.0))
        eps = np.where(loss_kind == 'variance', 1.0, c['breach_alpha'])
        L2 = (r < -daily_ll).astype(float)
        disc = (1-cash)*stau
        L3 = np.minimum(disc/np.where(np.isnan(tb), 1, tb/252), bb['turnover_cap'])
        # --- updates. Decreasing-state controllers (cash-only, two-fund): u <- u - eta(L-eps), clipped
        # only at the RISKY end (hi) unless 'clipped'. Lambda-cash: u <- u + eta(L-eps), clipped only at
        # the risky end (lo) unless 'clipped'.
        dec = controlled & ~is_lc
        u_dec = u - eta*(L-eps)
        u_dec = np.where(clipped, np.clip(u_dec, lo, hi), np.minimum(u_dec, hi))
        u_inc = u + eta*(L-eps)
        u_inc = np.where(clipped, np.clip(u_inc, lo, hi), np.maximum(u_inc, lo))
        u = np.where(dec, u_dec, np.where(is_lc & controlled, u_inc, u))
        v = np.where(mode == 'two_fund_losslimit', np.minimum(v - bb['eta_loss_limit']*(L2 - bb['loss_limit_alpha']), 1.0), v)
        q = np.where(mode == 'two_fund_turnover', np.minimum(q - bb['eta_turnover']*(L3 - 1), 1.0), q)
        ew_var = 0.94*ew_var + 0.06*rs*rs*252
        sq = np.roll(sq, -1, 1); sq[:, -1] = rs*rs
        wealth = wealth*(1+r)
        whist = np.roll(whist, -1, 1); whist[:, -1] = wealth
        peak = whist.max(1)
        for key, val in [('ret', r), ('turnover', turn), ('cash', cash), ('lam', lam_row), ('loss', L),
                         ('loss2', L2), ('loss3', L3), ('under', rs)]:
            rec[key][:, t] = val
        Hprev = Hh
    return rec, dict(lo=lo, hi=hi)


def guarantee_rows(config, cfgs, rec, bounds, tag, cash_ret, src_id, sel):
    c, bb = config['controllers'], config['b2']
    rows = []
    for i, x in enumerate(cfgs):
        for wname, wcode in [('validation', 0), ('test', 1)]:
            m = tag == wcode
            if m.sum() < 20:
                continue
            row = dict(model=src_id, config=x['id'], mode=x['mode'], loss=x['loss'], budget=x['budget'],
                       clipped=x['clipped'], turnover_budget=x.get('turnover_budget'), dd_limit=x.get('dd_limit'),
                       window=wname, rule=sel['rule'], lam_star=sel['lam'], lam_daily=sel['lam_daily'])
            row.update(metrics(rec['ret'][i, m], rec['turnover'][i, m], cash_ret[m], config['costs_bps']))
            Tn = int(m.sum())
            width = bounds['hi'][i]-bounds['lo'][i]
            guaranteed = x['loss'] in ('variance', 'breach') and x['eta'] > 0
            if guaranteed:
                eps_i = 1.0 if x['loss'] == 'variance' else c['breach_alpha']
                B = c['variance_cap'] if x['loss'] == 'variance' else 1.0
                row.update(mean_loss=float(rec['loss'][i, m].mean()), loss_target=eps_i,
                           guarantee_bound=eps_i + (width + x['eta']*B)/(x['eta']*Tn))
                row['within_guarantee'] = bool(row['mean_loss'] <= row['guarantee_bound'] + 1e-9)
            elif x['loss'] == 'variance':
                row.update(mean_loss=float(rec['loss'][i, m].mean()), loss_target=1.0)
            if x['mode'] == 'two_fund_losslimit':
                r = rec['ret'][i, m].astype(float)
                month = np.expm1(pd.Series(np.log1p(r)).rolling(21).sum().to_numpy())
                row.update(daily_loss_rate=float(rec['loss2'][i, m].mean()),
                           daily_loss_bound=bb['loss_limit_alpha'] + (1 + bb['eta_loss_limit'])/(bb['eta_loss_limit']*Tn),
                           monthly_loss_frequency_observed=float(np.nanmean(month < -bb['loss_limit'])))
                row['within_daily_loss_bound'] = bool(row['daily_loss_rate'] <= row['daily_loss_bound'] + 1e-9)
            if x['mode'] == 'two_fund_turnover':
                row.update(turnover_ratio=float(rec['loss3'][i, m].mean()),
                           turnover_bound=1 + (1 + bb['eta_turnover']*bb['turnover_cap'])/(bb['eta_turnover']*Tn))
                row['within_turnover_bound'] = bool(row['turnover_ratio'] <= row['turnover_bound'] + 1e-9)
            r = rec['ret'][i, m].astype(float)
            vol_1y = pd.Series(r).rolling(252).std().to_numpy()*np.sqrt(252)
            if np.isfinite(x['budget']):
                row['share_of_days_1y_vol_above_budget'] = float(np.nanmean(vol_1y > x['budget'])) if np.isfinite(vol_1y).any() else np.nan
            row.update(mean_cash=float(rec['cash'][i, m].mean()), mean_lambda=float(rec['lam'][i, m].mean()))
            rows.append(row)
    return rows


def b2(config, src, root, signature):
    out = Path(root)/'p0b2'/src['id']
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        if not mirror_ready(config, src['id']):
            raise RuntimeError(f'CBS mirror files missing or changed for {src["id"]}.')
        z = rules_npz(config, src['id'])
        T = np.load(mirror_dir(config, src['id'])/'targets.npz')['targets']
        mk = dict(np.load(mirror_dir(config, src['id'])/'market.npz'))
        sel = H32.select_rule_lambda(z, config['primary_cost_bps'])
        cfgs = b2_configs(config)
        rec, bounds = replay_controllers(config, T, mk, z, sel, cfgs)
        rows = guarantee_rows(config, cfgs, rec, bounds, z['tag'], z['cash_return'], src['id'], sel)
        np.savez_compressed(out/'daily.npz', ret=rec['ret'], turnover=rec['turnover'], cash=rec['cash'], tag=z['tag'],
                            cash_return=z['cash_return'], dates=z['dates'], configs=np.array([x['id'] for x in cfgs]))
        pd.DataFrame(rows).to_csv(out/'summary.csv', index=False)
        atomic_json(out/'selection.json', sel)
        mark_complete(out, signature, [out/'daily.npz', out/'summary.csv', out/'selection.json'])


# ----------------------------------------------------------------------------- A1 (fixed)
def a1_run(config, z, k, g, prim, a, shrink=None, prior=None, start_every=None, lookup='interp'):
    """Goal scheduler on a stored daily strategy (rule k, lambda g). Returns rows per (horizon, goal)."""
    shrink = a['shrink'] if shrink is None else shrink
    prior = a['prior_annual_return'] if prior is None else prior
    start_every = a['start_every'] if start_every is None else start_every
    tag, rf = z['tag'], z['cash_return'].astype(float)
    s, tau = z['ret'][k, g].astype(float), z['turnover'][k, g].astype(float)
    val, test = tag == 0, tag == 1
    mu = shrink*s[val].mean() + (1-shrink)*prior/252
    sd = s[val].std()
    rf_mean = rf[val].mean()
    e_grid = np.linspace(0, 1, a['exposures'])
    logw = np.linspace(np.log(a['wealth_range'][0]), np.log(a['wealth_range'][1]), a['wealth_points'])
    lam_mu = shrink*z['ret'][k][:, val].mean(-1) + (1-shrink)*prior/252
    lam_sd = z['ret'][k][:, val].std(-1)
    idx_test = np.flatnonzero(test)
    rows = []

    def exposure(pol_t, W):
        if lookup == 'interp':
            return float(np.interp(np.log(W), logw, e_grid[pol_t]))
        return float(e_grid[pol_t[np.clip(np.searchsorted(logw, np.log(W)), 0, len(logw)-1)]])

    def lam_index(pol_t, W):
        if lookup == 'interp':
            return int(pol_t[int(np.clip(np.round(np.interp(np.log(W), logw, np.arange(len(logw)))), 0, len(logw)-1))])
        return int(pol_t[np.clip(np.searchsorted(logw, np.log(W)), 0, len(logw)-1)])

    for H_str, goals in a['goals'].items():
        Hh = int(H_str)
        starts = idx_test[:len(idx_test)-Hh:start_every] if len(idx_test) > Hh else []
        for goal in goals:
            G = 1 + goal
            pol_e, V_e = H32.dp_goal(e_grid*mu + (1-e_grid)*rf_mean, e_grid*sd, Hh, G, logw)
            pol_l, V_l = H32.dp_goal(lam_mu, lam_sd, Hh, G, logw)
            results = {}
            for name in ['dp_exposure', 'full', 'dp_lambda']:
                hits, exps, vols = [], [], []
                for st in starts:
                    W, e_prev, path = 1.0, 0.0, []
                    for t in range(Hh):
                        j = st + t
                        if name == 'dp_exposure':
                            e = exposure(pol_e[t], W)
                            r = e*s[j] + (1-e)*rf[j] - prim*(e*tau[j] + abs(e-e_prev))
                        elif name == 'full':
                            e = 1.0
                            r = s[j] - prim*(tau[j] + (1.0 if t == 0 else 0.0))
                        else:
                            gi = lam_index(pol_l[t], W)
                            e = 1.0
                            r = z['ret'][k, gi, j] - prim*z['turnover'][k, gi, j]
                        W *= 1+r
                        path.append(r); exps.append(e); e_prev = e
                    hits.append(W >= G); vols.append(np.std(path)*np.sqrt(252))
                results[name] = (float(np.mean(hits)) if hits else np.nan, float(np.mean(exps)) if exps else np.nan,
                                 float(np.mean(vols)) if vols else np.nan)
            e_m = results['dp_exposure'][1]
            hits = []
            for st in starts:
                W = 1.0
                for t in range(Hh):
                    j = st+t
                    W *= 1 + e_m*s[j] + (1-e_m)*rf[j] - prim*(e_m*tau[j] + (e_m if t == 0 else 0))
                hits.append(W >= G)
            rows.append(dict(horizon=Hh, goal=goal, episodes=len(starts),
                             hit_dp_exposure=results['dp_exposure'][0], exposure_dp=results['dp_exposure'][1],
                             vol_dp=results['dp_exposure'][2], predicted_hit_dp=float(np.interp(0.0, logw, V_e)),
                             hit_full=results['full'][0], vol_full=results['full'][2],
                             hit_matched_constant=float(np.mean(hits)) if hits else np.nan,
                             hit_dp_lambda=results['dp_lambda'][0], predicted_hit_dp_lambda=float(np.interp(0.0, logw, V_l))))
    return rows, dict(mu=mu, sd=sd)


def a1(config, src, root, signature):
    out = Path(root)/'p0a1'/src['id']
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        z = rules_npz(config, src['id'])
        prim = config['primary_cost_bps']/1e4
        sel = H32.select_rule_lambda(z, config['primary_cost_bps'])
        rows = []
        for lookup in ['interp', 'roundup']:          # 'roundup' reproduces V32 exactly (check)
            r, model = a1_run(config, z, sel['rule_index'], sel['lambda_index'], prim, config['a1'], lookup=lookup)
            for x in r:
                x.update(model=src['id'], rule=sel['rule'], lam_star=sel['lam'], lookup=lookup)
            rows += r
        pd.DataFrame(rows).to_csv(out/'summary.csv', index=False)
        atomic_json(out/'model.json', dict(model, selection=sel))
        mark_complete(out, signature, [out/'summary.csv', out/'model.json'])


# ----------------------------------------------------------------------------- 0.4 selection protocol
def selection(config, root, signature):
    """Three ways to pick (rule, lambda) using validation data only, evaluated on test:
    (a) V32: best validation net Sharpe over (rule, lambda) jointly (noisy with one validation year);
    (b) rule = best validation net Sharpe averaged over ALL lambdas (rules are about costs, which are
        stable); lambda = the one whose VALIDATION volatility is closest to equal weight's (lambda is a
        risk preference, not a return knob, so it is matched on risk, not chosen on Sharpe);
    (c) one rule = best validation net Sharpe pooled over all sources whose validation year is not later
        than this fold's (expanding, no look-ahead), lambda risk-matched as in (b);
    (d) one rule pooled over ALL validation years (2016-2022): the protocol frozen for 2025. Its
        2017-2024 test numbers are reported for completeness but are not out of sample for early folds."""
    out = Path(root)/'p0select'
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        prim = config['primary_cost_bps']
        srcs = v32_sources(config)
        loaded = {s['id']: rules_npz(config, s['id']) for s in srcs}
        benches = {}
        pooled = None
        val_sh = {}
        for s in srcs:
            z = loaded[s['id']]
            val = z['tag'] == 0
            x = z['ret'][:, :, val] - prim/1e4*z['turnover'][:, :, val] - z['cash_return'][val]
            sh = x.mean(-1)/np.maximum(x.std(-1), 1e-12)
            val_sh[s['id']] = sh.mean(1)
            pooled = sh.mean(1) if pooled is None else pooled + sh.mean(1)
        rules = list(loaded[srcs[0]['id']]['rules'])
        pooled_rule = int(np.argmax(pooled))
        rows = []
        for s in srcs:
            z = loaded[s['id']]
            w = s['fold']
            if w not in benches:
                benches[w] = bench_npz(config, w)
            bz = benches[w]
            ew_i = list(bz['names']).index('equal_weight_95_5')
            daily = list(bz['rules']).index('daily')
            if not np.array_equal(bz['dates'], z['dates']):
                raise ValueError('Benchmark and model dates differ.')
            val, test = z['tag'] == 0, z['tag'] == 1
            rf = z['cash_return']
            ew_val_vol = bz['ret'][daily, ew_i, val].std()
            x = z['ret'][:, :, val] - prim/1e4*z['turnover'][:, :, val] - rf[val]
            sh = x.mean(-1)/np.maximum(x.std(-1), 1e-12)
            choices = {}
            k, g = np.unravel_index(int(np.argmax(sh)), sh.shape)
            choices['a_joint_validation_sharpe'] = (int(k), int(g))
            kb = int(np.argmax(sh.mean(1)))
            gb = int(np.argmin(np.abs(z['ret'][kb][:, val].std(-1) - ew_val_vol)))
            choices['b_rule_avg_lambda_riskmatched'] = (kb, gb)
            # (c) expanding: pool only validation years that END no later than this source's own validation
            # year (no look-ahead into later years); (d) all validation years 2016-2022 pooled: this is the
            # rule frozen for the 2025 holdout, and its 2017-2024 test numbers are NOT out of sample for the
            # earlier folds (it has seen later validation years).
            earlier = [o['id'] for o in srcs if o['window'][1] <= s['window'][1]]
            ke = int(np.argmax(np.sum([val_sh[i] for i in earlier], 0)))
            ge = int(np.argmin(np.abs(z['ret'][ke][:, val].std(-1) - ew_val_vol)))
            choices['c_expanding_pooled_rule_lambda_riskmatched'] = (ke, ge)
            gc = int(np.argmin(np.abs(z['ret'][pooled_rule][:, val].std(-1) - ew_val_vol)))
            choices['d_all_validation_pooled_rule_FOR_2025_ONLY'] = (pooled_rule, gc)
            ew_net = bz['ret'][daily, ew_i, test] - prim/1e4*bz['turnover'][daily, ew_i, test]
            for name, (k, g) in choices.items():
                net = z['ret'][k, g, test] - prim/1e4*z['turnover'][k, g, test]
                row = dict(model=s['id'], fold=w, architecture=s['architecture'], protocol=name, rule=rules[k],
                           lam=float(z['lambdas'][g]))
                row.update(metrics(z['ret'][k, g, test], z['turnover'][k, g, test], rf[test], config['costs_bps']))
                row['turnover_per_year'] = float(z['turnover'][k, g, test].mean()*252)
                diff = (net - rf[test]) - (ew_net - rf[test])
                both = np.column_stack([net - rf[test], ew_net - rf[test]])
                boot = block_bootstrap(np.arange(len(net)), statistic=lambda ix: sharpe(both[ix.astype(int), 0]) - sharpe(both[ix.astype(int), 1]),
                                       block=21, resamples=500, seed=1)
                row.update(ew_sharpe_net=float(sharpe(ew_net - rf[test])), sharpe_minus_ew=float(sharpe(net - rf[test]) - sharpe(ew_net - rf[test])),
                           sharpe_minus_ew_lo=float(np.quantile(boot, 0.05)), sharpe_minus_ew_hi=float(np.quantile(boot, 0.95)),
                           mean_excess_return_vs_ew=float(diff.mean()*252))
                rows.append(row)
        pd.DataFrame(rows).to_csv(out/'summary.csv', index=False)
        atomic_json(out/'protocol_for_2025.json', dict(
            frozen_rule=rules[pooled_rule], lambda_rule='risk-matched to equal weight volatility on the validation year',
            note='Selected with validation windows only (2016, 2018, 2020, 2022), before any 2025 data was opened.'))
        mark_complete(out, signature, [out/'summary.csv', out/'protocol_for_2025.json'])


# ----------------------------------------------------------------------------- 0.5 data audit
def audit(config, root, signature):
    """Delisting / survivorship check of the CRSP data behind every fold (no 2025 data is used)."""
    out = Path(root)/'p0audit'
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        import torch
        raw = Path(config['audit']['legacy_raw'])
        cols = ['date', 'permno', 'ret']
        parts = []
        for chunk in pd.read_csv(raw, usecols=cols, dtype={'permno': 'int64', 'ret': 'string'}, chunksize=2_000_000):
            chunk = chunk[chunk['date'] >= '2011-12-01']
            if len(chunk):
                parts.append(chunk)
        crsp = pd.concat(parts, ignore_index=True)
        crsp['ret_num'] = pd.to_numeric(crsp['ret'], errors='coerce')
        crsp['ret_code'] = crsp['ret'].where(crsp['ret_num'].isna())
        last_any = crsp.groupby('permno')['date'].max()
        last_valid = crsp.dropna(subset=['ret_num']).groupby('permno')['date'].max()
        end = '2024-12-31'
        rows, events = [], []
        for fold in config['folds']:
            p = torch.load(Path(config['prep']['root'])/'prepared'/fold['name']/'prepared.pt', map_location='cpu', weights_only=False)
            b = p['bundle']
            permnos = [int(x) for x in b['permnos'][:-1]]
            dates = pd.DatetimeIndex(b['dates'])
            mask = np.asarray(b['tradable_mask'])[:, :-1]
            test = (dates >= pd.Timestamp(fold['test_start'])) & (dates <= pd.Timestamp(fold['test_end']))
            n_exit = n_missing_last = 0
            weight_at_exit = []
            for j, pm in enumerate(permnos):
                la = last_any.get(pm)
                if la is None or la >= end:
                    continue
                la_ts = pd.Timestamp(la)
                if not (pd.Timestamp(fold['test_start']) <= la_ts <= pd.Timestamp(fold['test_end'])):
                    continue
                n_exit += 1
                lv = last_valid.get(pm)
                last_row = crsp[(crsp['permno'] == pm) & (crsp['date'] == la)]
                missing = bool(last_row['ret_num'].isna().all())
                n_missing_last += missing
                tradable_days = np.flatnonzero(mask[:, j] > 0.5)
                last_trad = dates[tradable_days[-1]] if len(tradable_days) else pd.NaT
                n_trad = int(mask[np.searchsorted(dates, last_trad), :].sum()) if pd.notna(last_trad) else 0
                weight_at_exit.append(0.95/max(n_trad, 1))
                events.append(dict(fold=fold['name'], permno=pm, last_crsp_date=la, last_valid_return_date=lv,
                                   last_return_missing=missing, last_return_code=str(last_row['ret_code'].iloc[0]) if missing and len(last_row) else '',
                                   last_tradable_in_bundle=str(last_trad.date()) if pd.notna(last_trad) else '',
                                   equal_weight_at_exit=weight_at_exit[-1]))
            years = test.sum()/252
            wsum = float(np.sum(weight_at_exit))
            rows.append(dict(fold=fold['name'], universe=len(permnos), crsp_exits_in_test=n_exit,
                             exits_with_missing_last_return=n_missing_last, test_years=float(years),
                             equal_weight_exposure_at_exits=wsum,
                             ew_annual_impact_if_minus30pct=-0.30*wsum/years, ew_annual_impact_if_minus100pct=-1.0*wsum/years))
        pd.DataFrame(rows).to_csv(out/'summary.csv', index=False)
        pd.DataFrame(events).to_csv(out/'exit_events.csv', index=False)
        files = [out/'summary.csv', out/'exit_events.csv']
        mark_complete(out, signature, files)


def audit_ciz(config, root, signature):
    """2024 overlap between the legacy CRSP pull (to 2024-12-31) and the CIZ (v2) pull saved from the
    notebook: are returns identical, and do the CIZ returns carry delisting returns on exit days?
    Only 2024 rows are read; 2025 stays unopened until Phase 3."""
    out = Path(root)/'p0audit_ciz'
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        ciz = Path(config['audit']['ciz_2024_2025'])
        v2 = pd.read_parquet(ciz, columns=['permno', 'dlycaldt', 'dlyret'])
        v2['dlycaldt'] = pd.to_datetime(v2['dlycaldt'])
        v2 = v2[v2['dlycaldt'] <= pd.Timestamp('2024-12-31')].copy()
        v2['dlyret'] = pd.to_numeric(v2['dlyret'], errors='coerce')
        parts = []
        for chunk in pd.read_csv(Path(config['audit']['legacy_raw']), usecols=['date', 'permno', 'ret'],
                                 dtype={'permno': 'int64', 'ret': 'string'}, chunksize=2_000_000):
            chunk = chunk[chunk['date'] >= '2024-01-01']
            if len(chunk):
                parts.append(chunk)
        old = pd.concat(parts, ignore_index=True)
        old['date'] = pd.to_datetime(old['date'])
        old['ret_num'] = pd.to_numeric(old['ret'], errors='coerce')
        m = old.merge(v2, left_on=['permno', 'date'], right_on=['permno', 'dlycaldt'], how='inner')
        both = m.dropna(subset=['ret_num', 'dlyret'])
        diff = (both['ret_num'] - both['dlyret']).abs()
        last_old = old.groupby('permno')['date'].max()
        exits = last_old[last_old < pd.Timestamp('2024-12-31')]
        rows = []
        for pm, d_last in exits.items():
            new = v2[(v2['permno'] == pm) & (v2['dlycaldt'] == d_last)]['dlyret']
            leg = old[(old['permno'] == pm) & (old['date'] == d_last)]['ret_num']
            later = v2[(v2['permno'] == pm) & (v2['dlycaldt'] > d_last)]
            rows.append(dict(permno=int(pm), legacy_last_date=str(d_last.date()),
                             legacy_last_return=float(leg.iloc[0]) if len(leg) and pd.notna(leg.iloc[0]) else np.nan,
                             ciz_return_same_day=float(new.iloc[0]) if len(new) and pd.notna(new.iloc[0]) else np.nan,
                             ciz_rows_after_legacy_end_2024=int(len(later))))
        pd.DataFrame(rows).to_csv(out/'exits_2024.csv', index=False)
        ex = pd.DataFrame(rows)
        note = dict(overlap_rows=int(len(both)), share_identical_1e6=float((diff < 1e-6).mean()) if len(both) else None,
                    max_abs_difference=float(diff.max()) if len(both) else None, legacy_exits_2024=int(len(exits)),
                    exits_where_ciz_return_differs=int(((ex.legacy_last_return - ex.ciz_return_same_day).abs() > 1e-6).sum()) if len(ex) else 0)
        atomic_json(out/'note.json', note)
        mark_complete(out, signature, [out/'exits_2024.csv', out/'note.json'])
