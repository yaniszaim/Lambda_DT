"""V31 report: walk-forward performance on every session, costs, calibration, controllers,
matched-risk comparisons and paired tests. Reads only completed evaluation folders."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ANNUAL = 252


# ----------------------------------------------------------------------------- metrics
def metrics(ret, turnover, cash_return, costs_bps):
    r = np.asarray(ret, np.float64)
    turnover = np.asarray(turnover, np.float64)
    rf = np.asarray(cash_return, np.float64)
    out = dict(sessions=len(r))
    for bps in costs_bps:
        net = r - bps/1e4*turnover
        tag = '' if bps == 0 else f'_net{bps:g}bp'
        wealth = np.cumprod(1+net)
        out['cagr'+tag] = float(np.expm1(np.log1p(net).sum()*ANNUAL/max(len(net), 1)))
        excess = net - rf
        sd = excess.std(ddof=1) if len(net) > 1 else np.nan
        out['sharpe'+tag] = float(excess.mean()/sd*np.sqrt(ANNUAL)) if sd and sd > 0 else np.nan
        if bps == 0:
            out['ann_vol'] = float(r.std(ddof=1)*np.sqrt(ANNUAL)) if len(r) > 1 else np.nan
            out['max_drawdown'] = float((wealth/np.maximum.accumulate(wealth) - 1).min())
            out['rms_vol'] = float(np.sqrt((r*r).mean()*ANNUAL))
    out['mean_turnover'] = float(turnover.mean())
    out['annual_cost_10bp'] = float(10/1e4*turnover.mean()*ANNUAL)
    return out


def block_bootstrap(x, statistic=np.mean, block=21, resamples=2000, seed=0):
    """Circular block bootstrap of a statistic of a daily series."""
    x = np.asarray(x, np.float64)
    n = len(x)
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n/block))
    out = np.empty(resamples)
    for i in range(resamples):
        starts = rng.integers(0, n, k)
        idx = (starts[:, None] + np.arange(block)[None, :]).reshape(-1)[:n] % n
        out[i] = statistic(x[idx])
    return out


def sharpe(x):
    s = x.std(ddof=1)
    return x.mean()/s*np.sqrt(ANNUAL) if s > 0 else np.nan


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    adjusted = np.full(len(p), np.nan)
    running = 0.0
    m = int(np.isfinite(p).sum())
    for rank, i in enumerate(order):
        if not np.isfinite(p[i]):
            continue
        running = max(running, min(1.0, (m-rank)*p[i]))
        adjusted[i] = running
    return adjusted


# ----------------------------------------------------------------------------- loading
def load_evaluations(root):
    rows = {}
    for folder in sorted((Path(root)/'evaluations').glob('*')):
        meta_path = folder/'complete.json'
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        task = meta['task']
        daily = dict(np.load(folder/'daily.npz'))
        requests = json.loads((folder/'requests.json').read_text())
        summary = pd.read_csv(folder/'summary.csv')
        episodes = pd.read_csv(folder/'episodes.csv') if (folder/'episodes.csv').stat().st_size > 1 else pd.DataFrame()
        rows[task['id']] = dict(task=task, daily=daily, requests=requests, summary=summary, episodes=episodes)
    return rows


def fold_order(config):
    return [f['name'] for f in config['folds']]


# ----------------------------------------------------------------------------- report
def report(config, root, out=None):
    root = Path(root)
    out = Path(out) if out else root/'report'
    out.mkdir(parents=True, exist_ok=True)
    ev = load_evaluations(root)
    costs = config['costs_bps']
    if not ev:
        raise RuntimeError('No completed evaluations yet.')

    # 1. Every request of every evaluation, on its own window.
    frames = []
    for item in ev.values():
        t = item['task']
        s = item['summary'].copy()
        for key, column in [('seed', 'seed'), ('arm', 'arm'), ('fold', 'fold'), ('kind', 'task_kind'), ('id', 'task')]:
            s.insert(0, column, t[key])
        frames.append(s)
    per_window = pd.concat(frames, ignore_index=True)
    per_window.to_csv(out/'per_window.csv', index=False)

    # 2. Walk-forward: concatenate the folds' test windows (every session 2017-2024).
    folds = fold_order(config)
    fits = {k: v for k, v in ev.items() if v['task']['kind'] == 'fit'}
    groups = {}
    for item in fits.values():
        t = item['task']
        groups.setdefault((t['arm'], t['seed']), {})[t['fold']] = item
    wf_rows, wf_daily = [], {}
    for (arm, seed), by_fold in sorted(groups.items()):
        present = [f for f in folds if f in by_fold]
        ids = [r['id'] for r in by_fold[present[0]]['requests']]
        for j, rid in enumerate(ids):
            parts = [by_fold[f]['daily'] for f in present]
            ret = np.concatenate([p['ret'][j] for p in parts])
            turn = np.concatenate([p['turnover'][j] for p in parts])
            cash = np.concatenate([p['cash_return'] for p in parts])
            dates = np.concatenate([p['dates'] for p in parts])
            wf_daily[(arm, seed, rid)] = (ret, turn, cash, dates)
            req = by_fold[present[0]]['requests'][j]
            row = dict(arm=arm, seed=seed, request=rid, kind=req['kind'], lambda_value=req.get('lam'),
                       goal_fraction=req.get('fraction'), mode=req.get('mode'), loss=req.get('loss'),
                       target=req.get('target'), eta=req.get('eta'), base_lambda=req.get('base_lambda'),
                       folds_present=len(present), complete_walk_forward=len(present) == len(folds),
                       first_date=str(dates[0]), last_date=str(dates[-1]))
            row.update(metrics(ret, turn, cash, costs))
            wf_rows.append(row)
    walk = pd.DataFrame(wf_rows)
    if len(walk):
        walk.to_csv(out/'walk_forward.csv', index=False)
        seed_mean = (walk.groupby(['arm', 'request', 'kind'], dropna=False)
                     .agg({c: 'mean' for c in walk.columns if walk[c].dtype.kind == 'f' and c not in
                           ['lambda_value', 'goal_fraction', 'target', 'eta', 'base_lambda']})
                     .reset_index())
        seed_mean.to_csv(out/'walk_forward_seed_mean.csv', index=False)

    # 3. Benchmarks on the same sessions.
    bench_rows = []
    for name in folds + ['v30']:
        f = root/('prepared/'+name if name != 'v30' else 'diagnostics/v30')/'benchmarks.npz'
        if f.exists():
            z = np.load(f)
            for i, b in enumerate(z['names']):
                row = dict(window=name, benchmark=str(b))
                row.update(metrics(z['ret'][i], z['turnover'][i], z['cash_return'], costs))
                bench_rows.append(row)
    wf_bench = []
    fold_bench = {f: np.load(root/'prepared'/f/'benchmarks.npz') for f in folds
                  if (root/'prepared'/f/'benchmarks.npz').exists()}
    if len(fold_bench) == len(folds):
        names = [str(x) for x in fold_bench[folds[0]]['names']]
        for i, b in enumerate(names):
            ret = np.concatenate([fold_bench[f]['ret'][i] for f in folds])
            turn = np.concatenate([fold_bench[f]['turnover'][i] for f in folds])
            cash = np.concatenate([fold_bench[f]['cash_return'] for f in folds])
            row = dict(window='walk_forward', benchmark=b)
            row.update(metrics(ret, turn, cash, costs))
            wf_bench.append(row)
    pd.DataFrame(bench_rows + wf_bench).to_csv(out/'benchmarks.csv', index=False)

    # 4. Calibration of goal labels (RTG and realized variance): achieved vs requested.
    cal_rows = []
    for item in ev.values():
        e = item['episodes']
        if not len(e):
            continue
        t = item['task']
        for lam, g in e.groupby('lambda_value', dropna=False):
            g = g.copy()
            means = g.groupby('goal_fraction')[['requested', 'achieved']].mean().sort_index()
            span = means.requested.iloc[-1] - means.requested.iloc[0]
            slope_ends = (means.achieved.iloc[-1]-means.achieved.iloc[0])/span if span else np.nan
            # Within-episode slope: same market path, different requests.
            g['req_c'] = g.requested - g.groupby('episode_start').requested.transform('mean')
            g['ach_c'] = g.achieved - g.groupby('episode_start').achieved.transform('mean')
            denom = (g.req_c**2).sum()
            slope_within = float((g.req_c*g.ach_c).sum()/denom) if denom > 0 else np.nan
            cal_rows.append(dict(task=t['id'], kind=t['kind'], fold=t['fold'], arm=t['arm'], seed=t['seed'],
                                 label=g.label.iloc[0], lambda_value=lam, episodes=g.episode_start.nunique(),
                                 slope_low_high=slope_ends, slope_within_episode=slope_within,
                                 requested_low=means.requested.iloc[0], requested_high=means.requested.iloc[-1],
                                 achieved_low=means.achieved.iloc[0], achieved_high=means.achieved.iloc[-1]))
    calibration = pd.DataFrame(cal_rows)
    calibration.to_csv(out/'calibration.csv', index=False)

    # 5. Reliability (rho) next to the measured slopes.
    rho = []
    for name in folds + ['v30']:
        f = root/('prepared/'+name if name != 'v30' else 'diagnostics/v30')/'rho.csv'
        if f.exists():
            r = pd.read_csv(f)
            r.insert(0, 'window', name)
            rho.append(r)
    if rho:
        rho = pd.concat(rho, ignore_index=True)
        rho.to_csv(out/'rho.csv', index=False)
        if len(calibration):
            cal = calibration.copy()
            cal['window'] = cal.fold
            measured = cal.groupby(['window', 'label']).slope_within_episode.mean().rename('measured_slope')
            within = rho[rho.lambda_value.astype(str) != 'all']
            pooled = rho[rho.lambda_value.astype(str) == 'all'].set_index(['window', 'label']).persistent_share_rho
            table = pd.concat([within.groupby(['window', 'label']).persistent_share_rho.mean().rename('rho_within_lambda'),
                               pooled.rename('rho_pooled_all_teachers'), measured], axis=1).reset_index()
            table.to_csv(out/'rho_vs_slope.csv', index=False)

    # 6. Controllers: realized risk vs budget, guarantee check, and lambda vs cash at equal budget.
    from controllers import guarantee_slack
    c = config['controllers']
    width = np.log(config['dense_lambdas'][-1]/config['dense_lambdas'][0]) + c['cash_extension']
    ctrl_rows, pair_rows = [], []
    # The controller restarts at the start of every test window, so a walk-forward series is
    # len(folds) separate runs: the guarantee's finite-sample term applies once per run.
    sources = [('walk_forward', k, v) for k, v in wf_daily.items()]
    segments = {'walk_forward': len(folds), 'v30': 1}
    for item in ev.values():
        if item['task']['kind'] == 'v30eval':
            for j, r in enumerate(item['requests']):
                d = item['daily']
                sources.append(('v30', (item['task']['arm'], item['task']['seed'], r['id']),
                                (d['ret'][j], d['turnover'][j], d['cash_return'], d['dates'])))
    req_lookup = {}
    for item in ev.values():
        for r in item['requests']:
            req_lookup[r['id']] = r
    daily_by = {}
    for window, (arm, seed, rid), (ret, turn, cash, dates) in sources:
        daily_by[(window, arm, seed, rid)] = (ret, turn, cash)
        r = req_lookup[rid]
        if r['kind'] != 'controller':
            continue
        row = dict(window=window, arm=arm, seed=seed, request=rid, mode=r['mode'], loss=r['loss'],
                   target=r['target'], eta=r['eta'], base_lambda=r['base_lambda'])
        row.update(metrics(ret, turn, cash, costs))
        row['realized_over_target'] = row['rms_vol']/r['target']
        breach = (ret < -1.6448536269514722*r['target']/np.sqrt(ANNUAL)).mean()
        row['breach_rate'] = float(breach)
        if r['loss'] == 'variance':
            L = np.minimum(ret.astype(float)**2/(r['target']**2/ANNUAL), c['variance_cap'])
            row.update(mean_loss=float(L.mean()), loss_target=1.0)
        elif r['loss'] == 'breach':
            row.update(mean_loss=float(breach), loss_target=c['breach_alpha'])
        if r['mode'] != 'exante':
            runs = segments[window]
            slack = runs*guarantee_slack(r['loss'], r['eta'], len(ret)/runs, width, c['variance_cap'])
            row['guarantee_bound'] = row['loss_target'] + slack
            row['within_guarantee'] = bool(row['mean_loss'] <= row['guarantee_bound'] + 1e-12)
        ctrl_rows.append(row)
    controllers = pd.DataFrame(ctrl_rows)
    controllers.to_csv(out/'controllers.csv', index=False)
    # Key test: lambda_cash vs cash_only with the same budget, loss and step size.
    for (window, arm, seed, rid), (ret, turn, cash) in daily_by.items():
        r = req_lookup[rid]
        if r['kind'] != 'controller' or r['mode'] != 'lambda_cash':
            continue
        for base in c['cash_only_lambdas']:
            other = rid.replace('ctrl_lambda_cash', 'ctrl_cash_only') + f'_lam{base:g}'
            if (window, arm, seed, other) not in daily_by:
                continue
            ret2, turn2, _ = daily_by[(window, arm, seed, other)]
            for bps in [0, 10]:
                x = (ret - bps/1e4*turn) - cash
                y = (ret2 - bps/1e4*turn2) - cash
                diff = x - y
                boot = block_bootstrap(diff)
                pair_rows.append(dict(window=window, arm=arm, seed=seed, lambda_controller=rid,
                                      cash_controller=other, cost_bps=bps,
                                      sharpe_lambda=sharpe(x), sharpe_cash=sharpe(y),
                                      vol_lambda=x.std()*np.sqrt(ANNUAL), vol_cash=y.std()*np.sqrt(ANNUAL),
                                      mean_diff_annual=diff.mean()*ANNUAL,
                                      ci_low=np.quantile(boot, .025)*ANNUAL, ci_high=np.quantile(boot, .975)*ANNUAL,
                                      p_value=float(min(1, 2*min((boot <= 0).mean(), (boot >= 0).mean())))))
    pairs = pd.DataFrame(pair_rows)
    if len(pairs):
        pairs['p_holm'] = np.nan
        for key, g in pairs.groupby(['window', 'cost_bps']):
            pairs.loc[g.index, 'p_holm'] = holm(g.p_value.values)
    pairs.to_csv(out/'lambda_vs_cash.csv', index=False)

    # 7. Arms vs lambda-only Transformer: same lambda (paired daily) and at matched realized risk.
    paired, matched = [], []
    if len(walk):
        complete_wf = walk[walk.complete_walk_forward & (walk.kind == 'fixed')]
        ref_arm = 'tf_lambda'
        for (arm, seed), g in complete_wf.groupby(['arm', 'seed']):
            if arm == ref_arm:
                continue
            ref = complete_wf[(complete_wf.arm == ref_arm) & (complete_wf.seed == seed)]
            if not len(ref):
                continue
            # (a) matched realized risk: interpolate the reference frontier (vol -> CAGR).
            fr = ref.sort_values('ann_vol')
            for _, row in g.iterrows():
                for tag in ['', '_net10bp']:
                    if not fr.ann_vol.min() <= row.ann_vol <= fr.ann_vol.max():
                        gap = np.nan
                    else:
                        gap = row['cagr'+tag] - np.interp(row.ann_vol, fr.ann_vol, fr['cagr'+tag])
                    matched.append(dict(arm=arm, seed=seed, request=row.request, ann_vol=row.ann_vol,
                                        cost=tag or 'gross', cagr=row['cagr'+tag],
                                        cagr_gap_vs_tf_lambda_at_same_vol=gap))
            # (b) same lambda, paired daily differences (only where the reference has that lambda).
            for _, row in g.iterrows():
                if pd.isna(row.lambda_value) or str(row.request).startswith('goal'):
                    continue  # RTG-only / variance arms ignore lambda: compare them at matched risk only
                ref_id = f'lam{row.lambda_value:.4g}'
                key_a, key_b = (arm, seed, row.request), (ref_arm, seed, ref_id)
                if key_a not in wf_daily or key_b not in wf_daily:
                    continue
                if row.goal_fraction == row.goal_fraction and row.goal_fraction not in (.5,):
                    continue
                ra, ta, cash, _ = wf_daily[key_a]
                rb, tb, _, _ = wf_daily[key_b]
                for bps in [0, 10]:
                    diff = (ra - bps/1e4*ta) - (rb - bps/1e4*tb)
                    boot = block_bootstrap(diff)
                    paired.append(dict(arm=arm, seed=seed, request=row.request, reference=ref_id, cost_bps=bps,
                                       mean_diff_annual=diff.mean()*ANNUAL,
                                       ci_low=np.quantile(boot, .025)*ANNUAL, ci_high=np.quantile(boot, .975)*ANNUAL,
                                       p_value=float(min(1, 2*min((boot <= 0).mean(), (boot >= 0).mean())))))
    paired = pd.DataFrame(paired)
    if len(paired):
        paired['p_holm'] = np.nan
        for bps, g in paired.groupby('cost_bps'):
            paired.loc[g.index, 'p_holm'] = holm(g.p_value.values)
    paired.to_csv(out/'paired_vs_tf_lambda.csv', index=False)
    pd.DataFrame(matched).to_csv(out/'matched_risk_vs_tf_lambda.csv', index=False)

    # 8. A short text overview of coverage.
    lines = [f'Completed evaluations: {len(ev)}',
             f'Walk-forward groups (arm, seed): {len(groups)}; complete: '
             f'{sum(len(v) == len(folds) for v in groups.values())}',
             'Files: per_window.csv, walk_forward*.csv, benchmarks.csv, calibration.csv, rho*.csv, '
             'controllers.csv, lambda_vs_cash.csv, paired_vs_tf_lambda.csv, matched_risk_vs_tf_lambda.csv']
    (out/'README.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)
    return out
