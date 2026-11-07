"""V28 causal request interventions, restartable rollouts and evidence tables."""
from __future__ import annotations

from functools import lru_cache
import gc
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import lambda_regimes_v28 as study
import lambda_rtg_v27 as base
import joint_evaluation_v27 as old
import rtg_data_v26 as data
from metrics import compute_policy_diagnostics


def scenarios(settings, model='C_joint', extra=True):
    rows = []
    def add(lam, q, family='grid', feedback='portfolio', rule='fixed', support_mode='global'):
        rows.append(dict(scenario=len(rows), lambda_value=float(lam), goal_fraction=float(q),
            family=family, feedback=feedback, rule=rule, support_mode=support_mode, request_type='common'))
    for q in settings['training']['goal_grid']:
        for lam in settings['training']['lambda_grid']:
            add(lam, q)
    if extra and model in ['C_joint', 'F_joint_mlp']:
        for feedback in ['benchmark', 'clock']:
            for q in settings['diagnostic_goals']:
                for lam in settings['diagnostic_lambdas']:
                    add(lam, q, 'feedback', feedback)
        for rule in ['cautious', 'recovery']:
            for lam in settings['diagnostic_lambdas']:
                add(lam, .5, 'adaptive', rule=rule)
        for rule, q in [('fixed', .1), ('fixed', .5), ('fixed', .9), ('cautious', .5), ('recovery', .5)]:
            for lam in settings['diagnostic_lambdas']:
                add(lam, q, 'conditional', rule=rule, support_mode='regime')
    if extra and model == 'B_lambda_only':
        for rule in ['cautious', 'recovery']:
            add(1., .5, 'lambda_adaptive', rule=rule)
    return rows


class RequestSupport:
    def __init__(self, original, regimes, settings):
        self.p, self.regimes, self.s = original, regimes, settings
        self.cache = {}; self.rows = []

    def conditional_bounds(self, horizon, regime):
        key = (int(horizon), int(regime))
        if key in self.cache:
            return self.cache[key]
        d = self.p['dataset']; ix = np.arange(d.fit_stop)
        eligible = ix[(d.codec.horizons[:d.fit_stop] == horizon) &
            (self.regimes.regime.to_numpy()[d.starts[:d.fit_stop]] == regime)]
        counts = len(np.unique(d.starts[eligible])); lows, highs = [], []
        for lam, members in d.by_lambda.items():
            values = np.concatenate([d.trajectories[i]['raw_rtg'][eligible] for i in members])
            lo, hi = (np.quantile(values, self.s['training']['support_quantiles']) if len(values)
                      else (np.nan, np.nan))
            self.rows.append(dict(horizon=int(horizon), regime=int(regime), lambda_value=lam,
                distinct_episodes=counts, labels=len(values), low=lo, high=hi,
                count_sufficient=counts >= self.s['support_min_episodes']))
            lows.append(lo); highs.append(hi)
        result = (max(lows), min(highs), '')
        if regime < 0 or counts < self.s['support_min_episodes']:
            result = (np.nan, np.nan, 'insufficient_distinct_training_episodes')
        elif not np.isfinite(result[:2]).all() or result[1] <= result[0]:
            result = (np.nan, np.nan, 'empty_conditional_overlap')
        self.cache[key] = result
        return result

    def initial(self, scenario, step):
        d = self.p['dataset']; horizon = int(d.codec.horizons[step])
        stress = bool(self.regimes.iloc[step].stress); q = scenario['goal_fraction']
        lam = scenario['lambda_value']; fallback = ''
        if scenario['family'] == 'lambda_adaptive':
            lam = (20. if scenario['rule'] == 'cautious' else .05) if stress else 1.
        elif scenario['rule'] != 'fixed':
            q = (.1 if scenario['rule'] == 'cautious' else .9) if stress else .5
        if scenario['support_mode'] == 'regime':
            low, high, fallback = self.conditional_bounds(horizon, self.regimes.iloc[step].regime)
            if fallback:
                low, high = old.bounds(self.p, horizon, self.s['training']); q = .5
        else:
            low, high = old.bounds(self.p, horizon, self.s['training'])
        goal = low+q*(high-low) if np.isfinite(low+high) and high > low else np.nan
        return float(goal), float(lam), float(q), fallback


def audit_regimes(original, regimes, settings, root):
    root = Path(root); support = RequestSupport(original, regimes, settings)
    base.csv(root/'audits/regimes.csv', regimes)
    records = []
    d = original['dataset']
    for period, ix in [('training', np.arange(d.fit_stop)),
                       ('validation', old.period_steps(original, settings['training'], 'validation')),
                       ('development', old.period_steps(original, settings['training'], 'development'))]:
        for code in [-1, 0, 1, 2, 3]:
            selected = ix[regimes.regime.to_numpy()[ix] == code]
            records.append(dict(period=period, regime=code, days=len(selected),
                                distinct_episodes=len(np.unique(d.starts[selected]))))
        for step in ix:
            if step == ix[0] or d.starts[step] == step:
                support.conditional_bounds(d.codec.horizons[step], regimes.iloc[step].regime)
    base.csv(root/'audits/regime_counts.csv', pd.DataFrame(records))
    base.csv(root/'audits/conditional_request_support.csv', pd.DataFrame(support.rows))
    budget = []
    for model in study.PARENT_MODELS:
        rows = scenarios(settings, model)
        budget.append(dict(model=model, reused_grid_requests=sum(r['family'] == 'grid' for r in rows),
                           new_requests=sum(r['family'] != 'grid' for r in rows),
                           seeds=len(settings['training']['seeds']), periods=2))
    base.csv(root/'inference_plan.csv', pd.DataFrame(budget))
    return pd.DataFrame(records), pd.DataFrame(support.rows), pd.DataFrame(budget)


@torch.no_grad()
def rollout(policy, prepared, original, regimes, settings, sweep, period,
            resume_path=None, signature='', interrupt_after=None):
    d, b = prepared['dataset'], prepared['bundle']
    steps = old.period_steps(prepared, settings['training'], period)
    n, k, assets = len(steps), len(sweep), d.action_dim
    support = RequestSupport(original, regimes, settings)
    arrays = dict(weights=np.zeros((k, n, assets), np.float32), returns=np.zeros((k, n)),
        goals=np.zeros((k, n)), support=np.zeros((k, n), bool),
        lambdas=np.zeros((k, n)), fallback=np.zeros((k, n), bool))
    remaining = np.zeros(k); requested = np.zeros(k); current_lambda = np.zeros(k)
    fractions = np.zeros(k); fallback_reasons = ['']*k; episodes = []; begin_episode = 0; cursor = 0
    path = Path(resume_path) if resume_path is not None else None
    if path is not None and path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved['signature']) != signature:
                raise ValueError('Stale partial rollout.')
            arrays = {key:saved[key].copy() for key in arrays}
            cursor = int(saved['cursor']); begin_episode = int(saved['begin_episode'])
            remaining = saved['remaining'].copy(); requested = saved['requested'].copy()
            current_lambda = saved['current_lambda'].copy(); fractions = saved['fractions'].copy()
            episodes = json.loads(str(saved['episodes_json'])); fallback_reasons = json.loads(str(saved['fallback_json']))
        print(f'    resume inference at date {cursor}/{n}', flush=True)
    policy.eval()

    def save():
        if path is not None:
            old.save_arrays(path, **arrays, cursor=cursor, begin_episode=begin_episode,
                remaining=remaining, requested=requested, current_lambda=current_lambda, fractions=fractions,
                episodes_json=np.array(json.dumps(episodes)), fallback_json=np.array(json.dumps(fallback_reasons)),
                signature=np.array(signature))

    for t in range(cursor, n):
        step = steps[t]
        if t == 0 or d.starts[step] != d.starts[steps[t-1]]:
            begin_episode = t
            initial = [support.initial(s, step) for s in sweep]
            requested = np.array([x[0] for x in initial]); remaining = requested.copy()
            current_lambda = np.array([x[1] for x in initial]); fractions = np.array([x[2] for x in initial])
            fallback_reasons = [x[3] for x in initial]
            if not np.isfinite(requested).all():
                raise ValueError('Unsupported request must be marked missing before rollout.')
        for j, s in enumerate(sweep):
            if s['feedback'] == 'clock':
                remaining[j] = requested[j]*d.codec.horizons[step]/d.codec.horizons[steps[begin_episode]]
            arrays['support'][j, t] = old.supported(prepared, current_lambda[j], d.codec.horizons[step], remaining[j])
        arrays['goals'][:, t] = remaining; arrays['lambdas'][:, t] = current_lambda
        arrays['fallback'][:, t] = [bool(x) for x in fallback_reasons]
        start = max(begin_episode, t-d.context_length+1)
        # Disabled controls do not create additional forward passes in a chunk.
        unique, inverse, keys = [], [], {}
        for j in range(k):
            key = (current_lambda[j] if policy.spec['use_lambda'] else 0.,
                arrays['goals'][j, start:t+1].tobytes() if policy.spec['use_rtg'] else b'')
            if key not in keys:
                keys[key] = len(unique); unique.append(j)
            inverse.append(keys[key])
        batch = old.old.model_batch(prepared, steps[start:t+1], arrays['goals'][unique, start:t+1], current_lambda[unique])
        w = policy(batch)[:, -1].numpy()[inverse]
        if not np.isfinite(w).all() or np.max(np.abs(w.sum(-1)-1)) > 1e-5 or np.min(w) < -1e-7:
            raise FloatingPointError('Invalid allocation in V28 rollout.')
        if np.max(np.abs(w*(1-b['tradable_mask'][step]))) > 1e-7:
            raise FloatingPointError('Nontradable allocation in V28 rollout.')
        arrays['weights'][:, t] = w
        arrays['returns'][:, t] = np.sum(w*b['forward_returns'][step], axis=-1)
        for j, s in enumerate(sweep):
            if s['feedback'] == 'portfolio':
                remaining[j] -= arrays['returns'][j, t]
            elif s['feedback'] == 'benchmark':
                remaining[j] -= float(regimes.iloc[step].benchmark_forward_return)
        if t == n-1 or d.starts[steps[t+1]] != d.starts[step]:
            horizon = int(d.codec.horizons[steps[begin_episode]])
            for j, s in enumerate(sweep):
                achieved = float(arrays['returns'][j, begin_episode:t+1].sum())
                episodes.append(dict(**s, episode_start=str(d.dates[steps[begin_episode]].date()),
                    episode_end=str(d.dates[step].date()), start_index=int(steps[begin_episode]),
                    regime=int(regimes.iloc[steps[begin_episode]].regime), horizon=horizon,
                    sessions=t-begin_episode+1, complete=t-begin_episode+1 == horizon,
                    nominal_horizon=horizon == settings['training']['horizon'], requested=float(requested[j]),
                    actual_lambda=float(current_lambda[j]), actual_goal_fraction=float(fractions[j]),
                    achieved=achieved, error=achieved-requested[j], fallback_reason=fallback_reasons[j],
                    support_fraction=float(arrays['support'][j, begin_episode:t+1].mean())))
        cursor = t+1
        if cursor % settings['evaluation_checkpoint_steps'] == 0 or cursor == n:
            save()
        if interrupt_after is not None and cursor >= interrupt_after:
            save(); raise InterruptedError('Synthetic evaluation interruption')
    return dict(**arrays, indices=steps, episodes=pd.DataFrame(episodes))


def metrics_for(result, sweep, prepared, original, settings):
    dates = prepared['dataset'].dates[result['indices']]; rows, years = [], []
    for j, s in enumerate(sweep):
        ep = result['episodes'][result['episodes'].scenario == s['scenario']]
        complete = ep[ep.complete & ep.nominal_horizon]
        w, r = result['weights'][j], result['returns'][j]
        met = dict(**s, available=True, **old.old.performance(r),
            **compute_policy_diagnostics(pd.DataFrame(w, index=dates, columns=prepared['bundle']['permnos'])),
            support_fraction=float(result['support'][j].mean()), fallback_fraction=float(result['fallback'][j].mean()),
            mean_requested=float(complete.requested.mean()) if len(complete) else np.nan,
            mean_achieved=float(complete.achieved.mean()) if len(complete) else np.nan,
            goal_rmse=float(np.sqrt(np.mean(complete.error**2))) if len(complete) else np.nan,
            complete_episodes=len(complete),
            request_at_nominal_horizon=old.target(original, s, settings['training']['horizon'], settings['training']))
        rows.append(met)
        for year in sorted(set(dates.year)):
            years.append(dict(**s, year=int(year), **old.old.performance(r[dates.year == year])))
    return pd.DataFrame(rows), pd.DataFrame(years)


def directory_for(root, model, seed, period):
    return Path(root)/'evaluations'/model/f'seed_{seed}'/period


def evaluate_model(policy, prepared, original, regimes, settings, root, seed, period,
                   parent=None, extras=True):
    model = policy.spec['id']; directory = directory_for(root, model, seed, period)
    sweep = scenarios(settings, model, extras); marker = directory/'complete.json'
    signature = data.digest([base.legacy.state_hash(policy.state_dict()), prepared['signature'],
        original['signature'], settings, sweep, period, data.read_json(Path(root)/'protocol.json')['signature']])
    if marker.exists():
        if data.read_json(marker)['signature'] != signature:
            raise ValueError(f'Stale V28 evaluation: {directory}')
        ix = pd.read_csv(directory/'paths_index.csv')
        if any(not Path(x).exists() for x in ix.path.unique()):
            raise RuntimeError('A reused portfolio archive is missing; restore it rather than silently recomputing.')
        return pd.read_csv(directory/'metrics.csv')
    metrics, episodes, years, index = [], [], [], []
    # Read-only reference to compatible V27 paths. No parent summary/manifest is touched.
    if parent is not None:
        parent_dir = old.evaluation_directory(parent, policy.spec, seed, period, 'selected')
        done = data.read_json(parent_dir/'complete.json')
        expected = data.digest([base.legacy.state_hash(policy.state_dict()), prepared['signature'],
                               settings['training'], old.scenarios(settings['training']), period])
        if done['signature'] != expected:
            raise ValueError('Parent evaluation no longer matches the selected checkpoint/data.')
        met = pd.read_csv(parent_dir/'metrics.csv'); ep = pd.read_csv(parent_dir/'episodes.csv')
        yr = pd.read_csv(parent_dir/'yearly.csv'); ix = pd.read_csv(parent_dir/'paths_index.csv')
        for s in [s for s in sweep if s['family'] == 'grid']:
            row = met[met.scenario == s['scenario']].iloc[0].to_dict(); row.update(s)
            row['fallback_fraction'] = 0.; row['reused_v27'] = True; metrics.append(pd.DataFrame([row]))
            if not row['available']:
                continue
            saved = ix[ix.scenario == s['scenario']].iloc[0]
            index.append(dict(**s, path=str((Path(parent)/saved.path).resolve()), row=int(saved.row), reused_v27=True))
            for table, collection in [(ep, episodes), (yr, years)]:
                part = table[table.scenario == s['scenario']].copy()
                for key, value in s.items():
                    part[key] = value
                collection.append(part)
        sweep = [s for s in sweep if s['family'] != 'grid']
    support = RequestSupport(original, regimes, settings)
    steps = old.period_steps(prepared, settings['training'], period)
    starts = [t for j, t in enumerate(steps) if j == 0 or prepared['dataset'].starts[t] != prepared['dataset'].starts[steps[j-1]]]
    available = []
    for s in sweep:
        if all(np.isfinite(support.initial(s, t)[0]) for t in starts):
            available.append(s)
        else:
            metrics.append(pd.DataFrame([dict(**s, available=False, reason='No global TRAIN request overlap at an episode horizon')]))
    for start in range(0, len(available), settings['evaluation_chunk_size']):
        chunk = available[start:start+settings['evaluation_chunk_size']]
        sub = directory/'chunks'/f'{start:04d}'; done = sub/'complete.json'
        chunk_sig = data.digest([signature, chunk])
        if done.exists():
            if data.read_json(done)['signature'] != chunk_sig:
                raise ValueError('Stale inference chunk.')
            if not all((sub/f).exists() for f in ['paths.npz', 'metrics.csv', 'episodes.csv', 'yearly.csv']):
                raise RuntimeError(f'Damaged completed evaluation: {sub}')
        else:
            print(f'{model} seed {seed} {period}: new requests {start+1}-{start+len(chunk)}/{len(available)}', flush=True)
            result = rollout(policy, prepared, original, regimes, settings, chunk, period,
                             sub/'partial.npz', chunk_sig)
            met, yr = metrics_for(result, chunk, prepared, original, settings)
            old.save_arrays(sub/'paths.npz', **{k:v for k,v in result.items() if k != 'episodes'},
                dates=prepared['dataset'].dates[result['indices']].astype(str).to_numpy(dtype='U'),
                assets=np.asarray(prepared['bundle']['permnos'], dtype='U'),
                scenarios=np.array([s['scenario'] for s in chunk]))
            base.csv(sub/'metrics.csv', met); base.csv(sub/'yearly.csv', yr); base.csv(sub/'episodes.csv', result['episodes'])
            data.write_json(done, dict(signature=chunk_sig))
            (sub/'partial.npz').unlink(missing_ok=True)
        metrics.append(pd.read_csv(sub/'metrics.csv')); episodes.append(pd.read_csv(sub/'episodes.csv'))
        years.append(pd.read_csv(sub/'yearly.csv'))
        index += [dict(**s, path=str((sub/'paths.npz').resolve()), row=j, reused_v27=False) for j, s in enumerate(chunk)]
    frame = pd.concat(metrics, ignore_index=True) if metrics else pd.DataFrame(columns=['available', 'scenario'])
    frame['model'] = model; frame['seed'] = seed; frame['period'] = period
    frame['checkpoint'] = 'selected'
    base.csv(directory/'metrics.csv', frame)
    base.csv(directory/'episodes.csv', pd.concat(episodes, ignore_index=True) if episodes else pd.DataFrame(columns=['scenario']))
    base.csv(directory/'yearly.csv', pd.concat(years, ignore_index=True) if years else pd.DataFrame(columns=['scenario']))
    base.csv(directory/'paths_index.csv', pd.DataFrame(index, columns=list(scenarios(settings)[0])+['path', 'row', 'reused_v27']))
    data.write_json(marker, dict(signature=signature, model=model, seed=seed, period=period))
    return frame


@lru_cache(maxsize=8)
def _series_archive(path):
    with np.load(path, allow_pickle=False) as a:
        return {k:a[k].copy() for k in ['returns', 'goals', 'indices', 'dates', 'support']}


def path_entry(root, row):
    directory = directory_for(root, row['model'], int(row['seed']), row['period'])
    index = pd.read_csv(directory/'paths_index.csv')
    return index[index.scenario == row['scenario']].iloc[0]


def path_series(root, row):
    entry = path_entry(root, row); arrays = _series_archive(str(entry.path)); j = int(entry.row)
    return dict(returns=arrays['returns'][j], goals=arrays['goals'][j], support=arrays['support'][j],
                indices=arrays['indices'], dates=arrays['dates'])


def all_metrics(root):
    frames = [pd.read_csv(path.parent/'metrics.csv') for path in
              sorted((Path(root)/'evaluations').glob('*/seed_*/*/complete.json'))]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def run_frozen(original, regimes, settings, root=study.OUTPUT, parent=study.PARENT):
    for name in study.PARENT_MODELS:
        for seed in settings['training']['seeds']:
            policy = study.parent_policy(name, seed, original, settings, parent)
            for period in ['validation', 'development']:
                evaluate_model(policy, original, original, regimes, settings, root, seed, period, parent)
            del policy; gc.collect()
    return summarize(root, original, regimes, settings)


def run_factorial(banks, weights, regimes, settings, root=study.OUTPUT):
    for spec in study.experiment_plan():
        for seed in settings['training']['seeds']:
            p = banks[spec['bank']]; w = weights[spec['bank']] if spec['weighted'] else None
            policy = study.load_new_policy(spec, seed, p, settings, w, root)
            for period in ['validation', 'development']:
                evaluate_model(policy, p, banks['original'], regimes, settings, root, seed, period, extras=False)
            del policy; gc.collect()
    return summarize(root, banks['original'], regimes, settings)


def baseline_row(frame, row):
    group = frame[(frame.model == row.model) & (frame.seed == row.seed) & (frame.period == row.period)]
    family, rule, support = 'grid', 'fixed', 'global'
    q, lam = row.goal_fraction, row.lambda_value
    if row.family == 'grid':
        if not np.isclose(q, .9):
            return None
        q = .1
    elif row.family == 'adaptive':
        q = .5
    elif row.family == 'conditional':
        if row.rule != 'fixed':
            family, rule = 'adaptive', row.rule
    elif row.family == 'lambda_adaptive':
        q, lam = .5, 1.
    match = group[(group.family == family) & (group.rule == rule) & (group.support_mode == support) &
                  np.isclose(group.lambda_value, lam) & np.isclose(group.goal_fraction, q)]
    return match.iloc[0] if len(match) else None


@lru_cache(maxsize=4)
def _bootstrap_indices(n, resamples, block, seed):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (resamples, int(np.ceil(n/block))))
    return ((starts[..., None]+np.arange(block)) % n).reshape(resamples, -1)[:, :n]


def conditional_interval(a, b, mask, settings, block, seed=2801):
    """Resample the common chronology, then condition; never stitch regime days."""
    ix = _bootstrap_indices(len(a), settings['training']['bootstrap_resamples'], block, seed)
    counts = mask[ix].sum(axis=1); valid = counts > 0
    points = ((b[ix]-a[ix])*mask[ix]).sum(axis=1)[valid]/counts[valid]
    low, high = np.quantile(points, [.025, .975]) if len(points) else (np.nan, np.nan)
    return dict(block=block, daily_difference_low=low, daily_difference_high=high)


def summarize(root, original, regimes, settings):
    root = Path(root); frame = all_metrics(root)
    if frame.empty:
        raise RuntimeError('No completed V28 evaluations.')
    inputs = [(str(p.relative_to(root)), hashlib.sha256(p.read_bytes()).hexdigest()) for p in
              sorted((root/'evaluations').glob('*/seed_*/*/metrics.csv'))]
    signature = data.digest([data.read_json(root/'protocol.json')['signature'], inputs, settings,
                            original['signature'], data.array_digest(regimes.regime.to_numpy())])
    marker = root/'summary/complete.json'
    expected = ['metrics.csv', 'intervention_intervals.csv', 'regime_attribution.csv',
        'lambda_effects.csv', 'paired_model_points.csv', 'paired_model_intervals.csv',
        'teacher_loss_factorial.csv', 'validation_rule_choices.csv', 'selected_rule_per_seed.csv',
        'selected_rule_intervals.csv', 'interpretation.json']
    if marker.exists() and data.read_json(marker)['signature'] == signature:
        if not all((root/'summary'/name).exists() for name in expected):
            raise RuntimeError('Damaged completed summary; restore the missing summary files.')
        print('REUSE completed paired comparisons and regime attribution.', flush=True)
        return pd.read_csv(root/'summary/metrics.csv')
    base.csv(root/'summary/metrics.csv', frame)
    usable = frame[frame.available == True].copy()
    pairs, conditions, curves = [], [], []
    for _, row in usable.iterrows():
        reference = baseline_row(usable, row)
        if reference is None:
            continue
        a, b = path_series(root, reference), path_series(root, row)
        if not np.array_equal(a['dates'], b['dates']):
            raise ValueError('Paired paths must have identical dates.')
        meta = {k:row[k] for k in ['model', 'seed', 'period', 'scenario', 'family', 'rule', 'feedback', 'lambda_value', 'goal_fraction', 'support_mode']}
        meta['reference_scenario'] = int(reference.scenario)
        for block in settings['training']['bootstrap_blocks']:
            pairs.append(dict(**meta, **old.paired_bootstrap(a['returns'], b['returns'], settings['training'], block)))
        codes = regimes.regime.to_numpy()[a['indices']]
        # Loss classification uses the reference policy's already earned returns,
        # not the intervention's future path or a post-hoc year label.
        past = pd.Series(a['returns']).rolling(21, min_periods=1).sum().shift(1).fillna(0).to_numpy()
        masks = [('regime', str(code), codes == code) for code in [-1, 0, 1, 2, 3]]
        masks += [('prior_portfolio_loss', str(flag), (past < 0) == flag) for flag in [False, True]]
        years = pd.DatetimeIndex(a['dates']).year
        masks += [('year', str(year), years == year) for year in sorted(set(years))]
        for label, value, mask in masks:
            n = int(mask.sum())
            if not n:
                conditions.append(dict(**meta, condition=label, value=value, days=0)); continue
            for block in settings['training']['bootstrap_blocks']:
                conditions.append(dict(**meta, condition=label, value=value, days=n,
                    distinct_episodes=len(np.unique(original['dataset'].starts[a['indices'][mask]])),
                    mean_daily_difference=float(np.mean(b['returns'][mask]-a['returns'][mask])),
                    baseline_daily_std=float(a['returns'][mask].std()), method_daily_std=float(b['returns'][mask].std()),
                    **conditional_interval(a['returns'], b['returns'], mask, settings, block)))
    # No assumed sign for return or drawdown; log actual non-flat sensitivities.
    grid_frame = usable[usable.family == 'grid']
    for (model, seed, period, q), group in grid_frame.groupby(['model', 'seed', 'period', 'goal_fraction']):
        g = group.sort_values('lambda_value')
        for metric in ['annualized_return', 'annualized_volatility', 'max_drawdown']:
            values = g[metric].to_numpy()
            curves.append(dict(model=model, seed=seed, period=period, goal_fraction=q, metric=metric,
                span=float(np.ptp(values)), endpoint_change=float(values[-1]-values[0]),
                decreasing_fraction=float(np.mean(np.diff(values) < -1e-5)),
                increasing_fraction=float(np.mean(np.diff(values) > 1e-5)), flat=bool(np.ptp(values) < 1e-5)))
    base.csv(root/'summary/intervention_intervals.csv', pd.DataFrame(pairs))
    base.csv(root/'summary/regime_attribution.csv', pd.DataFrame(conditions))
    base.csv(root/'summary/lambda_effects.csv', pd.DataFrame(curves))
    factorial_comparisons(root, usable, settings)
    select_rules(root, usable, settings)
    data.write_json(root/'summary/interpretation.json', dict(
        development='2022-2024 previously inspected; not an untouched final test.',
        regimes='Defined by trailing observed returns. Conditional statistics are descriptive.',
        intervals='Paired circular date-block intervals conditional on fitted models; not multiple-testing adjusted.',
        feedback='Benchmark and clock changes are interventions, not equivalent canonical RTG accounting.',
        teachers='Future training labels are used only after maturity; improved forecasts need not improve portfolios.',
        validation='Losses for different teacher banks have different targets; judge portfolio utility separately.',
        claims='No guaranteed risk budget, efficient frontier, target achievement, benchmark superiority or novelty.'))
    data.write_json(marker, dict(signature=signature))
    return frame


def factorial_comparisons(root, usable, settings):
    comparisons = []; contrasts = []
    grid_frame = usable[usable.family == 'grid']
    refs = dict(T_old_weighted='C_joint', T_new_uniform='C_joint',
                T_new_weighted='T_new_uniform', T_new_lambda_only='T_new_weighted', C_joint='B_lambda_only')
    for method, reference in refs.items():
        for _, row in grid_frame[grid_frame.model == method].iterrows():
            match = grid_frame[(grid_frame.model == reference) & (grid_frame.seed == row.seed) &
                (grid_frame.period == row.period) & np.isclose(grid_frame.lambda_value, row.lambda_value) &
                np.isclose(grid_frame.goal_fraction, row.goal_fraction)]
            if not len(match):
                continue
            other = match.iloc[0]
            record = dict(method=method, reference=reference, seed=row.seed, period=row.period,
                          lambda_value=row.lambda_value, goal_fraction=row.goal_fraction)
            for metric in ['annualized_return', 'annualized_volatility', 'max_drawdown', 'goal_rmse']:
                record[metric+'_difference'] = row[metric]-other[metric]
            comparisons.append(record)
            if (row.lambda_value in settings['diagnostic_lambdas'] and np.isclose(row.goal_fraction, .5)) or (row.lambda_value == 1 and row.goal_fraction in [.1, .9]):
                a, b = path_series(root, other), path_series(root, row)
                for block in settings['training']['bootstrap_blocks']:
                    contrasts.append(dict(**record, **old.paired_bootstrap(a['returns'], b['returns'], settings['training'], block)))
    base.csv(Path(root)/'summary/paired_model_points.csv', pd.DataFrame(comparisons))
    base.csv(Path(root)/'summary/paired_model_intervals.csv', pd.DataFrame(contrasts))
    rows = []
    for keys, group in grid_frame.groupby(['seed', 'period', 'lambda_value', 'goal_fraction']):
        index = group.set_index('model')
        names = ['C_joint', 'T_old_weighted', 'T_new_uniform', 'T_new_weighted']
        if not all(n in index.index for n in names):
            continue
        for metric in ['annualized_return', 'annualized_volatility', 'max_drawdown']:
            r = index[metric]
            rows.append(dict(zip(['seed', 'period', 'lambda_value', 'goal_fraction'], keys), metric=metric,
                teacher_effect_uniform=r.T_new_uniform-r.C_joint,
                weighting_effect_original=r.T_old_weighted-r.C_joint,
                weighting_effect_upgraded=r.T_new_weighted-r.T_new_uniform,
                interaction=r.T_new_weighted-r.T_new_uniform-r.T_old_weighted+r.C_joint))
    base.csv(Path(root)/'summary/teacher_loss_factorial.csv', pd.DataFrame(rows))


def select_rules(root, usable, settings):
    """Choose rules on seed-mean validation only; carry IDs unchanged to development."""
    eligible = usable[usable.family.isin(['grid', 'adaptive', 'conditional', 'lambda_adaptive'])]
    choices, details = [], []
    for model, group in eligible.groupby('model'):
        # Separate global from conditional candidates; do not reward expanding the
        # search set by reporting only its best result.
        menus = dict(fixed=group[group.family == 'grid'])
        if model in ['C_joint', 'F_joint_mlp'] and (group.family == 'adaptive').any():
            menus['adaptive'] = group[group.family.isin(['grid', 'adaptive'])]
        if model in ['C_joint', 'F_joint_mlp'] and (group.family == 'conditional').any():
            menus['conditional'] = group[group.family == 'conditional']
        if model == 'B_lambda_only' and (group.family == 'lambda_adaptive').any():
            menus['adaptive'] = group[group.family.isin(['grid', 'lambda_adaptive'])]
        for menu, candidates in menus.items():
            val = candidates[candidates.period == 'validation']
            agg = val.groupby('scenario').agg(ret=('annualized_return', 'mean'),
                vol=('annualized_volatility', 'mean'), seeds=('seed', 'nunique'))
            agg = agg[agg.seeds == len(settings['training']['seeds'])]
            for budget in settings['risk_budgets']:
                feasible = agg[agg.vol <= budget].sort_values(['ret', 'vol'], ascending=[False, True])
                record = dict(model=model, menu=menu, risk_budget=budget, feasible_validation=len(feasible) > 0)
                if feasible.empty:
                    choices.append(record); continue
                scenario = int(feasible.index[0]); selected = candidates[candidates.scenario == scenario]
                record.update(scenario=scenario, validation_return=float(feasible.iloc[0].ret),
                    validation_volatility=float(feasible.iloc[0].vol))
                dev = selected[selected.period == 'development']
                if len(dev):
                    record.update(development_return=float(dev.annualized_return.mean()),
                        development_volatility=float(dev.annualized_volatility.mean()),
                        development_drawdown=float(dev.max_drawdown.mean()),
                        development_exceeded_fraction=float((dev.annualized_volatility > budget).mean()))
                choices.append(record)
                for _, r in selected.iterrows():
                    details.append(dict(**record, seed=r.seed, period=r.period,
                        actual_return=r.annualized_return, actual_volatility=r.annualized_volatility,
                        risk_exceeded=bool(r.annualized_volatility > budget)))
    choice_frame = pd.DataFrame(choices, columns=['model', 'menu', 'risk_budget', 'feasible_validation',
        'scenario', 'validation_return', 'validation_volatility', 'development_return',
        'development_volatility', 'development_drawdown', 'development_exceeded_fraction'])
    base.csv(Path(root)/'summary/validation_rule_choices.csv', choice_frame)
    base.csv(Path(root)/'summary/selected_rule_per_seed.csv', pd.DataFrame(details))
    paired = []
    comparisons = [
        ('C_joint', 'adaptive', 'C_joint', 'fixed'),
        ('C_joint', 'conditional', 'C_joint', 'adaptive'),
        ('C_joint', 'adaptive', 'B_lambda_only', 'adaptive'),
        ('C_joint', 'adaptive', 'F_joint_mlp', 'adaptive'),
        ('T_new_weighted', 'fixed', 'T_new_lambda_only', 'fixed'),
        ('T_new_weighted', 'fixed', 'C_joint', 'fixed')]
    for model, menu, control, control_menu in comparisons:
        for budget in settings['risk_budgets']:
            picked = []
            for name, kind in [(control, control_menu), (model, menu)]:
                row = choice_frame[(choice_frame.model == name) & (choice_frame.menu == kind) &
                    (choice_frame.risk_budget == budget) & choice_frame.feasible_validation]
                if row.empty:
                    break
                picked.append(int(row.iloc[0].scenario))
            if len(picked) != 2:
                continue
            for seed in settings['training']['seeds']:
                rows = []
                for name, scenario in zip([control, model], picked):
                    match = usable[(usable.model == name) & (usable.seed == seed) &
                        (usable.period == 'development') & (usable.scenario == scenario)]
                    if match.empty:
                        break
                    rows.append(match.iloc[0])
                if len(rows) != 2:
                    continue
                a, b = [path_series(root, r) for r in rows]
                for block in settings['training']['bootstrap_blocks']:
                    paired.append(dict(model=model, menu=menu, control=control, control_menu=control_menu,
                        risk_budget=budget, seed=seed, period='development',
                        **old.paired_bootstrap(a['returns'], b['returns'], settings['training'], block)))
    base.csv(Path(root)/'summary/selected_rule_intervals.csv', pd.DataFrame(paired))


@torch.no_grad()
def fixed_state_probes(policy, prepared, original, regimes, settings, root, seed):
    directory = Path(root)/'probes'/policy.spec['id']/f'seed_{seed}'
    signature = data.digest([base.legacy.state_hash(policy.state_dict()), prepared['signature'], settings])
    marker = directory/'complete.json'
    if marker.exists():
        if data.read_json(marker)['signature'] != signature:
            raise ValueError('Stale fixed-state probes.')
        return pd.read_csv(directory/'responses.csv')
    steps = old.period_steps(prepared, settings['training'], 'validation'); selected = []
    for regime in [0, 1, 2, 3]:
        ix = steps[regimes.regime.to_numpy()[steps] == regime]
        if len(ix):
            selected.extend(ix[np.linspace(0, len(ix)-1, min(3, len(ix)), dtype=int)])
    rows, weights = [], []; d = prepared['dataset']
    for step in selected:
        begin = max(int(d.starts[step]), step-d.context_length+1); ix = np.arange(begin, step+1)
        past = regimes.benchmark_forward_return.to_numpy()[begin:step]
        offset = np.r_[np.cumsum(past[::-1])[::-1], 0.]
        for lam in settings['diagnostic_lambdas']:
            for q in settings['diagnostic_goals']:
                goal = old.target(original, dict(request_type='common', lambda_value=lam, goal_fraction=q),
                                  d.codec.horizons[step], settings['training'])
                if not np.isfinite(goal):
                    continue
                batch = old.old.model_batch(prepared, ix, (goal+offset)[None], [lam])
                w = policy(batch)[0, -1].numpy(); b = prepared['bundle']
                variance = np.sum(w*w*b['ex_ante_idiosyncratic_variance'][step])+float(
                    np.asarray(b['ex_ante_factor_variance'][step]).reshape(-1)[0])*(w@b['ex_ante_factor_beta'][step])**2
                rows.append(dict(step=int(step), date=str(d.dates[step].date()), regime=int(regimes.iloc[step].regime),
                    lambda_value=lam, goal_fraction=q, goal=goal, row=len(weights),
                    forecast_return=float(w@b['ex_ante_expected_returns'][step]), forecast_volatility=float(np.sqrt(max(variance, 0)))))
                weights.append(w)
    frame = pd.DataFrame(rows); response = []
    if len(frame):
        for (step, lam), group in frame.groupby(['step', 'lambda_value']):
            g = group.sort_values('goal_fraction'); a, b = g.iloc[0], g.iloc[-1]
            response.append(dict(step=step, regime=int(a.regime), lambda_value=lam,
                action_l1=float(np.abs(weights[int(b.row)]-weights[int(a.row)]).sum()),
                forecast_return_change=b.forecast_return-a.forecast_return,
                forecast_volatility_change=b.forecast_volatility-a.forecast_volatility))
    base.csv(directory/'points.csv', frame)
    result = pd.DataFrame(response, columns=['step', 'regime', 'lambda_value', 'action_l1', 'forecast_return_change', 'forecast_volatility_change'])
    base.csv(directory/'responses.csv', result)
    old.save_arrays(directory/'weights.npz', weights=np.asarray(weights))
    data.write_json(marker, dict(signature=signature))
    return result


def run_probes(original, regimes, settings, root, parent):
    result = []
    for name in study.PARENT_MODELS:
        for seed in settings['training']['seeds']:
            policy = study.parent_policy(name, seed, original, settings, parent)
            frame = fixed_state_probes(policy, original, original, regimes, settings, root, seed)
            frame['model'] = name; frame['seed'] = seed; result.append(frame)
            if name == 'B_lambda_only' and len(frame) and frame.action_l1.max() > 2e-6:
                raise AssertionError('A disabled RTG route changed the portfolio.')
            del policy
    frame = pd.concat(result, ignore_index=True)
    base.csv(Path(root)/'summary/fixed_state_responses.csv', frame)
    return frame


def teacher_comparison(banks, settings, root):
    records = []
    for bank, p in banks.items():
        frame = old.evaluate_teachers(p, settings['training'], Path(root)/'teacher_reports'/bank)
        frame['bank'] = bank
        frame.loc[frame.model.str.startswith('teacher_'), 'interpretation'] = 'Individual teacher; not selected on development performance'
        records.append(frame)
    frame = pd.concat(records, ignore_index=True)
    base.csv(Path(root)/'summary/teacher_benchmarks.csv', frame)
    coverage = []
    for bank, p in banks.items():
        f = data.support_audit(p); f['bank'] = bank; coverage.append(f)
    base.csv(Path(root)/'summary/teacher_diversity.csv', pd.concat(coverage, ignore_index=True))
    choices = []
    for bank, group in frame[frame.model.str.startswith('teacher_')].groupby('bank'):
        validation = group[group.period == 'validation']
        for budget in settings['risk_budgets']:
            feasible = validation[validation.annualized_volatility <= budget].sort_values(
                ['annualized_return', 'model'], ascending=[False, True])
            row = dict(bank=bank, risk_budget=budget, feasible_validation=not feasible.empty)
            if len(feasible):
                selected = feasible.iloc[0]
                row.update(teacher=selected.model, lambda_value=selected.lambda_value,
                    validation_return=selected.annualized_return, validation_volatility=selected.annualized_volatility)
                dev = group[(group.period == 'development') & (group.model == selected.model)]
                if len(dev):
                    row.update(development_return=dev.iloc[0].annualized_return,
                        development_volatility=dev.iloc[0].annualized_volatility,
                        development_exceeded=bool(dev.iloc[0].annualized_volatility > budget))
            choices.append(row)
    base.csv(Path(root)/'summary/teacher_risk_choices.csv', pd.DataFrame(choices))
    return frame


def plot_results(root, period='development'):
    root = Path(root); out = root/'plots'; out.mkdir(parents=True, exist_ok=True)
    all_results = pd.read_csv(root/'summary/metrics.csv')
    f = all_results[(all_results.period == period) & (all_results.available == True)]
    figures = []
    if f.empty:
        print('No available requests; inspect support audits.'); return figures
    metrics = ['annualized_return', 'annualized_volatility', 'max_drawdown', 'avg_effective_assets']
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for model, group in f[(f.family == 'grid') & np.isclose(f.goal_fraction, .5)].groupby('model'):
        for ax, metric in zip(axes, metrics):
            if metric not in group:
                continue
            a = group.groupby('lambda_value')[metric].agg(['mean', 'std']); factor = 1 if metric == metrics[-1] else 100
            ax.plot(a.index, factor*a['mean'], '.-', label=model)
            ax.fill_between(a.index, factor*(a['mean']-a['std'].fillna(0)), factor*(a['mean']+a['std'].fillna(0)), alpha=.1)
            ax.set(xscale='log', xlabel='Lambda', title=metric); ax.grid(alpha=.2)
    axes[0].legend(fontsize=7); fig.suptitle(f'{period}: same numeric middle request; bands are seed SD')
    fig.tight_layout(); fig.savefig(out/f'{period}_lambda_curves.png', dpi=150); figures.append(fig)
    models = list(f.model.unique())
    fig, axes = plt.subplots(len(models), 3, figsize=(14, 2.8*len(models)), squeeze=False)
    for row, model in enumerate(models):
        group = f[(f.model == model) & (f.family == 'grid')]
        for col, metric in enumerate(metrics[:3]):
            ax = axes[row, col]; matrix = group.pivot_table(index='lambda_value', columns='goal_fraction', values=metric)
            if matrix.empty:
                ax.axis('off'); continue
            im = ax.imshow(100*matrix.to_numpy(), origin='lower', aspect='auto', cmap='viridis',
                           vmin=100*f[metric].min(), vmax=100*f[metric].max())
            ax.set_xticks(range(len(matrix.columns)), [f'{x:g}' for x in matrix.columns])
            ax.set_yticks(range(len(matrix.index)), [f'{x:g}' for x in matrix.index])
            ax.set(title=f'{model}: {metric}', xlabel='Fraction of original common request range', ylabel='Lambda')
            fig.colorbar(im, ax=ax, label='%')
    fig.tight_layout(); fig.savefig(out/f'{period}_joint_grids.png', dpi=130); figures.append(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for model, group in f[f.family == 'grid'].groupby('model'):
        points = group.groupby(['lambda_value', 'goal_fraction'])[['annualized_return', 'annualized_volatility']].mean()
        axes[0].scatter(100*points.annualized_volatility, 100*points.annualized_return, s=18, label=model)
        one = group[np.isclose(group.lambda_value, 1)].groupby('goal_fraction')[['mean_requested', 'mean_achieved']].mean()
        axes[1].plot(100*one.mean_requested, 100*one.mean_achieved, '.-', label=model)
    benchmark_path = root/'summary/teacher_benchmarks.csv'
    if benchmark_path.exists():
        bench = pd.read_csv(benchmark_path); bench = bench[bench.period == period]
        for (bank, name), part in bench.groupby(['bank', bench.model.str.startswith('teacher_')]):
            if name:
                axes[0].scatter(100*part.annualized_volatility, 100*part.annualized_return, s=10, alpha=.2, label=bank+' teachers')
        for name, part in bench[(bench.bank == 'original') & ~bench.model.str.startswith('teacher_')].groupby('model'):
            axes[0].scatter(100*part.annualized_volatility, 100*part.annualized_return, marker='*', s=100, label=name)
    axes[0].set(xlabel='Annual volatility (%)', ylabel='Annual return (%)', title='Achievable portfolios, not guaranteed efficient')
    limits = axes[1].get_xlim(); axes[1].plot(limits, limits, 'k:', label='Exact mean tracking')
    axes[1].set(xlabel='Requested episode return (%)', ylabel='Achieved episode return (%)', title='Lambda 1, complete nominal-horizon episodes')
    for ax in axes:
        ax.grid(alpha=.2); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out/f'{period}_frontier_calibration.png', dpi=150); figures.append(fig)
    # Full chronological paths are preserved; never compute a stitched regime drawdown.
    joint = f[(f.model == 'C_joint') & np.isclose(f.lambda_value, 1) &
              (np.isclose(f.goal_fraction, .5)) & f.family.isin(['grid', 'feedback', 'adaptive'])]
    if len(joint):
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        for key, group in joint.groupby(['family', 'feedback', 'rule']):
            wealth, drawdown = [], []
            for _, row in group.iterrows():
                path = path_series(root, row); w = np.r_[1., np.cumprod(1+path['returns'])]
                wealth.append(w[1:]); drawdown.append((w/np.maximum.accumulate(w)-1)[1:])
            dates = pd.to_datetime(path['dates']); label = '/'.join(key)
            axes[0].plot(dates, np.mean(wealth, axis=0), label=label)
            axes[1].plot(dates, 100*np.mean(drawdown, axis=0), label=label)
        axes[0].set(title='Joint model: chronological mean wealth', ylabel='Wealth from $1')
        axes[1].set(title='Mean per-seed drawdown', ylabel='%')
        for ax in axes:
            ax.legend(fontsize=7); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(out/f'{period}_feedback_paths.png', dpi=150); figures.append(fig)
    path = root/'summary/regime_attribution.csv'
    if path.exists() and path.stat().st_size > 2:
        reg = pd.read_csv(path)
        reg = reg[(reg.period == period) & (reg.model == 'C_joint') & (reg.condition == 'regime') &
                  (reg.family == 'grid') & np.isclose(reg.lambda_value, 1)]
        if len(reg):
            # Repeated block sizes contain the same point estimate; count each seed once.
            reg = reg.drop_duplicates(['seed', 'scenario', 'condition', 'value'])
            agg = reg.groupby('value').mean_daily_difference.agg(['mean', 'std'])
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(agg.index.astype(str), 10000*agg['mean'], yerr=10000*agg['std'].fillna(0), capsize=4)
            ax.set(xlabel='Regime code (see audits/regimes.csv)', ylabel='High minus low RTG, basis points/day',
                   title=f'{period}: conditional RTG response; error bars = seed SD')
            ax.axhline(0, color='black', linewidth=.7); fig.tight_layout()
            fig.savefig(out/f'{period}_regime_response.png', dpi=150); figures.append(fig)
    return figures


def plot_training(root):
    root = Path(root); paths = sorted((root/'runs').glob('*/seed_*/history.csv'))
    models = sorted({p.parent.parent.name for p in paths})
    if not models:
        return None
    fig, axes = plt.subplots(len(models), 2, figsize=(13, 3*len(models)), squeeze=False)
    for row, model in enumerate(models):
        for path in paths:
            if path.parent.parent.name != model:
                continue
            h = pd.read_csv(path); line, = axes[row, 0].plot(h.epoch, h.train_unweighted, label=path.parent.name+' train')
            axes[row, 0].plot(h.epoch, h.val_unweighted, '--', color=line.get_color(), label=path.parent.name+' val')
            axes[row, 1].plot(h.epoch, h.train_objective, label=path.parent.name)
        axes[row, 0].set(title=model+': fixed unweighted MSE', xlabel='Epoch', ylabel='Scaled loss')
        axes[row, 1].set(title=model+': actual training objective', xlabel='Epoch', ylabel='Scaled loss')
        for ax in axes[row]:
            ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.suptitle('Different teacher banks have different targets; compare economic outcomes separately.')
    fig.tight_layout(); (root/'plots').mkdir(exist_ok=True)
    fig.savefig(root/'plots/convergence.png', dpi=150)
    return fig


def export_weights(root, model='C_joint', seed=42, period='development', lam=1., goal=.5):
    f = all_metrics(root)
    row = f[(f.model == model) & (f.seed == seed) & (f.period == period) & (f.family == 'grid') &
            np.isclose(f.lambda_value, lam) & np.isclose(f.goal_fraction, goal) & (f.available == True)]
    if row.empty:
        raise ValueError('Requested portfolio is unavailable. Inspect support tables.')
    entry = path_entry(root, row.iloc[0])
    with np.load(entry.path, allow_pickle=False) as archive:
        frame = pd.DataFrame(archive['weights'][int(entry.row)], index=pd.to_datetime(archive['dates']), columns=archive['assets'])
    path = Path(root)/'summary'/f'weights_{model}_{seed}_{period}_lambda{lam:g}_goal{goal:g}.csv'
    base.csv(path, frame.rename_axis('date').reset_index())
    return frame, path


def selected_loss_audit(banks, weights, settings, root, parent):
    """Post-selection losses: common original targets as well as each own bank.

    Development loss is an offline diagnostic, never a checkpoint criterion.
    It is not supplied as a future RTG to a deployment rollout.
    """
    records = []
    definitions = [(name, None) for name in study.PARENT_MODELS]
    definitions += [(spec['id'], spec) for spec in study.experiment_plan()]
    for name, spec in definitions:
        for seed in settings['training']['seeds']:
            own = banks['original' if spec is None else spec['bank']]
            if spec is None:
                policy = study.parent_policy(name, seed, own, settings, parent)
            else:
                policy = study.load_new_policy(spec, seed, own, settings,
                    weights[spec['bank']] if spec['weighted'] else None, root)
            signature = data.digest([base.legacy.state_hash(policy.state_dict()), own['signature'],
                banks['original']['signature'], settings, data.read_json(Path(root)/'protocol.json')['signature']])
            cache = Path(root)/'loss_audits'/name/f'seed_{seed}.json'
            if cache.exists():
                saved = data.read_json(cache)
                if saved['signature'] != signature:
                    raise ValueError('Stale selected-checkpoint loss audit.')
                records.extend(saved['records']); del policy; gc.collect(); continue
            start_record = len(records)
            for label, prepared in [('own_teacher_bank', own), ('common_original_targets', banks['original'])]:
                for period in ['training', 'validation', 'development']:
                    if period != 'development':
                        terms = study.evaluate_loss(policy, prepared, settings['training'], None, period == 'validation')
                        value = terms['unweighted']
                    else:
                        d = prepared['dataset']; ix = old.period_steps(prepared, settings['training'], period)[::2]
                        count = max(2, int(np.ceil(settings['training']['validation_samples']/len(prepared['teachers']))))
                        ends = ix[np.minimum(len(ix)-1, ((np.arange(count)+.5)/count*len(ix)).astype(int))]
                        pairs = [(i, int(t)) for i in range(len(prepared['teachers'])) for t in ends]
                        total = tokens = 0
                        with torch.no_grad():
                            for start in range(0, len(pairs), settings['training']['batch_size']):
                                batch = d.batch(pairs[start:start+settings['training']['batch_size']], factual=True)
                                n = int(batch['attention_mask'].sum()); tokens += n
                                total += n*float(study.weighted_loss(policy, batch, prepared)['unweighted'])
                        value = total/tokens
                    records.append(dict(model=name, seed=seed, targets=label, period=period, fixed_mse=value))
            data.write_json(cache, dict(signature=signature, records=records[start_record:]))
            del policy; gc.collect()
    result = pd.DataFrame(records)
    base.csv(Path(root)/'summary/selected_checkpoint_losses.csv', result)
    return result


def evidence_table(root):
    root = Path(root); rows = []
    questions = [
        ('A1', 'When does RTG help?', 'summary/regime_attribution.csv',
         'Look for repeatable paired benefits, not one favorable year or independent-market claims.'),
        ('A2', 'Does own-return feedback matter?', 'summary/intervention_intervals.csv',
         'Compare portfolio, benchmark and clock arms, including out-of-support inputs.'),
        ('A3', 'Can requests be chosen usefully?', 'summary/selected_rule_intervals.csv',
         'Use validation-chosen rules versus equally informed lambda-only and MLP controls.'),
        ('B1', 'Do forecasts improve teachers?', 'summary/teacher_benchmarks.csv',
         'Compare matched risk, forecast skill and diversity; more teachers are not independent markets.'),
        ('B2', 'Do teachers or loss weighting improve the student?', 'summary/teacher_loss_factorial.csv',
         'Inspect all four cells and the new lambda-only control, including negative effects.')]
    for experiment, question, path, interpretation in questions:
        exists = (root/path).exists() and (root/path).stat().st_size > 2
        records = len(pd.read_csv(root/path)) if exists else 0
        rows.append(dict(experiment=experiment, question=question, evidence_file=path,
                         records=records, status='Available; inspect effect and uncertainty' if records else 'Not yet available / no eligible contrast',
                         interpretation=interpretation))
    metrics = all_metrics(root)
    if len(metrics):
        conditional = metrics[(metrics.family == 'conditional') & (metrics.available == True)]
        if len(conditional):
            all_fallback = bool(np.allclose(conditional.fallback_fraction, 1.))
            rows.append(dict(experiment='A3 support', question='Was conditional training support sufficient?',
                evidence_file='summary/metrics.csv', records=len(conditional),
                status='Inconclusive: every conditional episode used the global fallback' if all_fallback else
                       'Some conditional requests used; inspect fallback_fraction and episode counts',
                interpretation='Teacher variants on the same dates do not increase the number of independent market episodes.'))
    frame = pd.DataFrame(rows); base.csv(root/'summary/questions.csv', frame)
    return frame
