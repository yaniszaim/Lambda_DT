"""V27 deployment grids, paired comparisons and figures (no training on import)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import rtg_data_v26 as data
import rtg_evaluation_v26 as old
import lambda_mechanism_v26 as legacy
from metrics import compute_policy_diagnostics


def csv(path, frame):
    legacy.save_csv(Path(path), frame)


def save_arrays(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def scenarios(settings, screen=False):
    lams = [settings['lambda_grid'][0], 1., settings['lambda_grid'][-1]] if screen else settings['lambda_grid']
    goals = [.1, .5, .9] if screen else settings['goal_grid']
    rows = [dict(lambda_value=lam, goal_fraction=q, request_type='common') for q in goals for lam in lams]
    if not screen:
        rows += [dict(lambda_value=lam, goal_fraction=q, request_type='within_lambda')
                 for lam in [lams[0], 1., lams[-1]] for q in [.1, .5, .9]]
    return [dict(scenario=i, **row) for i, row in enumerate(rows)]


def pool(prepared, lam, horizon):
    """Exact remaining-horizon training labels, never evaluation outcomes."""
    codec = prepared['codec']; label = codec.nearest(lam)
    cache = prepared.setdefault('_v27_pool_cache', {})
    key = (label, int(horizon))
    if key in cache: return cache[key]
    table = codec.tables[label]
    values = table[table[:, 0] == horizon, 1]
    values = np.sort(values)
    values.setflags(write=False)
    cache[key] = values
    return values


def bounds(prepared, horizon, settings):
    cache = prepared.setdefault('_v27_bounds_cache', {})
    key = (int(horizon), tuple(settings['support_quantiles']))
    if key in cache: return cache[key]
    values = [pool(prepared, lam, horizon) for lam in prepared['codec'].tables]
    if any(not len(v) for v in values): return np.nan, np.nan
    q0, q1 = settings['support_quantiles']
    result = max(float(np.quantile(v, q0)) for v in values), min(float(np.quantile(v, q1)) for v in values)
    cache[key] = result
    return result


def target(prepared, scenario, horizon, settings):
    if scenario['request_type'] == 'common':
        low, high = bounds(prepared, horizon, settings)
        return low+scenario['goal_fraction']*(high-low) if np.isfinite(low+high) and high > low else np.nan
    values = pool(prepared, scenario['lambda_value'], horizon)
    return float(np.quantile(values, scenario['goal_fraction'])) if len(values) else np.nan


def supported(prepared, lam, horizon, goal):
    # For interpolation, require support from both neighboring training lambdas.
    labels = sorted(prepared['codec'].tables)
    left = max([v for v in labels if v <= lam], default=labels[0])
    right = min([v for v in labels if v >= lam], default=labels[-1])
    for value in {left, right}:
        values = pool(prepared, value, horizon)
        if not len(values) or not values[0] <= goal <= values[-1]: return False
    return True


def support_table(prepared, settings):
    rows = []
    for horizon in sorted(set(prepared['codec'].horizons)):
        lo, hi = bounds(prepared, horizon, settings)
        for lam in sorted(prepared['codec'].tables):
            values = pool(prepared, lam, horizon)
            rows.append(dict(horizon=int(horizon), lambda_value=lam, labels=len(values),
                minimum=float(values.min()) if len(values) else np.nan,
                maximum=float(values.max()) if len(values) else np.nan,
                common_low=lo, common_high=hi, common_available=bool(np.isfinite(lo+hi) and hi > lo)))
    return pd.DataFrame(rows)


def period_steps(prepared, settings, period):
    if period not in ['validation', 'development']: raise ValueError(period)
    return old.period_indices(prepared, settings, period == 'validation')


def requests_available(prepared, settings, scenario, indices):
    d = prepared['dataset']
    starts = [indices[0]]+[b for a, b in zip(indices[:-1], indices[1:]) if d.starts[b] != d.starts[a]]
    return all(np.isfinite(target(prepared, scenario, d.codec.horizons[t], settings)) for t in starts)


@torch.no_grad()
def rollout(policy, prepared, settings, sweep, period):
    d = prepared['dataset']; b = prepared['bundle']; steps = period_steps(prepared, settings, period)
    n, k, assets = len(steps), len(sweep), d.action_dim
    weights = np.empty((k, n, assets), np.float32)
    returns = np.empty((k, n), np.float64); goals = returns.copy()
    support = np.zeros((k, n), bool); remaining = np.zeros(k); requested = np.zeros(k)
    episodes = []; lambdas = np.array([s['lambda_value'] for s in sweep])
    policy.eval(); episode_start = 0
    for t, step in enumerate(steps):
        if t == 0 or d.starts[step] != d.starts[steps[t-1]]:
            episode_start = t
            requested = np.array([target(prepared, s, d.codec.horizons[step], settings) for s in sweep])
            if not np.isfinite(requested).all(): raise ValueError('Unsupported request reached rollout.')
            remaining = requested.copy()
        goals[:, t] = remaining
        for j, lam in enumerate(lambdas): support[j, t] = supported(prepared, lam, d.codec.horizons[step], remaining[j])
        begin = max(episode_start, t-d.context_length+1)
        # Identical effective inputs are evaluated once within a chunk. Disabled
        # axes remain visible in exported grids, with exactly identical actions.
        keys = {}; unique = []; inverse = []
        for j, lam in enumerate(lambdas):
            key = (lam if policy.spec['use_lambda'] else 0.,
                   goals[j, begin:t+1].tobytes() if policy.spec['use_rtg'] else b'')
            if key not in keys: keys[key] = len(unique); unique.append(j)
            inverse.append(keys[key])
        batch = old.model_batch(prepared, steps[begin:t+1], goals[unique, begin:t+1], lambdas[unique])
        w = policy(batch)[:, -1].numpy()[inverse]
        if not np.isfinite(w).all() or np.max(np.abs(w.sum(-1)-1)) > 1e-5 or np.min(w) < -1e-7:
            raise FloatingPointError('Invalid portfolio in rollout.')
        if np.max(np.abs(w*(1-b['tradable_mask'][step]))) > 1e-7:
            raise FloatingPointError('Nontradable allocation in rollout.')
        weights[:, t] = w
        returns[:, t] = np.sum(w*b['forward_returns'][step], axis=-1)
        remaining -= returns[:, t]
        if t == n-1 or d.starts[steps[t+1]] != d.starts[step]:
            for j, s in enumerate(sweep):
                achieved = float(returns[j, episode_start:t+1].sum())
                horizon = int(d.codec.horizons[steps[episode_start]])
                episodes.append(dict(**s, episode_start=str(d.dates[steps[episode_start]].date()),
                    episode_end=str(d.dates[step].date()), horizon=horizon, sessions=t-episode_start+1,
                    complete=bool(t-episode_start+1 == horizon), nominal_horizon=horizon == settings['horizon'],
                    requested=float(requested[j]), achieved=achieved, error=achieved-requested[j],
                    support_fraction=float(support[j, episode_start:t+1].mean())))
    return dict(weights=weights, returns=returns, goals=goals, support=support, indices=steps,
                episodes=pd.DataFrame(episodes))


def metrics_for(result, sweep, prepared, settings):
    d = prepared['dataset']; dates = d.dates[result['indices']]; rows = []; years = []
    for j, s in enumerate(sweep):
        ep = result['episodes'][result['episodes'].scenario == s['scenario']]
        usable = ep[ep.complete & ep.nominal_horizon]
        w = result['weights'][j]; r = result['returns'][j]
        rows.append(dict(**s, available=True, **old.performance(r),
            **compute_policy_diagnostics(pd.DataFrame(w, index=dates, columns=prepared['bundle']['permnos'])),
            mean_requested=float(usable.requested.mean()) if len(usable) else np.nan,
            mean_achieved=float(usable.achieved.mean()) if len(usable) else np.nan,
            goal_rmse=float(np.sqrt(np.mean(usable.error**2))) if len(usable) else np.nan,
            goal_bias=float(usable.error.mean()) if len(usable) else np.nan,
            complete_episodes=len(usable), support_fraction=float(result['support'][j].mean()),
            request_at_nominal_horizon=target(prepared, s, settings['horizon'], settings),
            turnover_definition='One-half target-weight L1 change; no drift/cost adjustment',
            support_definition='Marginal TRAIN lambda/horizon range, not full joint-state support'))
        for year in sorted(set(dates.year)):
            years.append(dict(**s, year=int(year), **old.performance(r[dates.year == year])))
    return pd.DataFrame(rows), pd.DataFrame(years)


def evaluation_directory(root, spec, seed, period, tag):
    return Path(root)/'runs'/spec['id']/f'seed_{seed}'/f'{period}_{tag}'


@torch.no_grad()
def fixed_state_probes(policy, prepared, settings, period):
    d = prepared['dataset']; b = prepared['bundle']; steps = period_steps(prepared, settings, period)
    rows = []; weight_rows = []
    selected = steps[np.linspace(0, len(steps)-1, min(12, len(steps)), dtype=int)]
    sweep = scenarios(settings, screen=True)
    for step in selected:
        begin = max(int(d.starts[step]), step-d.context_length+1); ix = np.arange(begin, step+1)
        # History is built ONLY from already observed rewards, not factual future RTG.
        observed = prepared['teachers'][0]['rewards'][begin:step]
        past_to_current = np.r_[np.cumsum(observed[::-1])[::-1], 0.]
        for s in sweep:
            g = target(prepared, s, d.codec.horizons[step], settings)
            if not np.isfinite(g): continue
            batch = old.model_batch(prepared, ix, (g+past_to_current)[None], [s['lambda_value']])
            w = policy(batch)[0, -1].numpy()
            variance = float(np.sum(w*w*b['ex_ante_idiosyncratic_variance'][step]) +
                float(np.asarray(b['ex_ante_factor_variance'][step]).reshape(-1)[0])*
                np.sum(w*b['ex_ante_factor_beta'][step])**2)
            rows.append(dict(**s, date=str(d.dates[step].date()), requested=g,
                forecast_return=float(w@b['ex_ante_expected_returns'][step]),
                forecast_volatility=float(np.sqrt(max(0, variance))), weight_row=len(weight_rows)))
            weight_rows.append(w)
    frame = pd.DataFrame(rows); geometry = []
    if len(frame):
        for date, part in frame.groupby('date'):
            middle = sorted(part.goal_fraction.unique())[len(part.goal_fraction.unique())//2]
            lam_pair = part[np.isclose(part.goal_fraction, middle)].sort_values('lambda_value')
            rtg_pair = part[np.isclose(part.lambda_value, 1.)].sort_values('goal_fraction')
            vectors = {}
            for axis, pair in [('lambda', lam_pair), ('rtg', rtg_pair)]:
                if len(pair) < 2: continue
                a, z = pair.iloc[0], pair.iloc[-1]
                vectors[axis] = weight_rows[int(z.weight_row)]-weight_rows[int(a.weight_row)]
                geometry.append(dict(date=date, axis=axis, action_l1=float(np.abs(vectors[axis]).sum()),
                    forecast_return_change=z.forecast_return-a.forecast_return,
                    forecast_volatility_change=z.forecast_volatility-a.forecast_volatility))
            if len(vectors) == 2:
                a, z = vectors['lambda'], vectors['rtg']; den = np.linalg.norm(a)*np.linalg.norm(z)
                geometry.append(dict(date=date, axis='interaction',
                    action_direction_cosine=float(a@z/den) if den > 1e-12 else np.nan))
    return frame, np.asarray(weight_rows), pd.DataFrame(geometry)


def evaluate_model(policy, prepared, settings, root, seed, period='validation', tag='selected', screen=False):
    directory = evaluation_directory(root, policy.spec, seed, period, tag)
    sweep = scenarios(settings, screen)
    signature = data.digest([legacy.state_hash(policy.state_dict()), prepared['signature'], settings, sweep, period])
    marker = directory/'complete.json'
    if marker.exists():
        if data.read_json(marker)['signature'] != signature: raise ValueError(f'Stale evaluation: {directory}')
        expected = ['metrics.csv', 'episodes.csv', 'yearly.csv', 'paths_index.csv']
        if not all((directory/x).exists() for x in expected): raise RuntimeError(f'Incomplete evaluation files: {directory}')
        index = pd.read_csv(directory/'paths_index.csv')
        if any(not (Path(root)/p).exists() for p in index.path.unique()):
            raise RuntimeError(f'A saved portfolio archive is missing in {directory}. Restore it before resuming.')
        print(f'  REUSE {period}/{tag}: {policy.spec["id"]}, seed {seed}', flush=True)
        return pd.read_csv(directory/'metrics.csv')
    steps = period_steps(prepared, settings, period); metrics = []; episodes = []; yearly = []; index = []
    available = [s for s in sweep if requests_available(prepared, settings, s, steps)]
    missing = [dict(**s, available=False, reason='No common TRAIN-supported request for an episode horizon')
               for s in sweep if s not in available]
    for start in range(0, len(available), settings['evaluation_chunk_size']):
        chunk = available[start:start+settings['evaluation_chunk_size']]
        sub = directory/'chunks'/f'{start:04d}'; done = sub/'complete.json'
        chunk_sig = data.digest([signature, chunk])
        if done.exists():
            if data.read_json(done)['signature'] != chunk_sig: raise ValueError('Evaluation chunk signature changed.')
            if not all((sub/f).exists() for f in ['paths.npz', 'metrics.csv', 'episodes.csv', 'yearly.csv']):
                raise RuntimeError(f'Damaged completed evaluation chunk: {sub}')
        else:
            print(f'  {policy.spec["id"]} seed {seed} {period}/{tag}: '
                  f'requests {start+1}-{start+len(chunk)}/{len(available)}', flush=True)
            result = rollout(policy, prepared, settings, chunk, period)
            met, yr = metrics_for(result, chunk, prepared, settings)
            csv(sub/'metrics.csv', met); csv(sub/'yearly.csv', yr); csv(sub/'episodes.csv', result['episodes'])
            save_arrays(sub/'paths.npz', **{k: v for k, v in result.items() if k != 'episodes'},
                        dates=prepared['dataset'].dates[result['indices']].astype(str).to_numpy(dtype='U'),
                        assets=np.asarray(prepared['bundle']['permnos'], dtype='U'),
                        scenarios=np.array([s['scenario'] for s in chunk]))
            data.write_json(done, dict(signature=chunk_sig))
        metrics.append(pd.read_csv(sub/'metrics.csv')); episodes.append(pd.read_csv(sub/'episodes.csv'))
        yearly.append(pd.read_csv(sub/'yearly.csv'))
        for j, s in enumerate(chunk): index.append(dict(**s, path=str((sub/'paths.npz').relative_to(Path(root))), row=j))
    frame = pd.concat(metrics+[pd.DataFrame(missing)], ignore_index=True)
    meta = dict(model=policy.spec['id'], seed=seed, period=period, checkpoint=tag)
    for k, v in meta.items(): frame[k] = v
    csv(directory/'metrics.csv', frame)
    csv(directory/'episodes.csv', pd.concat(episodes, ignore_index=True) if episodes else pd.DataFrame(columns=['scenario']))
    csv(directory/'yearly.csv', pd.concat(yearly, ignore_index=True) if yearly else pd.DataFrame(columns=['scenario']))
    csv(directory/'paths_index.csv', pd.DataFrame(index, columns=['scenario', 'lambda_value', 'goal_fraction', 'request_type', 'path', 'row']))
    if tag == 'selected' and period == 'validation':
        probes, w, geom = fixed_state_probes(policy, prepared, settings, period)
        csv(directory/'fixed_state_probes.csv', probes); csv(directory/'control_geometry.csv', geom)
        save_arrays(directory/'probe_weights.npz', weights=w, assets=np.asarray(prepared['bundle']['permnos'], dtype='U'))
    data.write_json(marker, dict(signature=signature, available=len(available), missing=len(missing),
                                requests=sweep, meta=meta))
    return frame


def evaluate_teachers(prepared, settings, root):
    directory = Path(root)/'benchmarks'; signature = data.digest([prepared['signature'], settings])
    if (directory/'complete.json').exists():
        if data.read_json(directory/'complete.json')['signature'] != signature: raise ValueError('Stale benchmarks.')
        return pd.read_csv(directory/'metrics.csv')
    b = prepared['bundle']; rows = []
    eq = data.fixed_cash(b['tradable_mask'], b['tradable_mask'])
    variance = b['ex_ante_idiosyncratic_variance'] + np.asarray(b['ex_ante_factor_variance']).reshape(-1, 1)*b['ex_ante_factor_beta']**2
    lowvol = data.fixed_cash(1/np.sqrt(np.maximum(variance, 1e-8)), b['tradable_mask'])
    portfolios = [('equal_weight', np.nan, eq), ('inverse_volatility', np.nan, lowvol)]
    portfolios += [('teacher_'+t['id'], t['trajectory_lambda'], t['actions']) for t in prepared['teachers']]
    for period in ['validation', 'development']:
        ix = period_steps(prepared, settings, period)
        for name, lam, w in portfolios:
            r = np.sum(w[ix]*b['forward_returns'][ix], -1)
            rows.append(dict(model=name, lambda_value=lam, period=period, **old.performance(r),
                             interpretation='Teacher ensemble, not best teacher chosen on development' if name.startswith('teacher') else 'Daily target weights, same fixed cash and masks'))
    frame = pd.DataFrame(rows); csv(directory/'metrics.csv', frame)
    data.write_json(directory/'complete.json', dict(signature=signature))
    return frame


def numeric_metrics(r):
    r = np.asarray(r, dtype=float)
    if np.any(r <= -1) or not np.isfinite(r).all(): raise ValueError('Invalid return series.')
    n = r.shape[-1]
    growth = np.exp(np.cumsum(np.log1p(r), axis=-1))
    peak = np.maximum.accumulate(np.concatenate([np.ones((*r.shape[:-1], 1)), growth], -1), -1)[..., 1:]
    return np.stack([np.expm1(np.log1p(r).sum(-1)*252/n), r.std(-1)*np.sqrt(252),
                     (growth/peak-1).min(-1)], -1)


def paired_bootstrap(a, b, settings, block, seed=27):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 1: raise ValueError('Paired bootstrap requires equal date vectors.')
    rng = np.random.default_rng(seed); n = len(a)
    starts = rng.integers(0, n, (settings['bootstrap_resamples'], int(np.ceil(n/block))))
    ix = ((starts[..., None]+np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    values = numeric_metrics(b[ix])-numeric_metrics(a[ix]); point = numeric_metrics(b)-numeric_metrics(a)
    q = np.quantile(values, [.025, .975], axis=0); result = dict(block=block)
    for j, name in enumerate(['return', 'volatility', 'drawdown']):
        result.update({name+'_difference': float(point[j]), name+'_low': float(q[0, j]), name+'_high': float(q[1, j])})
    return result


def read_path(root, row):
    directory = Path(root)/'runs'/row['model']/f'seed_{int(row["seed"])}'/f'{row["period"]}_{row["checkpoint"]}'
    index = pd.read_csv(directory/'paths_index.csv')
    entry = index[index.scenario == row['scenario']].iloc[0]
    with np.load(Path(root)/entry.path, allow_pickle=False) as archive:
        return archive['returns'][int(entry.row)].copy(), archive['dates'].copy()


def pair_interval(root, a, b, settings, labels):
    ra, dates_a = read_path(root, a); rb, dates_b = read_path(root, b)
    if not np.array_equal(dates_a, dates_b): raise ValueError('Mismatched dates in paired comparison.')
    return [dict(**labels, **paired_bootstrap(ra, rb, settings, block)) for block in settings['bootstrap_blocks']]


def summarize(root, settings):
    root = Path(root); frames = []
    for path in sorted((root/'runs').glob('*/seed_*/*/complete.json')):
        if 'signature' in data.read_json(path) and (path.parent/'metrics.csv').exists():
            frames.append(pd.read_csv(path.parent/'metrics.csv'))
    if not frames: raise RuntimeError('No completed evaluations. Run training and evaluation cells first.')
    frame = pd.concat(frames, ignore_index=True); directory = root/'summary'
    csv(directory/'metrics.csv', frame)
    usable = frame[(frame.available == True) & (frame.request_type == 'common') & (frame.checkpoint == 'selected')].copy()
    effects = []; intervals = []; sensitivities = []; pareto = []
    for (model, seed, period), group in usable.groupby(['model', 'seed', 'period']):
        for _, row in group.iterrows():
            dominated = ((group.annualized_volatility <= row.annualized_volatility) &
                         (group.annualized_return >= row.annualized_return) &
                         ((group.annualized_volatility < row.annualized_volatility-1e-8) |
                          (group.annualized_return > row.annualized_return+1e-8))).any()
            pareto.append(dict(model=model, seed=seed, period=period, scenario=row.scenario,
                lambda_value=row.lambda_value, goal_fraction=row.goal_fraction,
                annualized_return=row.annualized_return, annualized_volatility=row.annualized_volatility,
                nondominated_in_this_grid=not bool(dominated)))
        for axis, held, varying in [('lambda', 'goal_fraction', 'lambda_value'), ('rtg', 'lambda_value', 'goal_fraction')]:
            for value, sub in group.groupby(held):
                sub = sub.sort_values(varying)
                if len(sub) < 2: continue
                a, b = sub.iloc[0], sub.iloc[-1]
                for metric, direction in [('annualized_return', 1 if axis == 'rtg' else -1),
                                           ('annualized_volatility', -1 if axis == 'lambda' else None),
                                           ('max_drawdown', 1 if axis == 'lambda' else None)]:
                    y = sub[metric].to_numpy(); span = float(np.ptp(y))
                    effects.append(dict(model=model, seed=seed, period=period, axis=axis, held_value=value,
                        metric=metric, endpoint_change=float(y[-1]-y[0]), span=span, flat=span < 1e-5,
                        adjacent_increase_fraction=float(np.mean(np.diff(y) > 1e-5)),
                        adjacent_decrease_fraction=float(np.mean(np.diff(y) < -1e-5)),
                        adjacent_desired_fraction=float(np.mean(direction*np.diff(y) > 1e-5)) if direction is not None else np.nan,
                        expected_direction_is_hypothesis=True, minimum_support_fraction=float(sub.support_fraction.min())))
                    x = np.log(sub.lambda_value.to_numpy()) if axis == 'lambda' else sub.request_at_nominal_horizon.to_numpy()
                    for j in range(len(x)-1):
                        sensitivities.append(dict(model=model, seed=seed, period=period, axis=axis,
                            held_value=value, metric=metric, input_low=float(x[j]), input_high=float(x[j+1]),
                            output_change=float(y[j+1]-y[j]),
                            slope=float((y[j+1]-y[j])/(x[j+1]-x[j])) if x[j+1]-x[j] > 1e-12 else np.nan,
                            input_units='log(lambda)' if axis == 'lambda' else 'nominal-horizon raw RTG'))
                if (axis == 'lambda' and np.isclose(value, .5)) or (axis == 'rtg' and value in [.05, 1., 20.]):
                    intervals.extend(pair_interval(root, a, b, settings, dict(model=model, seed=seed, period=period,
                                              axis=axis, held_value=value)))
    csv(directory/'control_effects.csv', pd.DataFrame(effects))
    csv(directory/'control_sensitivities.csv', pd.DataFrame(sensitivities))
    csv(directory/'pareto_membership.csv', pd.DataFrame(pareto))
    csv(directory/'endpoint_intervals.csv', pd.DataFrame(intervals))
    # Difference-of-differences across the four matched Transformer cells.
    factorial = []
    for metric in ['annualized_return', 'annualized_volatility', 'max_drawdown', 'goal_rmse']:
        if metric not in usable: continue
        wide = usable.pivot_table(index=['seed', 'period', 'lambda_value', 'goal_fraction'], columns='model', values=metric)
        required = ['A_rtg_only', 'B_lambda_only', 'C_joint', 'D_neither']
        if all(k in wide for k in required):
            x = wide[required].dropna()
            for key, row in x.iterrows():
                factorial.append(dict(zip(['seed', 'period', 'lambda_value', 'goal_fraction'], key), metric=metric,
                    interaction=float(row.C_joint-row.B_lambda_only-row.A_rtg_only+row.D_neither),
                    lambda_added_to_rtg=float(row.C_joint-row.A_rtg_only),
                    rtg_added_to_lambda=float(row.C_joint-row.B_lambda_only)))
    csv(directory/'factorial_interactions.csv', pd.DataFrame(factorial))
    # Fixed risk ceilings are selection targets, NOT guaranteed realized budgets.
    choices = []; comparisons = []; risk_budgets = [.12, .15, .18, .21]
    for (model, seed), val in usable[usable.period == 'validation'].groupby(['model', 'seed']):
        for budget in risk_budgets:
            candidates = val[val.annualized_volatility <= budget].sort_values(
                ['annualized_return', 'lambda_value', 'goal_fraction'], ascending=[False, True, True])
            if not len(candidates):
                choices.append(dict(model=model, seed=seed, risk_budget=budget, feasible_validation=False)); continue
            chosen = candidates.iloc[0]
            dev = usable[(usable.model == model) & (usable.seed == seed) & (usable.period == 'development') &
                         (usable.scenario == chosen.scenario)]
            row = dict(model=model, seed=seed, risk_budget=budget, feasible_validation=True,
                lambda_value=chosen.lambda_value, goal_fraction=chosen.goal_fraction,
                validation_return=chosen.annualized_return, validation_volatility=chosen.annualized_volatility)
            if len(dev):
                d = dev.iloc[0]; row.update(development_return=d.annualized_return,
                    development_volatility=d.annualized_volatility, development_drawdown=d.max_drawdown,
                    development_risk_exceeded=bool(d.annualized_volatility > budget), scenario=int(d.scenario))
            choices.append(row)
    choice_frame = pd.DataFrame(choices, columns=['model', 'seed', 'risk_budget', 'feasible_validation',
        'lambda_value', 'goal_fraction', 'validation_return', 'validation_volatility',
        'development_return', 'development_volatility', 'development_drawdown',
        'development_risk_exceeded', 'scenario'])
    csv(directory/'validation_risk_budget_choices.csv', choice_frame)
    for seed in settings['seeds']:
        for budget in risk_budgets:
            part = choice_frame[(choice_frame.seed == seed) & (choice_frame.risk_budget == budget)]
            for baseline in ['A_rtg_only', 'B_lambda_only', 'F_joint_mlp']:
                selected = part[part.model.isin(['C_joint', baseline]) & part.feasible_validation]
                if len(selected) != 2 or 'scenario' not in selected or selected.scenario.isna().any(): continue
                rows = []
                for model in [baseline, 'C_joint']:
                    scenario = int(selected[selected.model == model].iloc[0].scenario)
                    rows.append(usable[(usable.model == model) & (usable.seed == seed) &
                                       (usable.period == 'development') & (usable.scenario == scenario)].iloc[0])
                comparisons.extend(pair_interval(root, *rows, settings, dict(seed=seed, risk_budget=budget,
                    baseline=baseline, method='C_joint', period='development')))
    csv(directory/'paired_model_comparisons.csv', pd.DataFrame(comparisons))
    paired_controls = []
    for baseline in ['A_rtg_only', 'B_lambda_only', 'F_joint_mlp', 'G_shuffle_rtg', 'H_shuffle_lambda']:
        common = usable[usable.model == 'C_joint'].merge(usable[usable.model == baseline],
            on=['seed', 'period', 'scenario', 'lambda_value', 'goal_fraction', 'request_type'], suffixes=('_joint', '_control'))
        for _, row in common.iterrows():
            record = {k: row[k] for k in ['seed', 'period', 'scenario', 'lambda_value', 'goal_fraction']}
            record['control'] = baseline
            for metric in ['annualized_return', 'annualized_volatility', 'max_drawdown', 'goal_rmse']:
                if metric+'_joint' in row:
                    record[metric+'_joint_minus_control'] = row[metric+'_joint']-row[metric+'_control']
            paired_controls.append(record)
    csv(directory/'paired_grid_comparisons.csv', pd.DataFrame(paired_controls))
    # Concise guide, not an automated declaration of scientific success.
    data.write_json(directory/'interpretation.json', dict(
        grid='Common numerical requests across lambda; within-lambda percentiles are secondary.',
        selection='Minimum factual validation scaled MSE. Last checkpoint is validation-only diagnostic.',
        risk_choices='Each model request chosen on validation, then carried unchanged to development.',
        bootstrap='Paired circular date-block 95% intervals, conditional on models; not search-adjusted.',
        warnings=['2022-2024 is previously inspected development.', 'Three seeds are not independent markets.',
                  'Unsupported common grids are missing, not filled with substituted requests.',
                  'Support flags are marginal; conditional state support is not established.',
                  'Forecast variance ordering does not guarantee realized return or drawdown ordering.',
                  'Fixed 5% cash, no costs, and no stock-cap guarantee on student weights.']))
    return frame


def plot_history(root):
    root = Path(root); paths = sorted((root/'runs').glob('*/seed_*/history.csv'))
    models = sorted({p.parent.parent.name for p in paths}); figures = []
    if not models: return figures
    for metric in ['objective', 'fixed_composite']:
        fig, axes = plt.subplots(int(np.ceil(len(models)/2)), 2, figsize=(14, 3.4*int(np.ceil(len(models)/2))), squeeze=False)
        for ax, model in zip(axes.flat, models):
            for path in paths:
                if path.parent.parent.name != model: continue
                h = pd.read_csv(path); seed = path.parent.name
                line, = ax.plot(h.epoch, h['train_'+metric], label=seed+' train')
                ax.plot(h.epoch, h['val_'+metric], '--', color=line.get_color(), label=seed+' val')
            ax.set(title=model, xlabel='Epoch', ylabel='Scaled MSE' if metric == 'objective' else 'Fixed composite (diagnostic)')
            ax.grid(alpha=.2); ax.legend(fontsize=7)
        for ax in list(axes.flat)[len(models):]: ax.axis('off')
        fig.tight_layout(); (root/'plots').mkdir(exist_ok=True)
        fig.savefig(root/'plots'/f'convergence_{metric}.png', dpi=160); figures.append(fig)
    return figures


def plot_results(root, period='development'):
    root = Path(root); directory = root/'plots'; directory.mkdir(exist_ok=True)
    f = pd.read_csv(root/'summary/metrics.csv')
    f = f[(f.period == period) & (f.checkpoint == 'selected') & (f.request_type == 'common') & (f.available == True)]
    figures = []
    if f.empty:
        print('No supported common-grid results. Inspect audits/request_support.csv.'); return figures
    metrics = ['annualized_return', 'annualized_volatility', 'max_drawdown']
    # Three central controls, same color ranges within each metric column.
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), squeeze=False)
    for row, model in enumerate(['A_rtg_only', 'B_lambda_only', 'C_joint']):
        one = f[f.model == model]
        for col, metric in enumerate(metrics):
            ax = axes[row, col]
            matrix = one.pivot_table(index='lambda_value', columns='goal_fraction', values=metric, aggfunc='mean').sort_index()
            if matrix.empty: ax.axis('off'); continue
            im = ax.imshow(100*matrix.to_numpy(), aspect='auto', origin='lower', cmap='viridis',
                           vmin=100*f[metric].min(), vmax=100*f[metric].max())
            ax.set_xticks(range(len(matrix.columns)), [f'{x:g}' for x in matrix.columns])
            ax.set_yticks(range(len(matrix.index)), [f'{x:g}' for x in matrix.index])
            ax.set(title=f'{model}: {metric}', xlabel='Fraction of common TRAIN request range', ylabel='Lambda')
            fig.colorbar(im, ax=ax, label='%')
    fig.suptitle(f'{period}: seed-mean common numerical RTG grids (not independent risk/return guarantees)')
    fig.tight_layout(); fig.savefig(directory/f'{period}_joint_grids.png', dpi=160); figures.append(fig)
    fig, axes = plt.subplots(1, 4, figsize=(21, 4))
    fourth = 'effective_assets' if 'effective_assets' in f.columns else 'avg_effective_assets'
    columns = metrics+[fourth]
    for model in ['A_rtg_only', 'B_lambda_only', 'C_joint', 'F_joint_mlp', 'G_shuffle_rtg', 'H_shuffle_lambda']:
        one = f[(f.model == model) & np.isclose(f.goal_fraction, .5)]
        for ax, metric in zip(axes, columns):
            if metric not in one or one.empty: continue
            agg = one.groupby('lambda_value')[metric].agg(['mean', 'std'])
            factor = 1 if metric == fourth else 100
            ax.plot(agg.index, factor*agg['mean'], marker='.', label=model)
            ax.fill_between(agg.index, factor*(agg['mean']-agg['std'].fillna(0)), factor*(agg['mean']+agg['std'].fillna(0)), alpha=.1)
            ax.set(xscale='log', xlabel='Lambda', title=metric); ax.grid(alpha=.2)
    axes[0].legend(fontsize=7); fig.suptitle(f'{period}: common middle RTG request; bands = seed SD, not confidence intervals')
    fig.tight_layout(); fig.savefig(directory/f'{period}_lambda_curves.png', dpi=160); figures.append(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, lam in zip(axes, [.05, 1., 20.]):
        for model in ['A_rtg_only', 'B_lambda_only', 'C_joint', 'F_joint_mlp', 'G_shuffle_rtg']:
            one = f[(f.model == model) & np.isclose(f.lambda_value, lam)]
            if one.empty: continue
            grouped = one.groupby('goal_fraction')[['mean_requested', 'mean_achieved']].mean()
            ax.plot(100*grouped.mean_requested, 100*grouped.mean_achieved, '.-', label=model)
        lim = ax.get_xlim(); ax.plot(lim, lim, 'k:', linewidth=1, label='Exact mean tracking')
        ax.set(title=f'Lambda = {lam:g}', xlabel='Requested episode return (%)', ylabel='Achieved episode return (%)'); ax.grid(alpha=.2)
    axes[0].legend(fontsize=7); fig.suptitle(f'{period}: horizon-matched calibration, not CAGR')
    fig.tight_layout(); fig.savefig(directory/f'{period}_rtg_calibration.png', dpi=160); figures.append(fig)
    fig, ax = plt.subplots(figsize=(9, 6))
    for model in ['A_rtg_only', 'B_lambda_only', 'C_joint', 'D_neither', 'E_lambda_mlp', 'F_joint_mlp']:
        one = f[f.model == model].groupby(['lambda_value', 'goal_fraction'])[metrics].mean()
        if one.empty: continue
        ax.scatter(100*one.annualized_volatility, 100*one.annualized_return, s=20, alpha=.65, label=model)
    if (root/'benchmarks/metrics.csv').exists():
        bench = pd.read_csv(root/'benchmarks/metrics.csv'); bench = bench[bench.period == period]
        teacher = bench[bench.model.str.startswith('teacher')]
        ax.scatter(100*teacher.annualized_volatility, 100*teacher.annualized_return, color='gray', marker='x', s=15, alpha=.3, label='Teachers')
        for name in ['equal_weight', 'inverse_volatility']:
            one = bench[bench.model == name]
            ax.scatter(100*one.annualized_volatility, 100*one.annualized_return, marker='*', s=130, label=name)
    ax.set(xlabel='Annualized volatility (%)', ylabel='Annualized return (%)', title=f'{period}: all supported requests, not all Pareto-efficient')
    ax.grid(alpha=.2); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(directory/f'{period}_achievable_portfolios.png', dpi=160); figures.append(fig)
    return figures


def export_portfolio(root, model='C_joint', seed=42, period='development', lambda_value=1., goal_fraction=.5):
    directory = Path(root)/'runs'/model/f'seed_{seed}'/f'{period}_selected'
    index = pd.read_csv(directory/'paths_index.csv')
    match = index[(index.request_type == 'common') & np.isclose(index.lambda_value, lambda_value) & np.isclose(index.goal_fraction, goal_fraction)]
    if match.empty: raise ValueError('This common-grid request is unavailable; inspect support audits.')
    row = match.iloc[0]
    with np.load(Path(root)/row.path, allow_pickle=False) as archive:
        frame = pd.DataFrame(archive['weights'][int(row.row)], index=pd.to_datetime(archive['dates']), columns=archive['assets'])
    path = Path(root)/'summary'/f'weights_{model}_{seed}_{period}_lambda{lambda_value:g}_goal{goal_fraction:g}.csv'
    csv(path, frame.rename_axis('date').reset_index())
    return frame, path
