"""V28: causal regime/request experiments and a matched teacher/loss factorial.

No research runs execute on import. V27 is a read-only prerequisite, not a
training function to call again. All new artifacts live in a separate root.
"""
from __future__ import annotations

from copy import deepcopy
import gc
import hashlib
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import torch

import lambda_rtg_v27 as base
import joint_evaluation_v27 as grid
import rtg_data_v26 as data

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'data/outputs/lambda_regimes_v28'
PARENT = base.OUTPUT
PARENT_MODELS = ['A_rtg_only', 'B_lambda_only', 'C_joint', 'F_joint_mlp']


def default_settings(parent=PARENT):
    path = Path(parent) / 'protocol.json'
    if not path.exists():
        raise FileNotFoundError(f'V28 reuses completed V27 fits. Missing {path}')
    return dict(training=deepcopy(data.read_json(path)['settings']),
        trend_window=60, volatility_window=20, volatility_quantile=.67,
        diagnostic_lambdas=[.05, 1., 20.], diagnostic_goals=[.1, .5, .9],
        support_min_episodes=20, forecast_horizon=21, forecast_min_dates=252,
        forecast_fold_sessions=126, forecast_inner_dates=63, forecast_stride=5,
        forecast_assets_per_date=100, ridge_alphas=[.1, 1., 10., 100.],
        learned_shares=[.25, .5, .75, 1.], quality_min_episodes=8,
        quality_strength=1., quality_bounds=[.5, 2.],
        evaluation_checkpoint_steps=63, evaluation_chunk_size=6,
        risk_budgets=[.12, .15, .18, .21], seed=2801)


def experiment_plan():
    return [dict(id=name, architecture='transformer', use_lambda=True,
                 use_rtg=rtg, corruption=None, bank=bank, weighted=weighted)
            for name, bank, weighted, rtg in [
                ('T_old_weighted', 'original', True, True),
                ('T_new_uniform', 'upgraded', False, True),
                ('T_new_weighted', 'upgraded', True, True),
                ('T_new_lambda_only', 'upgraded', True, False)]]


def register(settings, root=OUTPUT, parent=PARENT):
    root, parent = Path(root).resolve(), Path(parent).resolve()
    if root == parent or parent in root.parents or root in parent.parents:
        raise ValueError('Use disjoint V27 and V28 output directories.')
    protocol = data.read_json(parent/'protocol.json')
    if settings['training'] != protocol['settings']:
        raise ValueError('Matched training settings must equal V27. Do not silently reuse a different baseline.')
    base.validate_settings(settings['training'])
    for name in ['trend_window', 'volatility_window', 'support_min_episodes',
                 'forecast_horizon', 'forecast_min_dates', 'forecast_fold_sessions',
                 'forecast_inner_dates', 'forecast_stride', 'forecast_assets_per_date',
                 'quality_min_episodes', 'evaluation_checkpoint_steps', 'evaluation_chunk_size']:
        if settings[name] < 1 or int(settings[name]) != settings[name]:
            raise ValueError(f'{name} must be a positive integer.')
    if not 0 < settings['volatility_quantile'] < 1:
        raise ValueError('Volatility quantile must be between zero and one.')
    if not 0 < settings['quality_bounds'][0] < 1 < settings['quality_bounds'][1]:
        raise ValueError('Quality bounds must straddle one.')
    if len(settings['learned_shares']) != len(settings['training']['teacher_signals']):
        raise ValueError('One learned share is needed per teacher signal slot.')
    if any(not 0 <= x <= 1 for x in settings['learned_shares']) or any(x <= 0 for x in settings['ridge_alphas']):
        raise ValueError('Invalid forecast blend or ridge penalty.')
    # Check the files actually used by V27, not newly added study modules.
    mismatches = [name for name, value in protocol['source'].items()
                  if not (ROOT/name).exists() or hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != value]
    if mismatches:
        raise ValueError(f'V27 source provenance changed: {mismatches}. Restore/compare before reuse.')
    runtime = dict(python=platform.python_version(), torch=torch.__version__,
                   numpy=np.__version__, pandas=pd.__version__, device='cpu',
                   machine=platform.machine(), threads=settings['training']['threads'])
    for key in ['torch', 'numpy', 'machine']:
        if str(runtime[key]) != str(protocol['runtime'][key]):
            raise ValueError(f'V27 {key} differs: {protocol["runtime"][key]} vs {runtime[key]}. '
                             'Do not label cross-environment reuse as an exact matched baseline.')
    for spec in protocol['plan']:
        if spec['id'] not in PARENT_MODELS:
            continue
        for seed in settings['training']['seeds']:
            directory = base.run_directory(parent, spec, seed)
            progress = data.read_json(directory/'progress.json')
            if not progress['completed'] or not (directory/'checkpoint.pt').exists():
                raise RuntimeError(f'Complete the prerequisite V27 fit first: {directory}')
    sources = dict(protocol['source'])
    for name in ['lambda_regimes_v28.py', 'regime_evaluation_v28.py']:
        sources[name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    payload = dict(schema=1, settings=settings, parent=str(parent),
        parent_signature=protocol['signature'], parent_data=data.read_json(parent/'audits/data.json'),
        sources=sources, runtime=runtime, plan=experiment_plan(),
        selection='Unweighted factual validation MSE, never development returns.',
        scope='2022-2024 is previously inspected development. No cost or risk-budget guarantees.')
    signature = data.digest(payload)
    path = root/'protocol.json'
    if path.exists() and data.read_json(path)['signature'] != signature:
        raise ValueError(f'Changed V28 code/settings/data provenance: use a NEW directory, not {root}.')
    data.write_json(path, dict(signature=signature, **payload))
    torch.set_num_threads(settings['training']['threads'])
    torch.backends.mha.set_fastpath_enabled(False)
    plan = pd.DataFrame(experiment_plan())
    plan['fits'] = len(settings['training']['seeds'])
    plan['updates_per_fit'] = settings['training']['epochs']*settings['training']['batches']
    base.csv(root/'plan.csv', plan)
    print(f'V28: {plan.fits.sum()} NEW fits; {int((plan.fits*plan.updates_per_fit).sum()):,} updates. '
          'V27 models are read-only. A1-A3 use inference, not retraining.', flush=True)
    return plan


def prepare_original(settings, root=OUTPUT, parent=PARENT, bundle=None, teachers=None):
    prepared = base.prepare(settings['training'], Path(root)/'original', bundle, teachers)
    expected = data.read_json(Path(parent)/'audits/data.json')
    if prepared['signature'] != expected['signature'] or prepared['mse_scale'] != expected['mse_scale']:
        raise ValueError('Reconstructed market/teacher data do not match V27. No baseline was retrained.')
    return prepared


def parent_policy(name, seed, prepared, settings, parent=PARENT):
    protocol = data.read_json(Path(parent)/'protocol.json')
    spec = next(s for s in protocol['plan'] if s['id'] == name)
    return base.load_policy(spec, seed, prepared, settings['training'], parent)


def causal_regimes(prepared, settings):
    b, d = prepared['bundle'], prepared['dataset']
    eq = data.fixed_cash(b['tradable_mask'], b['tradable_mask'])
    # returns[t] is observed at allocation t; forward_returns[t] is not.
    observed = np.sum(eq*b['returns'], axis=1)
    series = pd.Series(observed, index=d.dates)
    if not np.isfinite(observed).all() or np.any(observed <= -1):
        raise ValueError('Observed market returns must be finite and greater than -100%.')
    trend = np.expm1(np.log1p(series).rolling(settings['trend_window']).sum())
    volatility = series.rolling(settings['volatility_window']).std(ddof=0)*np.sqrt(252)
    training = volatility.iloc[:d.fit_stop].dropna()
    if training.empty:
        raise ValueError('Not enough training history for the causal volatility threshold.')
    threshold = float(training.quantile(settings['volatility_quantile']))
    valid = trend.notna() & volatility.notna()
    code = np.where(valid, 2*(trend.to_numpy() < 0)+(volatility.to_numpy() > threshold), -1)
    names = {-1:'warmup', 0:'positive_low_vol', 1:'positive_high_vol',
             2:'negative_low_vol', 3:'negative_high_vol'}
    frame = pd.DataFrame(dict(date=d.dates.astype(str), trend=trend.to_numpy(),
        volatility=volatility.to_numpy(), regime=code, regime_name=[names[x] for x in code],
        stress=code == 3, threshold=threshold, observed_market_return=observed,
        benchmark_forward_return=np.sum(eq*b['forward_returns'], axis=1)))
    return frame


def ridge_fit(x, y, alpha):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    z = np.column_stack([np.ones(len(x)), (x-mean)/scale])
    penalty = np.eye(z.shape[1])*alpha*len(x); penalty[0, 0] = 0
    coef = np.linalg.solve(z.T@z+penalty, z.T@y)
    return mean, scale, coef


def ridge_predict(fit, x):
    mean, scale, coef = fit
    return np.column_stack([np.ones(len(x)), (x-mean)/scale])@coef


def _forecast_training_rows(features, targets, mask, dates, settings):
    xs, ys = [], []
    for t in dates[::settings['forecast_stride']]:
        ids = np.flatnonzero(mask[t] & np.isfinite(targets[t]))
        if not len(ids):
            continue
        if len(ids) > settings['forecast_assets_per_date']:
            ids = np.random.default_rng([settings['seed'], int(t)]).choice(
                ids, settings['forecast_assets_per_date'], replace=False)
        xs.append(features[t, ids]); ys.append(targets[t, ids])
    if not xs:
        raise ValueError('No eligible causal forecaster observations.')
    return np.concatenate(xs), np.concatenate(ys)


def learned_forecasts(prepared, settings, root=OUTPUT):
    """Nested chronological ridge fits; every TRAIN forecast is out of fold."""
    b, d = prepared['bundle'], prepared['dataset']; directory = Path(root)/'forecaster'
    signature = data.digest([prepared['signature'], settings,
                             data.read_json(Path(root)/'protocol.json')['signature']])
    marker = directory/'complete.json'
    if marker.exists():
        if data.read_json(marker)['signature'] != signature:
            raise ValueError('Stale forecaster cache.')
        return np.load(directory/'forecasts.npy', mmap_mode='r'), pd.read_csv(directory/'folds.csv')
    n, assets = b['tradable_mask'].shape; horizon = settings['forecast_horizon']
    features = b['states'].reshape(n, -1, assets).transpose(0, 2, 1)[:, :-1].astype(np.float64)
    active = b['tradable_mask'][:, :-1] > .5
    eq = data.fixed_cash(b['tradable_mask'], b['tradable_mask'])
    market = np.sum(eq*b['forward_returns'], -1)
    excess = b['forward_returns'][:, :-1]-market[:, None]
    cumulative = np.vstack([np.zeros((1, assets-1)), np.cumsum(excess, axis=0)])
    targets = np.full((n, assets-1), np.nan)
    targets[:n-horizon+1] = cumulative[horizon:]-cumulative[:-horizon]
    # Require the forward-label window to remain observable for that security.
    counts = np.vstack([np.zeros((1, assets-1)), np.cumsum(active, axis=0)])
    valid = np.zeros_like(active)
    valid[:n-horizon+1] = counts[horizon:]-counts[:-horizon] == horizon
    forecast = np.full((n, assets), np.nan, np.float32)
    rows = []; candidates = np.arange(n)
    starts = list(range(settings['forecast_min_dates']+horizon, d.fit_stop,
                        settings['forecast_fold_sessions']))+[d.fit_stop]
    for i, start in enumerate(starts):
        end = starts[i+1] if i+1 < len(starts) else n
        eligible = candidates[(candidates+horizon <= start) & (candidates+horizon <= d.fit_stop)]
        if len(eligible) < settings['forecast_min_dates']:
            rows.append(dict(prediction_start=start, prediction_end=end, fallback=True,
                             reason='Too few matured training dates', max_target_end=-1)); continue
        inner_start = int(eligible[max(0, len(eligible)-settings['forecast_inner_dates'])])
        inner_fit = eligible[eligible+horizon <= inner_start]
        inner_val = eligible[eligible >= inner_start]
        alpha = float(settings['ridge_alphas'][0]); errors = {}
        if len(inner_fit) >= max(5, settings['forecast_min_dates']//2) and len(inner_val):
            x0, y0 = _forecast_training_rows(features, targets, valid, inner_fit, settings)
            x1, y1 = _forecast_training_rows(features, targets, valid, inner_val, settings)
            for candidate in settings['ridge_alphas']:
                prediction = ridge_predict(ridge_fit(x0, y0, candidate), x1)
                errors[float(candidate)] = float(np.mean((prediction-y1)**2))
            alpha = min(errors, key=errors.get)
        x, y = _forecast_training_rows(features, targets, valid, eligible, settings)
        fit = ridge_fit(x, y, alpha)
        # Units are annual arithmetic excess return, plus the teachers' common
        # 6% intercept. No future realized mean calibrates a prediction.
        for t in range(start, end):
            raw = ridge_predict(fit, features[t])*252/horizon
            forecast[t, :-1] = np.clip(.06+raw, -.25, .50)
            forecast[t, -1] = b['ex_ante_expected_returns'][t, -1]
        rows.append(dict(prediction_start=start, prediction_end=end, fallback=False,
            max_target_end=int(eligible[-1]+horizon), fitting_dates=len(eligible),
            fitting_rows=len(x), alpha=alpha, inner_mse=errors.get(alpha, np.nan),
            frozen_after_training=start == d.fit_stop))
        print(f'Forecast fold {i+1}/{len(starts)}: observations before {d.dates[start].date()}, '
              f'alpha={alpha:g}', flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_array(directory/'forecasts.npy', forecast)
    frame = pd.DataFrame(rows); base.csv(directory/'folds.csv', frame)
    # Descriptive diagnostics never select the forecaster or a teacher.
    diagnostics = []
    for name, ix in [('training_oof', np.arange(d.fit_stop)),
                     ('validation', grid.period_steps(prepared, settings['training'], 'validation')),
                     ('development', grid.period_steps(prepared, settings['training'], 'development'))]:
        limit = d.fit_stop if name == 'training_oof' else int(ix[-1])+1
        completed_dates = ix[ix+horizon <= limit]
        available_slots = int(active[completed_dates].sum())
        complete_slots = int(valid[completed_dates].sum())
        daily_ic, errors, forecast_days = [], [], 0
        for t in ix:
            if t+horizon > limit:
                continue
            good = valid[t] & np.isfinite(forecast[t, :-1])
            if good.sum() < 3:
                continue
            predicted = (forecast[t, :-1][good]-.06)*horizon/252
            observed = targets[t, good]
            errors.append(float(np.mean((predicted-observed)**2))); forecast_days += 1
            if predicted.std() > 1e-12 and observed.std() > 1e-12:
                daily_ic.append(float(np.corrcoef(predicted, observed)[0, 1]))
        diagnostics.append(dict(period=name, forecast_days=forecast_days,
            available_asset_dates=available_slots, complete_label_asset_dates=complete_slots,
            incomplete_label_exclusions=available_slots-complete_slots,
            mean_daily_cross_sectional_correlation=np.mean(daily_ic) if daily_ic else np.nan,
            mean_squared_error=np.mean(errors) if errors else np.nan,
            interpretation='Overlapping outcomes; descriptive. Labels crossing missing/tradability gaps are excluded; selection bias remains possible.'))
    base.csv(directory/'skill.csv', pd.DataFrame(diagnostics))
    data.write_json(marker, dict(signature=signature))
    return np.load(directory/'forecasts.npy', mmap_mode='r'), frame


def atomic_array(path, array):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.save(stream, array, allow_pickle=False)
    temp.replace(path)


def upgraded_teachers(original, forecast, settings, root=OUTPUT):
    b = original['bundle']; training = settings['training']; directory = Path(root)/'teacher_cache'
    signature = data.digest([original['signature'], data.array_digest(forecast), settings])
    directory = directory/signature; teachers = []; cached_key = None; mixed = None
    shares = dict(zip(training['teacher_signals'], settings['learned_shares']))
    for i, teacher in enumerate(original['teachers']):
        variant = deepcopy(teacher['variant'])
        required = ['signal', 'noise', 'behavior_seed', 'risk_aversion']
        if not all(k in variant for k in required):
            raise ValueError('Upgraded bank requires the matched controlled teacher catalog.')
        variant['learned_share'] = shares[variant['signal']]
        key = data.digest(variant); path = directory/f'{key}.npy'
        if not path.exists():
            fkey = tuple(variant[k] for k in ['signal', 'noise', 'behavior_seed'])
            if fkey != cached_key:
                original_forecast = data.causal_forecasts(b, *fkey)
                # Same random perturbation and annual units as the existing bank.
                noise = np.random.default_rng(variant['behavior_seed']).normal(size=forecast[:, :-1].shape)
                learned = np.array(forecast, copy=True)
                learned[:, :-1] = np.clip(learned[:, :-1]+.08*variant['noise']*noise, -.25, .50)
                share = variant['learned_share']
                mixed = (1-share)*original_forecast+share*learned
                warmup = ~np.isfinite(learned).all(axis=1)
                mixed[warmup] = original_forecast[warmup]
                mixed = mixed.astype(np.float32); cached_key = fkey
            print(f'Upgraded teacher {i+1}/{len(original["teachers"])}', flush=True)
            actions = data.controlled_actions(b, mixed, variant['risk_aversion'], training, variant['behavior_seed'])
            atomic_array(path, actions)
        actions = np.load(path, mmap_mode='r', allow_pickle=False)
        if actions.shape != b['tradable_mask'].shape:
            raise ValueError('Damaged upgraded teacher cache.')
        teachers.append(dict(id=key, strategy_name='learned_forecast', variant=variant,
            trajectory_lambda=teacher['trajectory_lambda'], actions=actions,
            rewards=np.sum(actions*b['forward_returns'], axis=1).astype(np.float32)))
    data.write_json(directory/'complete.json', dict(signature=signature, teachers=len(teachers)))
    return teachers


def prepare_upgraded(original, teachers, settings, root=OUTPUT):
    p = base.prepare(settings['training'], Path(root)/'upgraded_raw', original['bundle'], teachers)
    # Actions and factual raw RTG change; state, lambda and RTG input units do not.
    p['dataset'].normalizer = deepcopy(original['dataset'].normalizer)
    p['codec'].mean, p['codec'].std = original['codec'].mean, original['codec'].std
    p['mse_scale'] = original['mse_scale']
    p['signature'] = data.digest([p['signature'], 'v27_normalization', original['signature'], p['mse_scale']])
    data.write_json(Path(root)/'upgraded_normalization.json', dict(signature=p['signature'],
        original_signature=original['signature'], raw_rtg_mean=p['codec'].mean,
        raw_rtg_std=p['codec'].std, mse_scale=p['mse_scale'],
        grid='Primary requests use the ORIGINAL training range. Upgraded support is audited separately.'))
    return p


def bounded_weights(scores, low=.5, high=2.):
    raw = np.exp(np.clip(np.asarray(scores, float), -10, 10))
    lo, hi = float(raw.min()/high)*.5, float(raw.max()/low)*2
    for _ in range(70):
        middle = (lo+hi)/2
        if np.clip(raw/middle, low, high).mean() > 1:
            lo = middle
        else:
            hi = middle
    return np.clip(raw/((lo+hi)/2), low, high)


def quality_weights(prepared, regimes, settings, bank, root=OUTPUT):
    """Weights for training only, predicted before each episode's first action."""
    directory = Path(root)/'quality'/bank
    signature = data.digest([prepared['signature'], settings])
    marker = directory/'complete.json'
    if marker.exists():
        if data.read_json(marker)['signature'] != signature:
            raise ValueError('Stale quality weights.')
        return np.load(directory/'weights.npy', mmap_mode='r'), pd.read_csv(directory/'episodes.csv')
    b, d = prepared['bundle'], prepared['dataset']; rows = []
    for a in np.unique(d.starts[:d.fit_stop]):
        z = int(d.ends[a]); h = z-a
        for i, teacher in enumerate(prepared['teachers']):
            w = np.asarray(teacher['actions'][a]); r = teacher['rewards'][a:z]
            variance = float(np.sum(w*w*b['ex_ante_idiosyncratic_variance'][a])+
                float(np.asarray(b['ex_ante_factor_variance'][a]).reshape(-1)[0])*(w@b['ex_ante_factor_beta'][a])**2)
            past = teacher['rewards'][max(0, a-settings['training']['horizon']):a]
            rows.append(dict(teacher=i, start=int(a), end=z, lambda_value=teacher['trajectory_lambda'],
                horizon=h, forecast_return=float(w@b['ex_ante_expected_returns'][a]), forecast_variance=variance,
                concentration=float(w@w), past_mean=float(past.mean()) if len(past) else 0.,
                past_variance=float(past.var()) if len(past) else 0.,
                trend=float(regimes.iloc[a].trend) if np.isfinite(regimes.iloc[a].trend) else 0.,
                market_vol=float(regimes.iloc[a].volatility) if np.isfinite(regimes.iloc[a].volatility) else 0.,
                utility=float(252*r.mean()-6*teacher['trajectory_lambda']*252*r.var()),
                raw_rtg=float(teacher['raw_rtg'][a])))
    frame = pd.DataFrame(rows)
    columns = ['lambda_value', 'horizon', 'forecast_return', 'forecast_variance',
               'concentration', 'past_mean', 'past_variance', 'trend', 'market_vol']
    x = frame[columns].to_numpy(); x[:, 0] = np.log(x[:, 0])
    frame['predicted_utility'] = np.nan; frame['weight'] = 1.
    frame['max_fit_outcome_end'] = -1; frame['fitting_episodes'] = 0
    for a, group in frame.groupby('start', sort=True):
        earlier = frame.end <= a
        n_episodes = frame.loc[earlier, 'start'].nunique()
        if n_episodes < settings['quality_min_episodes'] or earlier.sum() < 2*x.shape[1]:
            continue
        fit = ridge_fit(x[earlier], frame.loc[earlier, 'utility'].to_numpy(), 1.)
        frame.loc[group.index, 'predicted_utility'] = ridge_predict(fit, x[group.index])
        frame.loc[group.index, 'max_fit_outcome_end'] = int(frame.loc[earlier, 'end'].max())
        frame.loc[group.index, 'fitting_episodes'] = n_episodes
        centered = frame.loc[earlier, 'utility']-frame.loc[earlier].groupby(
            ['start', 'lambda_value']).utility.transform('median')
        scale = max(float(centered.std(ddof=0)), 1e-4)
        for _, subgroup in group.groupby('lambda_value'):
            prediction = frame.loc[subgroup.index, 'predicted_utility'].to_numpy()
            score = settings['quality_strength']*(prediction-np.median(prediction))/scale
            frame.loc[subgroup.index, 'weight'] = bounded_weights(score, *settings['quality_bounds'])
    weights = np.ones((len(prepared['teachers']), len(d.dates)), np.float32)
    for row in frame.itertuples():
        weights[row.teacher, row.start:row.end] = row.weight
    atomic_array(directory/'weights.npy', weights)
    base.csv(directory/'episodes.csv', frame)
    coverage = frame.groupby(['start', 'lambda_value']).agg(
        mean_weight=('weight', 'mean'), min_weight=('weight', 'min'), max_weight=('weight', 'max'),
        teachers=('teacher', 'size'), fitting_episodes=('fitting_episodes', 'first')).reset_index()
    coverage['effective_teachers'] = frame.groupby(['start', 'lambda_value']).weight.apply(
        lambda w: float(w.sum()**2/(w*w).sum())).to_numpy()
    base.csv(directory/'coverage.csv', coverage)
    data.write_json(marker, dict(signature=signature, validation_weights='Always one; never used for selection.'))
    return np.load(directory/'weights.npy', mmap_mode='r'), frame


def weighted_loss(policy, batch, prepared, pair_weights=None):
    prediction = policy(batch)
    terms = base.legacy.fixed_components(prediction, batch)
    valid = batch['attention_mask'].bool() & (batch['action_mask'].sum(-1) > 0)
    mask = batch['action_mask']
    pred = prediction*mask; pred = pred/pred.sum(-1, keepdim=True).clamp_min(1e-8)
    target = batch['actions']*mask; target = target/target.sum(-1, keepdim=True).clamp_min(1e-8)
    step = ((pred-target).square()*mask).sum(-1)/mask.sum(-1).clamp_min(1)
    weight = torch.ones_like(step) if pair_weights is None else pair_weights[:, None].expand_as(step)
    # Expected group weight is one. Normalize by valid tokens, NOT by the random
    # minibatch weight sum; the uniform arm is exactly the original V27 MSE.
    objective = (step*weight*valid).sum()/valid.sum().clamp_min(1)*prepared['mse_scale']
    result = dict(objective=objective, unweighted=terms['mse_loss']*prepared['mse_scale'],
                  fixed_composite=terms['loss'], mse=terms['mse_loss'])
    if not all(bool(torch.isfinite(v)) for v in result.values()):
        raise FloatingPointError('Nonfinite V28 loss.')
    return result


@torch.no_grad()
def evaluate_loss(policy, prepared, training, weights, validation):
    policy.eval(); d = prepared['dataset']; totals = {}; count = 0
    pairs = d.evaluation_pairs(validation, training['validation_samples'] if validation else training['train_log_samples'])
    for a in range(0, len(pairs), training['batch_size']):
        chunk = pairs[a:a+training['batch_size']]; batch = d.batch(chunk, factual=True)
        w = None if validation or weights is None else torch.tensor([weights[i, t] for i, t in chunk])
        terms = weighted_loss(policy, batch, prepared, w); n = int(batch['attention_mask'].sum())
        for key, value in terms.items():
            totals[key] = totals.get(key, 0.)+n*float(value)
        count += n
    return {k:v/count for k, v in totals.items()}


def fit_signature(spec, seed, prepared, settings, root, weights):
    return data.digest([data.read_json(Path(root)/'protocol.json')['signature'], spec, seed,
                        prepared['signature'], data.array_digest(weights) if weights is not None else None])


def fit(spec, seed, prepared, settings, weights=None, root=OUTPUT, interrupt_after=None):
    training = settings['training']; directory = base.run_directory(root, spec, seed)
    directory.mkdir(parents=True, exist_ok=True); path = directory/'checkpoint.pt'
    if bool(spec['weighted']) != (weights is not None):
        raise ValueError('Wrong quality-weight configuration for this factorial cell.')
    signature = fit_signature(spec, seed, prepared, settings, root, weights)
    base.set_seed(seed); policy = base.Policy(spec, prepared, training)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=training['learning_rate'],
                                 weight_decay=training['weight_decay'], eps=1e-6)
    total = training['epochs']*training['batches']; update = 0; history = []
    best_score = float('inf'); best_state = None; selected_epoch = 0; seconds = 0.
    if path.exists():
        saved = base.m._load_training_checkpoint(path, torch.device('cpu'))
        if saved['signature'] != signature:
            raise ValueError(f'Incompatible checkpoint: {path}')
        policy.load_state_dict(saved['last_state']); optimizer.load_state_dict(saved['optimizer'])
        base.legacy.restore_rng(saved['rng']); update = saved['update']; history = saved['history']
        best_score = saved['best_score']; best_state = saved['best_state']
        selected_epoch = saved['selected_epoch']; seconds = saved['seconds']; del saved
    before = update; started = time.perf_counter()
    print(f'{spec["id"]} seed {seed}: {"REUSE" if update == total else "TRAIN/RESUME"} '
          f'{update:,}/{total:,} updates', flush=True)

    def checkpoint():
        elapsed = seconds+time.perf_counter()-started
        base.m._atomic_torch_save(dict(signature=signature, last_state=base.legacy.cpu_state(policy),
            best_state=best_state, optimizer=optimizer.state_dict(), rng=base.legacy.rng_state(),
            update=update, history=history, best_score=best_score, selected_epoch=selected_epoch,
            seconds=elapsed, completed=update == total), path)
        base.csv(directory/'history.csv', pd.DataFrame(history))
        data.write_json(directory/'progress.json', dict(id=spec['id'], seed=seed, updates=update,
            total_updates=total, completed=update == total, selected_epoch=selected_epoch,
            best_selection=best_score, seconds=elapsed))

    def observe():
        nonlocal best_score, best_state, selected_epoch
        rng = base.legacy.rng_state()
        try:
            tr = evaluate_loss(policy, prepared, training, weights, False)
            va = evaluate_loss(policy, prepared, training, None, True)
        finally:
            base.legacy.restore_rng(rng)
        epoch = update//training['batches']
        if va['unweighted'] < best_score:
            best_score = va['unweighted']; best_state = base.legacy.cpu_state(policy); selected_epoch = epoch
        history.append(dict(epoch=epoch, updates=update, learning_rate=optimizer.param_groups[0]['lr'],
            **{'train_'+k:v for k,v in tr.items()}, **{'val_'+k:v for k,v in va.items()}))
        print(f'  epoch {epoch}: fixed train/val={tr["unweighted"]:.6f}/{va["unweighted"]:.6f}; '
              f'weighted train={tr["objective"]:.6f}; selected={selected_epoch}', flush=True)

    if not history:
        observe(); checkpoint()
    try:
        while update < total:
            policy.train(); d = prepared['dataset']; pairs = d.training_pairs(seed, update, training['batch_size'])
            batch = d.batch(pairs, factual=True)
            batch['states'] += training['state_noise']*torch.randn_like(batch['states'])*batch['attention_mask'].unsqueeze(-1)
            weight = None if weights is None else torch.tensor([weights[i, t] for i, t in pairs])
            for group in optimizer.param_groups:
                group['lr'] = base.learning_rate(update, training)
            optimizer.zero_grad(set_to_none=True)
            weighted_loss(policy, batch, prepared, weight)['objective'].backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), training['gradient_clip'], error_if_nonfinite=True)
            optimizer.step(); update += 1
            if update % training['batches'] == 0 and (update//training['batches'] % training['validation_every'] == 0 or update == total):
                observe()
            if update % training['checkpoint_batches'] == 0 or update == total:
                checkpoint()
            if interrupt_after is not None and update >= interrupt_after:
                checkpoint(); raise InterruptedError('Synthetic V28 interruption')
    except KeyboardInterrupt:
        print('Interrupted. Restart/Run All with unchanged settings; only unsaved updates repeat.', flush=True)
        raise
    if before < total:
        checkpoint()
    data.write_json(directory/'summary.json', dict(signature=signature, completed=True,
        new_updates=update-before, updates=update, selected_epoch=selected_epoch,
        selected_hash=base.legacy.state_hash(best_state), seconds=seconds+time.perf_counter()-started))
    policy.load_state_dict(best_state)
    return policy.eval()


def load_new_policy(spec, seed, prepared, settings, weights, root=OUTPUT):
    path = base.run_directory(root, spec, seed)/'checkpoint.pt'
    saved = base.m._load_training_checkpoint(path, torch.device('cpu'))
    if saved['signature'] != fit_signature(spec, seed, prepared, settings, root, weights):
        raise ValueError('Checkpoint provenance mismatch.')
    if not saved['completed']:
        raise RuntimeError(f'Incomplete fit: {path}')
    policy = base.Policy(spec, prepared, settings['training'])
    policy.load_state_dict(saved['best_state'])
    return policy.eval()


def train_factorial(banks, weights, settings, root=OUTPUT):
    for spec in experiment_plan():
        for seed in settings['training']['seeds']:
            model = fit(spec, seed, banks[spec['bank']], settings,
                        weights[spec['bank']] if spec['weighted'] else None, root)
            del model; gc.collect()
    return status(settings, root)


def status(settings, root=OUTPUT):
    rows = []
    for spec in experiment_plan():
        for seed in settings['training']['seeds']:
            path = base.run_directory(root, spec, seed)/'progress.json'
            rows.append(data.read_json(path) if path.exists() else dict(id=spec['id'], seed=seed,
                updates=0, total_updates=settings['training']['epochs']*settings['training']['batches'],
                completed=False, seconds=0.))
    frame = pd.DataFrame(rows); frame['progress_pct'] = 100*frame.updates/frame.total_updates
    return frame
