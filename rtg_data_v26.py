"""V26 causal teachers, partition-safe episodes and train-fitted RTG encodings.

This module does not edit, relabel, or overwrite any historical experiment.
RTG is an offline outcome label, never an observable future market feature.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import masked_full_universe as m

LAMBDAS = [0.05, 0.2, 1.0, 5.0, 20.0]
GRID = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
FACTORS = ['ex_ante_expected_returns', 'ex_ante_idiosyncratic_variance',
           'ex_ante_factor_beta', 'ex_ante_factor_variance']


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def array_digest(*arrays):
    h = hashlib.sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        h.update(str((a.shape, str(a.dtype))).encode())
        h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def configuration():
    c = read_json(Path(__file__).with_name('v26_base_config.json'))
    c['train'].update(device='cpu', epochs=150, max_train_batches=64,
                      validation_every_epochs=4, validation_batch_size=16)
    c['model']['include_rtg_horizon'] = True
    c['model']['v23_mlp'] = False
    c['trajectories'].update(lambda_teacher_ensemble={'enabled': False},
        fixed_cash_weight_relabel=0.05, training_lambda_values=LAMBDAS,
        teacher_disk_cache_dir='data/processed/v26_legacy_teachers')
    return c


def default_settings():
    return dict(seeds=[42, 84, 126], epochs=150, batches=64, batch_size=12,
        threads=4, validation_every=4, validation_samples=960,
        train_log_samples=192, checkpoint_batches=32, teacher_iterations=60,
        teacher_noise=[0.0, 0.35, 0.70], behavior_seeds=[17, 29],
        teacher_signals=['factor', 'momentum', 'reversal', 'blend'],
        stock_cap=0.04, rebalance=21, context=30,
        train_cutoff='2020-09-30', validation_start='2021-01-04',
        validation_end='2021-12-31', development_start='2022-01-03',
        development_end='2024-12-31', bootstrap_resamples=500,
        return_effect_threshold=0.005, risk_effect_threshold=0.001,
        run_confirmation=True, extension_epochs=200, extend_finalists=True,
        auxiliary_weight=0.10, paired_weight=0.20, utility_weight=0.05)


def partition_bounds(dates, settings):
    dates = pd.DatetimeIndex(dates)
    # An action at t earns the NEXT session's return. Exclude the boundary
    # action so its outcome cannot reach into a later partition.
    fit = int(dates.searchsorted(pd.Timestamp(settings['train_cutoff']), side='right')) - 1
    vs = int(dates.searchsorted(pd.Timestamp(settings['validation_start'])))
    ve = int(dates.searchsorted(pd.Timestamp(settings['validation_end']), side='right')) - 1
    if not 2 <= fit < vs < ve <= len(dates):
        raise ValueError(f'Invalid chronological partitions: fit={fit}, validation={vs}:{ve}.')
    return fit, vs, ve


def episode_arrays(dates, length, boundaries=()):
    dates = pd.DatetimeIndex(dates); n = len(dates)
    starts = set(np.flatnonzero(np.r_[True, dates.year[1:] != dates.year[:-1]]).tolist())
    starts.update(int(x) for x in boundaries if 0 < x < n)
    base = sorted(starts | {n})
    if length != 'annual':
        base = sorted(set(base) | {j for a, b in zip(base[:-1], base[1:])
                                  for j in range(a, b, int(length))})
    begin = np.zeros(n, dtype=np.int64); end = begin.copy()
    for a, b in zip(base[:-1], base[1:]):
        begin[a:b] = a; end[a:b] = b
    return begin, end, end - np.arange(n)


def segmented_sum(rewards, starts, ends):
    out = np.empty_like(rewards, dtype=np.float32)
    for a in np.unique(starts):
        b = int(ends[a]); out[a:b] = np.cumsum(np.asarray(rewards[a:b], np.float64)[::-1])[::-1]
    return out


def market_signature(bundle):
    return digest([list(map(str, bundle['dates'])), bundle['permnos'],
        array_digest(bundle['states'], bundle['tradable_mask'], bundle['forward_returns'],
                     *[bundle[k] for k in FACTORS])])


def load_market(config):
    b = m.load_or_build_full_universe_bundle(config)
    b = m.append_cash_asset(b, config['data']['cash_asset'])
    b = m.attach_ex_ante_factor_estimates(b, config['trajectories']['ex_ante_estimator'])
    for k in ['states', 'returns', 'forward_returns', 'tradable_mask', *FACTORS]:
        if not np.isfinite(b[k]).all():
            raise ValueError(f'Nonfinite market field {k}; no synthetic fallback is allowed.')
    if str(b['permnos'][-1]) != 'CASH':
        raise ValueError('V26 requires the existing final CASH asset.')
    return b


def fixed_cash(actions, mask, cash=0.05):
    w = np.asarray(actions, np.float32).copy() * mask
    w[:, -1] = 0
    total = w.sum(-1, keepdims=True)
    fallback = mask.copy(); fallback[:, -1] = 0
    if np.any(fallback.sum(-1) == 0):
        raise ValueError('No risky assets available for the fixed cash allocation.')
    fallback /= fallback.sum(-1, keepdims=True)
    w = (1-cash) * np.where(total > 1e-10, w / np.maximum(total, 1e-10), fallback)
    w[:, -1] = cash
    return w


def causal_forecasts(bundle, family, noise, seed):
    mu = bundle['ex_ante_expected_returns'].copy()
    mask = bundle['tradable_mask'][:, :-1]
    r = pd.DataFrame(np.where(mask > 0, bundle['returns'][:, :-1], np.nan))
    mom = r.rolling(20, min_periods=10).mean().fillna(0).to_numpy() * 252
    signal = {'factor': mu[:, :-1], 'momentum': mom, 'reversal': -mom,
              'blend': 0.5 * (mu[:, :-1] + mom)}[family]
    # Normalize contemporaneously across available stocks, not over future dates.
    z = np.stack([m._cross_sectional_standardize(row, available)
                  for row, available in zip(signal, mask)])
    rng = np.random.default_rng(seed)
    perturbation = rng.normal(size=z.shape)
    mu[:, :-1] = np.clip(0.06 + 0.08 * (z + noise * perturbation), -0.25, 0.50)
    return mu.astype(np.float32)


def controlled_actions(bundle, forecast, lam, settings, seed):
    mask = bundle['tradable_mask']; n, assets = mask.shape
    out = np.empty((n, assets), np.float32)
    rng = np.random.default_rng(seed)
    current = np.zeros(assets, np.float32)
    for t in range(n):
        active = mask[t, :-1] > 0.5
        # Fixed cash implies risky weights x sum to one; w_risky=.95*x.
        cap = max(settings['stock_cap']/0.95, 1/max(int(active.sum()), 1))
        caps = np.where(active, cap, 0.0)
        if t % settings['rebalance'] == 0 or np.any(current[:-1][~active] > 0):
            initial = active / max(active.sum(), 1)
            x = m._solve_factor_utility_portfolio(forecast[t, :-1],
                bundle['ex_ante_idiosyncratic_variance'][t, :-1],
                bundle['ex_ante_factor_beta'][t, :-1],
                float(np.asarray(bundle['ex_ante_factor_variance'][t]).reshape(-1)[0]),
                6*lam*0.95, caps, initial, settings['teacher_iterations'], 1e-6)
            # Small feasible behavior noise also distinguishes zero-forecast-noise seeds.
            exploratory = m._project_capped_simplex(rng.uniform(0, 1, assets-1)*active, caps)
            x = 0.98*x + 0.02*exploratory
            current[:-1] = 0.95*x; current[-1] = 0.05
        out[t] = current
    return out


def teacher_bank(bundle, config, settings, family, root):
    signature = digest([market_signature(bundle), family,
        {k: settings[k] for k in ['teacher_iterations', 'teacher_noise', 'behavior_seeds',
                                  'teacher_signals', 'stock_cap', 'rebalance']},
        config['trajectories']['factor_utility_base_variants'],
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()])
    directory = Path(root)/'cache'/signature; directory.mkdir(parents=True, exist_ok=True)
    catalog = []
    if family == 'controlled':
        for signal in settings['teacher_signals']:
            for noise in settings['teacher_noise']:
                for seed in settings['behavior_seeds']:
                    for lam in LAMBDAS:
                        catalog.append(dict(signal=signal, noise=noise, behavior_seed=seed,
                                            risk_aversion=lam))
    elif family == 'legacy':
        for variant in config['trajectories']['factor_utility_base_variants']:
            for lam in LAMBDAS:
                catalog.append(dict(variant, risk_aversion=lam))
    else:
        raise ValueError(f'Unknown teacher family {family}')
    teachers = []; forecasts = {}
    for i, variant in enumerate(catalog):
        key = digest(variant); path = directory/f'{key}.npy'
        if not path.exists():
            print(f'Teachers {family}: {i+1}/{len(catalog)}', flush=True)
            if family == 'controlled':
                fkey = (variant['signal'], variant['noise'], variant['behavior_seed'])
                if fkey not in forecasts:
                    forecasts.clear()
                    forecasts[fkey] = causal_forecasts(bundle, *fkey)
                actions = controlled_actions(bundle, forecasts[fkey], variant['risk_aversion'],
                                             settings, variant['behavior_seed'])
            else:
                actions = m._single_factor_utility_frontier_weights(
                    dict(variant, risk_scale=6, optimizer_iterations=settings['teacher_iterations']), bundle)
                actions = fixed_cash(actions, bundle['tradable_mask'])
            temp = path.with_suffix('.tmp')
            with temp.open('wb') as stream:
                np.save(stream, actions.astype(np.float32), allow_pickle=False)
            temp.replace(path)
        actions = np.load(path, mmap_mode='r', allow_pickle=False)
        teachers.append(dict(id=key, strategy_name=family, variant=variant,
            trajectory_lambda=variant['risk_aversion'], actions=actions,
            rewards=np.sum(actions*bundle['forward_returns'], axis=-1).astype(np.float32)))
    write_json(directory/'complete.json', dict(signature=signature, catalog=catalog))
    return teachers


def market_features(bundle):
    mask = bundle['tradable_mask'][:, :-1]; count = np.maximum(mask.sum(-1), 1)
    mean = lambda a: (a[:, :-1]*mask).sum(-1)/count
    return np.column_stack([np.ones(len(mask)), mean(bundle['returns']),
        mean(bundle['ex_ante_expected_returns']),
        mean(bundle['ex_ante_idiosyncratic_variance']),
        np.asarray(bundle['ex_ante_factor_variance']).reshape(-1), count/500]).astype(np.float64)


def ridge_fit(x, y):
    scale = np.maximum(x.std(0), 1e-4); scale[0] = 1
    mean = x.mean(0); mean[0] = 0
    z = (x-mean)/scale
    penalty = np.eye(x.shape[1])*10; penalty[0, 0] = 1e-6
    return mean, scale, np.linalg.solve(z.T@z+penalty, z.T@y)


def ridge_predict(fit, x):
    mean, scale, coef = fit
    return ((x-mean)/scale)@coef


def crossfit_predictions(x, y, dates, outcome_end, fit_stop, fallback):
    """Expanding-year fits only use labels whose entire outcome has already matured."""
    dates = pd.DatetimeIndex(dates)
    result = np.array(fallback, dtype=float, copy=True)
    for year in sorted(set(dates.year)):
        at = np.flatnonzero(dates.year == year)
        eligible = (outcome_end <= at[0]) & (np.arange(len(dates)) < fit_stop)
        if eligible.sum() >= max(24, x.shape[1]*2):
            result[at] = ridge_predict(ridge_fit(x[eligible], y[eligible]), x[at])
    eligible = np.arange(len(dates)) < fit_stop
    fit = ridge_fit(x[eligible], y[eligible])
    result[fit_stop:] = ridge_predict(fit, x[fit_stop:])
    return result, fit


@dataclass
class RTGCodec:
    mode: str
    horizons: np.ndarray
    features: np.ndarray
    tables: dict
    residual_fits: dict
    residual_offsets: dict
    mean: float = 0.0
    std: float = 1.0

    def nearest(self, lam):
        return min(self.tables, key=lambda k: abs(np.log(k)-np.log(lam)))

    def pool(self, lam, horizon):
        key = (self.nearest(lam), int(horizon))
        if not hasattr(self, '_pool_cache'): self._pool_cache = {}
        if key in self._pool_cache: return self._pool_cache[key]
        table = self.tables[key[0]]
        distance = np.abs(table[:, 0]-horizon)
        selected = distance <= max(5, 0.15*horizon)
        if selected.sum() < 12:
            selected = distance <= np.sort(distance)[min(len(distance)-1, 63)]
        self._pool_cache[key] = np.sort(table[selected, 1])
        return self._pool_cache[key]

    def encode(self, raw, steps, lam):
        raw, steps = np.broadcast_arrays(np.asarray(raw, float), np.asarray(steps, int))
        h = self.horizons[steps]
        if self.mode == 'average':
            return raw/np.maximum(h, 1)
        if self.mode == 'percentile':
            out = np.empty(raw.shape)
            for horizon in np.unique(h):
                pool = self.pool(lam, horizon); selected = h == horizon
                out[selected] = np.searchsorted(pool, raw[selected], side='right')/len(pool)
            return out
        if self.mode == 'residual':
            return raw-self.residual_offsets[self.nearest(lam)][steps]
        return raw

    def target(self, lam, horizon, quantile, common=False):
        pool = self.pool(lam, horizon)
        if common:
            bounds = [(np.quantile(self.pool(x, horizon), .1),
                       np.quantile(self.pool(x, horizon), .9)) for x in self.tables]
            low, high = max(x[0] for x in bounds), min(x[1] for x in bounds)
            if low > high:
                return np.nan
            return float(low + quantile*(high-low))
        return float(np.quantile(pool, quantile))


def labels_and_codec(bundle, teachers, settings, options):
    dates = pd.DatetimeIndex(bundle['dates']); fit, vs, ve = partition_bounds(dates, settings)
    ds = int(dates.searchsorted(pd.Timestamp(settings['development_start'])))
    de = int(dates.searchsorted(pd.Timestamp(settings['development_end']), side='right'))-1
    starts, ends, horizon = episode_arrays(dates, options['horizon'], [fit, vs, ve, ds, de])
    eq = fixed_cash(bundle['tradable_mask'], bundle['tradable_mask'])
    benchmark = np.sum(eq*bundle['forward_returns'], axis=-1)
    features = market_features(bundle); mode = options['rtg']
    items = []
    for teacher in teachers:
        t = dict(teacher); lam = t['trajectory_lambda']; w = t['actions']
        reward = np.asarray(t['rewards'])
        q = np.sum(w*bundle['ex_ante_expected_returns'], axis=-1)
        variance = np.sum(w*w*bundle['ex_ante_idiosyncratic_variance'], axis=-1)
        variance += np.asarray(bundle['ex_ante_factor_variance']).reshape(-1)*np.sum(
            w*bundle['ex_ante_factor_beta'], axis=-1)**2
        if mode == 'log':
            if np.any(reward <= -1): raise ValueError('Log return requires positive portfolio wealth.')
            r = np.log1p(reward)
        elif mode == 'excess': r = reward-benchmark
        elif mode == 'utility': r = reward-6*lam*variance/252
        else: r = reward
        raw = segmented_sum(r, starts, ends)
        if mode == 'expected':
            x = np.column_stack([features, q, variance, np.sum(w*w, axis=-1)])
            rates, _ = crossfit_predictions(x, raw/horizon, dates, ends, fit, q/252)
            # Estimated return commands are not realized cumulative reward labels.
            raw = (np.clip(rates, -.01, .01)*horizon).astype(np.float32)
        t.update(raw_rtg=raw, goal_rewards=np.asarray(r, np.float32),
                 lambdas=np.full(len(dates), lam, np.float32), risk_proxy=np.minimum(reward, 0)**2)
        items.append(t)
    tables = {}; offsets = {}; fits = {}
    for lam in sorted({t['trajectory_lambda'] for t in items}):
        members = [t for t in items if t['trajectory_lambda'] == lam]
        tables[lam] = np.concatenate([np.column_stack([horizon[:fit], t['raw_rtg'][:fit]]) for t in members])
        if mode == 'residual':
            y = np.stack([t['raw_rtg'] for t in members]).mean(0)
            x = np.column_stack([features, horizon/252, horizon[:, None]*features[:, 1:]/252])
            offsets[lam], fits[lam] = crossfit_predictions(x, y, dates, ends, fit, np.zeros(len(dates)))
    # A no-lambda baseline must not receive lambda through a conditional encoder.
    if options.get('kind') == 'standard':
        pooled = np.concatenate(list(tables.values()))
        tables = {lam: pooled for lam in tables}
        if mode == 'residual':
            y = np.stack([t['raw_rtg'] for t in items]).mean(0)
            pooled_offset, pooled_fit = crossfit_predictions(x, y, dates, ends, fit, np.zeros(len(dates)))
            offsets = {lam: pooled_offset for lam in tables}
            fits = {lam: pooled_fit for lam in tables}
    codec = RTGCodec(mode, horizon, features, tables, fits, offsets)
    for t in items:
        t['returns_to_go'] = codec.encode(t['raw_rtg'], np.arange(len(dates)), t['trajectory_lambda']).astype(np.float32)
    values = np.concatenate([t['returns_to_go'][:fit] for t in items])
    codec.mean, codec.std = float(values.mean()), max(float(values.std()), 1e-6)
    states = np.column_stack([bundle['states'], np.repeat((horizon/252)[:, None], len(bundle['permnos']), axis=1)]).astype(np.float32)
    return items, codec, states, starts, ends


class RTGDataset(m.MaskedTrajectoryDataset):
    def __init__(self, bundle, teachers, states, codec, starts, ends, settings, options):
        fit, vs, ve = partition_bounds(bundle['dates'], settings)
        super().__init__(states, bundle['forward_returns'], bundle['tradable_mask'],
            bundle['dates'], teachers, settings['context'], 2, normalizer_fit_length=fit,
            **{k: bundle[k] for k in FACTORS})
        self.starts, self.ends, self.codec = starts, ends, codec
        self.fit_stop, self.val_start, self.val_stop = fit, vs, ve
        self.settings, self.options = settings, options
        self.normalizer.rtg_mean = np.array([codec.mean], np.float32)
        self.normalizer.rtg_std = np.array([codec.std], np.float32)
        self.train_ends = np.arange(0, fit, 2)
        self.val_ends = np.arange(vs, ve, 2)
        self.raw_mean = float(np.concatenate([t['raw_rtg'][:fit] for t in teachers]).mean())
        self.raw_std = max(float(np.concatenate([t['raw_rtg'][:fit] for t in teachers]).std()), 1e-6)
        self.by_lambda = {lam: [i for i,t in enumerate(teachers) if t['trajectory_lambda'] == lam]
                          for lam in codec.tables}
        self.corrupted = None
        if options.get('shuffle', False):
            self.corrupted = [t['returns_to_go'].copy() for t in teachers]
            rng = np.random.default_rng(options.get('corruption_seed', 90210))
            for indices in self.by_lambda.values():
                for a in np.unique(starts[:fit]):
                    b = min(int(ends[a]), fit)
                    perm = rng.permutation(indices)
                    for target, source in zip(indices, perm):
                        self.corrupted[target][a:b] = teachers[source]['returns_to_go'][a:b]
        self.utility_scale = max(float(np.std(bundle['ex_ante_expected_returns'][:fit])), .01)

    def sample(self, teacher, step, factual=False, paired=False):
        # Use the shared parent's tested tensor construction, then remove tokens
        # from before this goal episode. No context can contain a later partition.
        original = self.samples
        self.samples = [(int(teacher), int(step))]
        try: result = super().__getitem__(0)
        finally: self.samples = original
        begin = max(int(self.starts[step]), step-self.context_length+1)
        valid = step-begin+1; pad = self.context_length-valid
        for key, value in result.items():
            if value.ndim and value.shape[0] == self.context_length:
                value[:pad] = 0
        result['timesteps'][pad:] = torch.arange(begin-self.starts[step], step-self.starts[step]+1)
        result['prev_actions'][pad] = 0 if begin == self.starts[step] else result['prev_actions'][pad]
        if self.corrupted is not None and not factual and step < self.fit_stop:
            values = (self.corrupted[teacher][begin:step+1]-self.codec.mean)/self.codec.std
            result['returns_to_go'][pad:, 0] = torch.as_tensor(values)
        raw = self.trajectories[teacher]['raw_rtg'][begin:step+1]
        result['auxiliary_target'] = torch.zeros(self.context_length, 1)
        result['auxiliary_target'][pad:, 0] = torch.as_tensor((raw-self.raw_mean)/self.raw_std)
        if paired:
            members = self.by_lambda[self.trajectories[teacher]['trajectory_lambda']]
            # Pick an informative factual goal contrast, identically for factual
            # and corrupted controls. This is an offline label selection only.
            partner = max(members, key=lambda i: abs(float(self.trajectories[i]['raw_rtg'][step])-
                                                    float(self.trajectories[teacher]['raw_rtg'][step])))
            other = self.sample(partner, step, factual=factual)
            result['pair_rtg'] = other['returns_to_go']
            result['pair_actions'] = other['actions']
        return result

    def batch(self, pairs, factual=False, paired=False):
        samples = [self.sample(int(t), int(s), factual=factual, paired=paired) for t,s in pairs]
        return {k: torch.stack([x[k] for x in samples]) for k in samples[0]}

    def training_pairs(self, seed, update, batch_size):
        rng = np.random.default_rng([seed, update, 2601])
        groups = list(self.by_lambda)
        pairs = []
        for _ in range(batch_size):
            lam = groups[rng.integers(len(groups))]
            teacher = rng.choice(self.by_lambda[lam]); step = rng.choice(self.train_ends)
            pairs.append((teacher, step))
        return pairs

    def evaluation_pairs(self, validation=True, count=960):
        ends = self.val_ends if validation else self.train_ends
        per_teacher = max(1, count//len(self.trajectories))
        chosen = ends[np.linspace(0, len(ends)-1, min(per_teacher, len(ends)), dtype=int)]
        return [(t, int(s)) for t in range(len(self.trajectories)) for s in chosen]


def prepare(bundle, teachers, settings, options):
    items, codec, states, starts, ends = labels_and_codec(bundle, teachers, settings, options)
    d = RTGDataset(bundle, items, states, codec, starts, ends, settings, options)
    signature = digest([market_signature(bundle), settings, options,
        [array_digest(t['actions'], t['raw_rtg'], t['returns_to_go']) for t in items]])
    return dict(bundle=bundle, dataset=d, codec=codec, teachers=items, signature=signature)


def data_audit(prepared):
    d = prepared['dataset']; b = prepared['bundle']; rows = []
    for t in prepared['teachers']:
        w = np.asarray(t['actions']); lam = t['trajectory_lambda']
        if np.max(np.abs(w.sum(-1)-1)) > 1e-5 or np.any(w < -1e-7):
            raise ValueError('Invalid teacher simplex.')
        if np.max(np.abs(w*(1-b['tradable_mask']))) > 1e-7:
            raise ValueError('Teacher used a nontradable stock.')
        if not np.allclose(t['rewards'], np.sum(w*b['forward_returns'], -1), atol=1e-7):
            raise ValueError('Teacher reward reconstruction failed.')
        if np.any(d.ends[:d.fit_stop] > d.fit_stop):
            raise ValueError('A training RTG reaches beyond the training partition.')
        rows.append(dict(teacher=t['id'], lambda_value=lam,
            action_hash=array_digest(w[:d.fit_stop]), rtg_std=float(t['raw_rtg'][:d.fit_stop].std()),
            training_steps=d.fit_stop, validation_steps=d.val_stop-d.val_start,
            mean_max_weight=float(w[:d.fit_stop].max(-1).mean())))
    return pd.DataFrame(rows)


def support_audit(prepared):
    d = prepared['dataset']; rows = []
    for lam, indices in d.by_lambda.items():
        values = np.stack([d.trajectories[i]['raw_rtg'][:d.fit_stop] for i in indices])
        sample = d.train_ends[::max(1, len(d.train_ends)//100)]
        actions = np.stack([d.trajectories[i]['actions'][sample] for i in indices])
        rows.append(dict(lambda_value=lam, teachers=len(indices),
            mean_same_date_rtg_std=float(values.std(0).mean()),
            mean_same_date_action_l1=float(np.abs(actions-actions.mean(0)).sum(-1).mean()),
            unique_training_actions=len({array_digest(d.trajectories[i]['actions'][:d.fit_stop]) for i in indices})))
    return pd.DataFrame(rows)
