"""V18-anchored mechanism experiments. Performance never gates the run queue."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

import masked_full_universe as m
import lambda_mechanism_v19 as v19
from metrics import compute_performance_metrics, compute_policy_diagnostics
from utils import resolve_device, set_seed


SCHEMA = 1
OUTPUT = Path('data/outputs/lambda_mechanism_v23')
REFERENCE = Path('data/outputs/heldout_frontier_v18/A2_large_token_film_rtg')
TRAIN_LAMBDAS = [0.05, 0.2, 1.0, 5.0, 20.0]
OLD_LAMBDAS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
DENSE_LAMBDAS = sorted({round(x, 12) for x in OLD_LAMBDAS + np.geomspace(0.05, 20, 25).tolist()})
SEEDS = [42, 84]
EPOCHS = 150
BATCHES = 64
DEFAULT_TARGET = 0.0529782644473016
PERIODS = {
    'validation_2021': ('2021-01-04', '2021-12-31'),
    'development_2022_2024': ('2022-01-03', '2024-12-31'),
}
ROLLING_PERIODS = {
    'validation_2019': ('2019-01-02', '2019-12-31'),
    'development_2020_2021': ('2020-01-02', '2021-12-31'),
}


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


def _csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.csv.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def reference_config() -> dict:
    return json.loads((REFERENCE / 'config.json').read_text())


def _base_config() -> dict:
    c = reference_config()
    c['study'].update(output_dir=str(OUTPUT), save_checkpoints=True,
                      resume_checkpoints=True, checkpoint_every_epochs=1)
    c['train'].update(epochs=EPOCHS, max_train_batches=BATCHES, batch_size=12,
                      validation_max_batches=64, validation_every_epochs=4,
                      progress_every_epochs=4)
    # Full budgets make the ablations comparable. Selection still restores the
    # lowest validation score; later deteriorating epochs are never selected.
    c['train']['early_stopping']['enabled'] = False
    c['train']['fixed_objective_log'].update(every_epochs=4, max_train_batches=16)
    c['train']['on_the_fly_test'] = {'enabled': False, 'include_epoch_zero': False}
    c['model']['condition_on_previous_action'] = False
    c['backtest']['benchmark_strategies'] = []
    return c


def experiment_plan() -> list[dict]:
    """Every entry is scheduled unconditionally; parents define paired contrasts."""
    base = _base_config()
    sparse = deepcopy(base)
    sparse['trajectories']['training_lambda_values'] = TRAIN_LAMBDAS
    variants = deepcopy(sparse)
    variants['trajectories'].update(
        lambda_teacher_ensemble={'enabled': False},
        teacher_disk_cache_dir='data/processed/v21_variant_teacher_cache',
        fixed_cash_weight_relabel=0.05,
    )
    # Same causal teachers, with additional feasible blends. Blend level is not
    # declared to be return quality: realized RTG is recomputed and audited.
    quality = deepcopy(sparse)
    quality['trajectories']['v23_equal_weight_blends'] = [0.0, 0.25, 0.5, 0.75]
    specs = []

    def add(name, group, parent, question, source, seeds=SEEDS, kind='lambda', **changes):
        c = deepcopy(source)
        for dotted, value in changes.items():
            cursor = c
            parts = dotted.split('.')
            for part in parts[:-1]:
                cursor = cursor.setdefault(part, {})
            cursor[parts[-1]] = value
        c['study']['run_name'] = name
        specs.append(dict(id=name, group=group, parent=parent, question=question,
                          config=c, seeds=list(seeds), model_type=kind))

    exact = reference_config()
    add('A0_exact_v18_replication', 'anchor', 'frozen_v18',
        'Can training from the saved V18 configuration reproduce its seed-42 result?',
        exact, seeds=[42])
    add('A1_long_consensus', 'anchor', 'A0_exact_v18_replication',
        'What does a larger update budget do to the original teacher consensus?',
        base, seeds=[42, 84, 126])
    add('A2_sparse_consensus', 'anchor', 'A1_long_consensus',
        'Does sparse lambda training preserve control and interpolate?', sparse)
    for name, mode in [('L1_shuffled_lambda', 'within_state_shuffle'), ('L2_constant_lambda', 'constant'),
                       ('L3_reversed_lambda', 'reverse')]:
        add(name, 'lambda', 'A2_sparse_consensus',
            f'What does {mode} lambda labeling change?', sparse,
            **{'trajectories.lambda_label_ablation': mode,
               'trajectories.lambda_label_ablation_seed': 90210})
    add('L4_shuffled_with_regularizer', 'lambda', 'L1_shuffled_lambda',
        'Can an ordering penalty create control despite scrambled labels?', sparse,
        **{'trajectories.lambda_label_ablation': 'within_state_shuffle',
           'trajectories.lambda_label_ablation_seed': 90210,
           'train.lambda_control.enabled': True,
           'train.lambda_control.cash_order_weight': 0.0,
           'train.lambda_control.min_cash_increase': 0.0})
    add('L5_token_only', 'interface', 'A2_sparse_consensus',
        'Is the FiLM modulation necessary?', sparse, seeds=[42],
        **{'model.lambda_conditioning': 'token'})
    add('L6_rtg_lambda_concat', 'interface', 'A2_sparse_consensus',
        'Does control survive a joint RTG/lambda embedding?', sparse, seeds=[42],
        **{'model.lambda_conditioning': 'return_concat'})
    add('R0_consensus_no_rtg', 'rtg', 'A2_sparse_consensus',
        'Does the original consensus frontier need RTG?', sparse,
        **{'model.condition_on_rtg': False, 'train.rtg_dropout_probability': 0.0})
    add('R1_separate_variants', 'teachers', 'A2_sparse_consensus',
        'Do separate cap/rebalance teachers improve independent RTG support?', variants)
    add('R2_blend_support', 'teachers', 'A2_sparse_consensus',
        'Does feasible blend diversity make RTG useful at fixed lambda?', quality)
    add('R3_blend_no_rtg', 'rtg', 'R2_blend_support',
        'Does RTG help on the same diverse teacher actions?', quality,
        **{'model.condition_on_rtg': False, 'train.rtg_dropout_probability': 0.0})
    add('R4_blend_shuffled_rtg', 'rtg', 'R2_blend_support',
        'Does correct within-lambda RTG alignment matter?', quality,
        **{'trajectories.rtg_label_ablation': 'within_state_lambda_shuffle'})
    add('R5_blend_constant_rtg', 'rtg', 'R2_blend_support',
        'Does an uninformative RTG token behave like no RTG?', quality,
        **{'trajectories.rtg_label_ablation': 'constant'})
    for name, scale in [('R6_rtg_scale_half', 0.5), ('R7_rtg_scale_double', 2.0)]:
        add(name, 'rtg_parameters', 'R2_blend_support',
            f'Does RTG input scale {scale:g} change learning and control?', quality,
            seeds=[42], **{'model.rtg_input_scale': scale})
    add('R8_rtg_no_dropout', 'rtg_parameters', 'R2_blend_support',
        'Does removing RTG dropout strengthen useful conditioning?', quality, seeds=[42],
        **{'train.rtg_dropout_probability': 0.0})
    add('R9_horizon_feature', 'rtg_parameters', 'R2_blend_support',
        'Does observing time remaining in the annual RTG segment help?', quality,
        **{'model.include_rtg_horizon': True})
    add('R10_previous_actions', 'history', 'R2_blend_support',
        'Does teacher action history displace lambda or RTG information?', quality,
        **{'model.condition_on_previous_action': True})
    add('C1_standard_dt', 'architecture', 'R2_blend_support',
        'Can standard DT use RTG without lambda?', quality, kind='standard')
    add('C2_state_only_mlp', 'architecture', 'C1_standard_dt',
        'What can a state-only nonsequential policy explain?', quality, seeds=[42], kind='standard',
        **{'model.v23_mlp': True, 'model.condition_on_rtg': False,
           'train.rtg_dropout_probability': 0.0})
    add('C3_lambda_rtg_mlp', 'architecture', 'R2_blend_support',
        'Does a conditional MLP match the transformer?', quality,
        **{'model.v23_mlp': True})
    add('I1_random_lambda_initialization', 'initialization', 'A2_sparse_consensus',
        'Does zero versus random lambda initialization explain seed instability?', sparse,
        seeds=[42], **{'model.zero_init_lambda_conditioning': False})
    rolling = deepcopy(sparse)
    rolling['split'].update(train_end_date='2019-12-31', test_start_date='2020-01-02')
    rolling['train']['validation_years'] = [2019]
    rolling['data']['asset_subset_selection_end_date'] = '2018-09-30'
    ends = [f'{year}-12-31' for year in range(2012, 2020)]
    rolling['trajectories'].update(rtg_segment_end_dates=ends, rtg_resegment_end_dates=ends)
    add('F1_earlier_fold', 'rolling', 'A2_sparse_consensus',
        'Does lambda control transfer across a different chronological fold?', rolling)
    rolling_quality = deepcopy(rolling)
    rolling_quality['trajectories']['v23_equal_weight_blends'] = [0.0, 0.25, 0.5, 0.75]
    add('F2_earlier_fold_rtg', 'rolling', 'R2_blend_support',
        'Does RTG evidence transfer across a different chronological fold?', rolling_quality)
    return specs


def plan_table(plan: list[dict] | None = None) -> pd.DataFrame:
    rows = []
    for s in experiment_plan() if plan is None else plan:
        c = s['config']; t = c['train']
        rows.append(dict(study=s['id'], parent=s['parent'], group=s['group'],
                         seeds=','.join(map(str, s['seeds'])), fits=len(s['seeds']),
                         epochs=t['epochs'], updates_per_fit=t['epochs'] * t['max_train_batches'],
                         batch_size=t['batch_size'], previous_actions=c['model']['condition_on_previous_action'],
                         question=s['question']))
    return pd.DataFrame(rows)


def _family(c: dict) -> str:
    if c['trajectories'].get('v23_equal_weight_blends'):
        return 'consensus_blends'
    return 'consensus' if c['trajectories']['lambda_teacher_ensemble']['enabled'] else 'separate_variants'


def shuffle_at_each_date(trajectories: list[dict], key: str, seed: int,
                         within_lambda: bool = False) -> None:
    """Preserve datewise marginals, not one invertible teacher/label mapping."""
    rng = np.random.default_rng(seed)
    groups = {}
    for index, trajectory in enumerate(trajectories):
        group = m._teacher_lambda_value(trajectory) if within_lambda else 0
        groups.setdefault(group, []).append(index)
    for indices in groups.values():
        if len(indices) < 2:
            raise ValueError('Datewise shuffling requires multiple teachers per group.')
        source = np.stack([trajectories[i][key] for i in indices])
        shuffled = np.take_along_axis(source, rng.random(source.shape).argsort(axis=0), axis=0)
        for index, values in zip(indices, shuffled):
            trajectories[index][key] = values.copy()
            if key == 'lambdas':
                trajectories[index]['trajectory_lambda'] = np.nan


def prepare_data(config: dict) -> dict:
    """Keep factual normalization fixed across label corruption experiments."""
    c = deepcopy(config)
    tc = c['trajectories']
    blends = tc.pop('v23_equal_weight_blends', None)
    lambda_mode = tc.pop('lambda_label_ablation', 'none')
    rtg_mode = tc.pop('rtg_label_ablation', 'none')
    p = m.prepare_masked_full_universe_data(c)
    original = p['dataset']
    trajectories = [dict(t) for t in p['trajectories']]
    b = dict(p['train_bundle']); full = dict(p['full_bundle'])
    if blends:
        risky = b['tradable_mask'].copy(); risky[:, -1] = 0
        equal = 0.95 * risky / np.maximum(risky.sum(axis=1, keepdims=True), 1)
        equal[:, -1] = 0.05
        expanded = []
        for trajectory in trajectories:
            for blend in blends:
                t = dict(trajectory)
                t['id'] = f"{trajectory['id']}_blend_{blend:g}"
                t['variant'] = {**trajectory['variant'], 'equal_weight_blend': float(blend)}
                actions = ((1 - blend) * trajectory['actions'].astype(np.float32) + blend * equal)
                actions *= b['tradable_mask']; actions /= actions.sum(axis=1, keepdims=True)
                t['actions'] = actions.astype(np.float32)
                t['rewards'] = np.sum(actions * b['forward_returns'], axis=1).astype(np.float32)
                t['risk_proxy'] = np.minimum(t['rewards'], 0) ** 2
                t['returns_to_go'] = m._segmented_returns_to_go(
                    t['rewards'], pd.DatetimeIndex(b['dates']), tc.get('rtg_resegment_end_dates'))
                expanded.append(t)
        trajectories = expanded
    if config['model'].get('include_rtg_horizon', False):
        for bundle in [b, full]:
            dates = pd.DatetimeIndex(bundle['dates'])
            year_end = pd.to_datetime(dates.year.astype(str) + '-12-31')
            clock = ((year_end - dates).days.to_numpy() / 366).astype(np.float32)
            block = np.repeat(clock[:, None], len(bundle['permnos']), axis=1)
            bundle['states'] = np.column_stack([bundle['states'], block])
            bundle['feature_blocks'] = [*bundle['feature_blocks'], 'annual_rtg_horizon']

    def dataset(items, normalizer=None):
        return m.MaskedTrajectoryDataset(
            states=b['states'], forward_returns=b['forward_returns'],
            action_masks=b['tradable_mask'], dates=b['dates'], trajectories=items,
            context_length=int(c['model']['context_length']),
            sample_stride=int(c['dataset']['sample_stride']), normalizer=normalizer,
            normalizer_fit_length=original.normalizer_fit_length,
            ex_ante_expected_returns=b.get('ex_ante_expected_returns'),
            ex_ante_idiosyncratic_variance=b.get('ex_ante_idiosyncratic_variance'),
            ex_ante_factor_beta=b.get('ex_ante_factor_beta'),
            ex_ante_factor_variance=b.get('ex_ante_factor_variance'))

    factual = dataset([dict(t) for t in trajectories])
    normalizer = factual.normalizer
    # Training targets for evaluation come only from annual starts in the
    # gradient-training partition, before any corruption intervention.
    fit_length = original.normalizer_fit_length
    dates = pd.DatetimeIndex(b['dates'])
    starts = np.flatnonzero(np.r_[True, dates.year[1:] != dates.year[:-1]])
    starts = starts[starts < fit_length]
    rtgs = np.concatenate([t['returns_to_go'][starts] for t in trajectories])
    rtg_targets = sorted(set(np.quantile(rtgs, [0.05, .2, .35, .5, .65, .8, .95]).tolist()))
    support_rows = []
    for lam in sorted({m._teacher_lambda_value(t) for t in trajectories}):
        members = [t for t in trajectories if np.isclose(m._teacher_lambda_value(t), lam)]
        values = np.stack([t['returns_to_go'][:fit_length] for t in members])
        annual_values = np.concatenate([t['returns_to_go'][starts] for t in members])
        support_rows.append(dict(lambda_value=lam, trajectories=len(members),
                                 within_state_rtg_std=float(values.std(axis=0).mean()),
                                 annual_start_min=float(annual_values.min()),
                                 annual_start_max=float(annual_values.max()),
                                 annual_start_q05=float(np.quantile(annual_values,.05)),
                                 annual_start_q95=float(np.quantile(annual_values,.95)),
                                 rtg_q05=float(np.quantile(values, .05)),
                                 rtg_q95=float(np.quantile(values, .95))))
    if lambda_mode == 'within_state_shuffle':
        shuffle_at_each_date(trajectories, 'lambdas', int(tc.get('lambda_label_ablation_seed', 90210)))
    else:
        m.apply_lambda_label_ablation(trajectories, lambda_mode,
            seed=int(tc.get('lambda_label_ablation_seed', 90210)), constant_value=1.0)
    if rtg_mode == 'within_state_lambda_shuffle':
        shuffle_at_each_date(trajectories, 'returns_to_go',
                            int(tc.get('rtg_label_ablation_seed', 90210)), within_lambda=True)
    else:
        m.apply_rtg_label_ablation(trajectories, rtg_mode,
            seed=int(tc.get('rtg_label_ablation_seed', 90210)),
            constant_value=float(np.asarray(normalizer.rtg_mean).reshape(-1)[0]))
    p.update(full_bundle=full, train_bundle=b, trajectories=trajectories,
             dataset=dataset(trajectories, normalizer), sampling_dataset=factual, rtg_targets=rtg_targets,
             rtg_support=pd.DataFrame(support_rows))
    return p


class ScaledLambdaDT(m.AssetLevelMaskedLambdaDecisionTransformer):
    def _conditioned_returns(self, returns_to_go):
        return super()._conditioned_returns(returns_to_go) * self.rtg_input_scale


class ScaledStandardDT(m.AssetLevelMaskedDecisionTransformer):
    def _conditioned_returns(self, returns_to_go):
        return super()._conditioned_returns(returns_to_go) * self.rtg_input_scale


class AssetRvS(m.AssetLevelMaskedDecisionTransformer):
    """Per-date conditional asset scorer: no attention or temporal model."""
    accepts_raw_lambdas = True

    def __init__(self, state_dim, action_dim, config, use_lambda):
        super().__init__(state_dim, action_dim, config)
        for name in ['transformer', 'return_embed', 'time_embed', 'modality_embed', 'embed_ln']:
            delattr(self, name)
        self.use_lambda = use_lambda
        self.rtg_input_scale = float(config.get('rtg_input_scale', 1))
        self.context_mlp = nn.Sequential(nn.Linear(self.hidden_size + 2, self.hidden_size),
            nn.GELU(), nn.Dropout(float(config['dropout'])),
            nn.Linear(self.hidden_size, self.hidden_size), nn.GELU())

    def forward(self, states, returns_to_go, timesteps, attention_mask, action_mask,
                actions=None, prev_actions=None, lambdas=None, raw_lambdas=None):
        previous = prev_actions if prev_actions is not None else actions
        previous = self._conditioned_actions(previous, action_mask)
        assets = self._asset_embeddings(states, previous, action_mask)
        state, _ = self._aggregate_tokens(assets, previous, action_mask)
        rtg = self._conditioned_returns(returns_to_go) * self.rtg_input_scale
        lam = lambdas if self.use_lambda else torch.zeros_like(rtg)
        context = self.context_mlp(torch.cat([state, rtg, lam], dim=-1))
        return self._score_assets(assets, context, previous, action_mask)


def build_model(c: dict, dataset, model_type: str) -> nn.Module:
    if c['model'].get('v23_mlp', False):
        model = AssetRvS(dataset.state_dim, dataset.action_dim, c['model'], model_type == 'lambda')
    elif model_type == 'lambda':
        model = ScaledLambdaDT(dataset.state_dim, dataset.action_dim, c['model'],
                               conditioning=c['model']['lambda_conditioning'])
    else:
        model = ScaledStandardDT(dataset.state_dim, dataset.action_dim, c['model'])
    model.rtg_input_scale = float(c['model'].get('rtg_input_scale', 1.0))
    return model


def _signature(spec: dict, seed: int) -> str:
    return _hash(dict(schema=SCHEMA, config=spec['config'], seed=seed, kind=spec['model_type']))


def _periods(spec: dict) -> dict:
    return ROLLING_PERIODS if spec['group'] == 'rolling' else PERIODS


def _run_dir(spec: dict, seed: int) -> Path:
    return OUTPUT / spec['id'] / f'seed_{seed}'


def build_loaders(prepared: dict, train_config: dict, seed: int):
    # Corrupting labels must not also change endpoint/quality sampling weights.
    train, val = m.build_masked_dataloaders(
        prepared.get('sampling_dataset', prepared['dataset']), train_config, seed)
    train.dataset.dataset = prepared['dataset']
    val.dataset.dataset = prepared['dataset']
    return train, val


def train_or_resume(spec: dict, seed: int, prepared: dict):
    c = deepcopy(spec['config']); c['seed'] = seed
    set_seed(seed)
    device = resolve_device(c['train'].get('device', 'auto'))
    model = build_model(c, prepared['dataset'], spec['model_type']).to(device)
    directory = _run_dir(spec, seed); directory.mkdir(parents=True, exist_ok=True)
    signature = _signature(spec, seed)
    manifest_path = directory / 'manifest.json'
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        if prior['signature'] != signature:
            raise ValueError(f'Configuration changed in {directory}; use a new study ID/output root.')
    _json(manifest_path, dict(signature=signature, config=c, seed=seed,
                              model_type=spec['model_type'], question=spec['question']))
    train_loader, val_loader = build_loaders(prepared, c['train'], seed)
    checkpoint = directory / 'training_checkpoint.pt'
    prior_updates = 0
    already_completed = False
    if checkpoint.exists():
        previous = m._load_training_checkpoint(checkpoint, torch.device('cpu'))
        if previous.get('signature') != signature:
            raise ValueError(f'Checkpoint signature mismatch; refusing to overwrite {checkpoint}')
        prior_history = previous.get('history', [])
        prior_updates = int(prior_history[-1].get('optimizer_updates', 0)) if prior_history else 0
        already_completed = bool(previous.get('completed', False))
        del previous
    print(f"  seed {seed}: {'restore completed fit (no new training)' if already_completed else 'train/resume'}; "
          f"budget={c['train']['epochs']} epochs x {c['train']['max_train_batches']} batches", flush=True)
    train_config = deepcopy(c['train'])
    train_config['checkpoint'] = dict(enabled=True, resume=True, every_epochs=1,
        path=str(checkpoint), signature=signature)
    initial_path = directory / 'initial_conditioning.csv'
    if not checkpoint.exists() and not initial_path.exists():
        # Preserve the training RNG: diagnostics must not change initialization
        # or subsequent dropout/sampling when resuming this same experiment.
        rng = m._capture_rng_state(train_loader)
        _csv(initial_path, fixed_state_probe(model, prepared, c, spec['model_type'], device))
        m._restore_rng_state(rng, train_loader)
    started = time.perf_counter()
    model, history = m.train_masked_model(model, train_loader, val_loader, train_config,
        device, spec['model_type'] == 'lambda', normalizer=prepared['dataset'].normalizer)
    h = pd.DataFrame(history)
    _csv(directory / 'training_history.csv', h)
    best = h.loc[h.val_selection_score.idxmin()]
    summary_path = directory / 'training_summary.json'
    prior_summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    total_updates = int(h.iloc[-1].get('optimizer_updates', h.iloc[-1].epoch*c['train']['max_train_batches']))
    elapsed = time.perf_counter()-started
    _json(summary_path, dict(seed=seed,
        selected_epoch=int(best.epoch), epochs_run=int(h.epoch.max()),
        initial_validation=float(h.iloc[0].val_fixed_loss),
        best_validation=float(best.val_fixed_loss), best_selection=float(best.val_selection_score),
        training_windows=len(train_loader.dataset), validation_windows=len(val_loader.dataset),
        updates=total_updates, new_updates_this_invocation=total_updates-prior_updates,
        restored_completed_checkpoint=already_completed,
        parameters=sum(p.numel() for p in model.parameters()), invocation_seconds=elapsed,
        successful_invocation_training_seconds=prior_summary.get('successful_invocation_training_seconds',0)+(
            0 if already_completed else elapsed),
        rtg_targets=prepared['rtg_targets']))
    _csv(directory / 'rtg_support.csv', prepared['rtg_support'])
    return model, device


@torch.no_grad()
def fixed_state_probe(model, prepared, c, kind, device, samples=12) -> pd.DataFrame:
    """Intervene on inputs while holding market states and histories fixed."""
    dataset = prepared['dataset']; dates = pd.DatetimeIndex(dataset.dates)
    year = int(c['train']['validation_years'][0])
    candidates = [i for i, (trajectory, step) in enumerate(dataset.samples)
                  if trajectory == 0 and dates[step].year == year]
    chosen = [candidates[i] for i in np.linspace(0, len(candidates)-1, samples, dtype=int)]
    batches = list(DataLoader(torch.utils.data.Subset(dataset, chosen), batch_size=samples))
    b = {k: value.to(device) for k, value in batches[0].items()}
    b['prev_actions'] = torch.zeros_like(b['prev_actions'])
    rows = []; normalizer = dataset.normalizer; model.eval()
    for target in prepared['rtg_targets']:
        for lam in [0.05, 1., 20.]:
            q = dict(b)
            q['returns_to_go'] = torch.full_like(b['returns_to_go'],
                float(np.asarray((target - normalizer.rtg_mean) / normalizer.rtg_std).item()))
            q['lambdas'] = torch.full_like(b['lambdas'],
                float(np.asarray((np.log10(lam) - normalizer.lambda_mean) / normalizer.lambda_std).item()))
            q['raw_lambdas'] = torch.full_like(b['raw_lambdas'], lam)
            weights = m._predict(model, q, kind == 'lambda')[:, -1].cpu().numpy()
            for j, sample in enumerate(chosen):
                _, step = dataset.samples[sample]; bundle = prepared['train_bundle']; w = weights[j]
                risk = np.sum(w*w*bundle['ex_ante_idiosyncratic_variance'][step]) + float(
                    np.asarray(bundle['ex_ante_factor_variance'][step]).item())*float(w@bundle['ex_ante_factor_beta'][step])**2
                rows.append(dict(date=str(dates[step].date()), target_rtg=target,
                    lambda_value=lam, forecast_return=float(w@bundle['ex_ante_expected_returns'][step]),
                    forecast_variance=float(risk), weights=w.tolist()))
    # The compact JSON weight vector permits conditional action comparisons.
    return pd.DataFrame(rows)


def evaluation_scenarios(prepared: dict, kind: str) -> list[dict]:
    scenarios = []
    def add(lam, target, mode, role):
        support=prepared['rtg_support'].sort_values('lambda_value')
        lower=upper=np.nan
        if 'annual_start_min' in support:
            if kind == 'lambda':
                values=support.lambda_value.to_numpy()
                exact=np.flatnonzero(np.isclose(values,lam,rtol=1e-6))
                if len(exact):
                    bounds=support.iloc[exact[:1]]
                else:
                    left=max(0,int(np.searchsorted(values,lam,side='right'))-1)
                    right=min(len(values)-1,int(np.searchsorted(values,lam,side='left')))
                    bounds=support.iloc[sorted({left,right})]
                lower=float(bounds.annual_start_min.max());upper=float(bounds.annual_start_max.min())
            else:
                lower=float(support.annual_start_min.min());upper=float(support.annual_start_max.max())
        scenarios.append(dict(lambda_value=lam, target_rtg=float(target),
                              rtg_mode=mode, role=role, training_rtg_lower=lower, training_rtg_upper=upper,
                              request_in_training_range=bool(lower<=target<=upper)))
    grid = DENSE_LAMBDAS if kind == 'lambda' else [1.0]
    for mode in ['legacy_carry', 'annual_reset']:
        for lam in grid:
            add(lam, DEFAULT_TARGET, mode, 'lambda_frontier')
        for lam in ([.05, 1., 20.] if kind == 'lambda' else [1.]):
            for target in prepared['rtg_targets']:
                add(lam, target, mode, 'rtg_surface')
    return scenarios


@torch.no_grad()
def rollout_grid(model, bundle, normalizer, c, kind, device, dates, scenarios):
    """Evaluate multiple (lambda, RTG) interventions together, in bounded chunks."""
    calendar = pd.DatetimeIndex(bundle['dates'])
    indices = np.flatnonzero((calendar >= dates[0]) & (calendar <= dates[1]))
    if not len(indices):
        raise ValueError(f'No observations in {dates}')
    count=len(scenarios); assets=len(bundle['permnos']); context=int(c['model']['context_length'])
    states = bundle['states'][indices]
    states=np.nan_to_num((states-normalizer.state_mean)/normalizer.state_std,
                        nan=0.,posinf=0.,neginf=0.).astype(np.float32)
    masks=bundle['tradable_mask'][indices]
    weights=np.zeros((count,len(indices),assets),dtype=np.float32)
    rewards=np.zeros((count,len(indices)),dtype=np.float32)
    rtgs=np.zeros((count,len(indices)),dtype=np.float32)
    remaining=np.array([s['target_rtg'] for s in scenarios],dtype=np.float32)
    targets=remaining.copy(); lambdas=np.array([s['lambda_value'] for s in scenarios],dtype=np.float32)
    reset=np.array([s['rtg_mode']=='annual_reset' for s in scenarios])
    model.eval()
    for t, idx in enumerate(indices):
        if t and calendar[idx].year != calendar[indices[t-1]].year:
            remaining[reset]=targets[reset]
        rtgs[:,t]=remaining
        start=max(0,t-context+1); length=t-start+1
        for offset in range(0,count,8):
            stop=min(count,offset+8); size=stop-offset
            previous=np.zeros((size,length,assets),dtype=np.float32)
            for j, step in enumerate(range(start,t+1)):
                if step: previous[:,j]=weights[offset:stop,step-1]
            raw=np.broadcast_to(lambdas[offset:stop,None,None],(size,length,1)).copy()
            batch={
                'states':np.broadcast_to(states[start:t+1],(size,length,states.shape[-1])).copy(),
                'prev_actions':previous,
                'returns_to_go':((rtgs[offset:stop,start:t+1,None]-normalizer.rtg_mean)/normalizer.rtg_std),
                'action_mask':np.broadcast_to(masks[start:t+1],(size,length,assets)).copy(),
                'attention_mask':np.ones((size,length),dtype=np.float32),
                'timesteps':np.broadcast_to(np.arange(start,t+1),(size,length)).copy(),
                'lambdas':((np.log10(raw)-normalizer.lambda_mean)/normalizer.lambda_std),
                'raw_lambdas':raw,
            }
            batch={k:torch.as_tensor(v,device=device) for k,v in batch.items()}
            weights[offset:stop,t]=m._predict(model,batch,kind=='lambda')[:,-1].cpu().numpy()
        rewards[:,t]=np.sum(weights[:,t]*bundle['forward_returns'][idx],axis=1)
        if not np.isfinite(weights[:,t]).all() or not np.allclose(weights[:,t].sum(-1), 1, atol=1e-5):
            raise FloatingPointError(f'Invalid portfolio at {calendar[idx]}')
        if np.any(weights[:,t] < -1e-7) or np.any(weights[:,t] * (1-masks[t]) > 1e-7):
            raise FloatingPointError(f'Portfolio violates long-only/tradability mask at {calendar[idx]}')
        remaining-=rewards[:,t]
    return calendar[indices],weights,rewards,rtgs


def _order_table(frame: pd.DataFrame, axis: str, groups: list[str]) -> pd.DataFrame:
    rows=[]
    expected={'annualized_return':-1 if axis=='lambda_value' else 1,
              'annualized_volatility':-1 if axis=='lambda_value' else 1,
              'downside_deviation':-1,'max_drawdown':1,'forecast_variance':-1,
              'forecast_return':-1 if axis=='lambda_value' else 1}
    if axis != 'lambda_value':
        # RTG is a return request, not a theorem about realized risk ordering.
        expected = {'annualized_return': 1, 'forecast_return': 1}
    for key, block in frame.groupby(groups,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        block=block.sort_values(axis); x=block[axis].to_numpy(float)
        for metric, sign in expected.items():
            if metric not in block or len(block)<2: continue
            y=block[metric].to_numpy(float); delta=np.diff(y)
            dx=np.diff(np.log(x) if axis=='lambda_value' else x)
            if np.any(dx<=0): raise ValueError('Duplicate intervention values in sensitivity table')
            pairs=y[None,:]-y[:,None]; upper=np.triu_indices(len(y),1)
            rows.append(dict(zip(groups,key),metric=metric,axis=axis,
                endpoint_delta=y[-1]-y[0],adjacent_order_fraction=float((sign*delta>=-1e-10).mean()),
                all_pairs_order_fraction=float((sign*pairs[upper]>=-1e-10).mean()),
                spearman=float(pd.Series(x).corr(pd.Series(y),method='spearman')) if np.ptp(y)>1e-12 else np.nan,
                violation_magnitude=float(np.maximum(-sign*delta,0).sum()),
                median_abs_slope=float(np.median(np.abs(delta/dx)))))
    return pd.DataFrame(rows)


def evaluate_and_save(model, prepared, spec, seed, device, period, dates, replay=False):
    directory=_run_dir(spec,seed)/period
    marker=directory/'complete.json'
    scenarios=evaluation_scenarios(prepared,spec['model_type'])
    if replay:
        scenarios=[dict(lambda_value=x,target_rtg=DEFAULT_TARGET,rtg_mode='legacy_carry',
                        role='lambda_frontier') for x in OLD_LAMBDAS]
    fingerprint=_hash([SCHEMA,_signature(spec,seed),period,dates,scenarios])
    if marker.exists() and json.loads(marker.read_text())['signature']==fingerprint:
        print(f"  Reusing completed evaluation: {spec['id']} seed {seed} / {period}")
        return
    started=time.perf_counter()
    dates_index,weights,rewards,rtgs=rollout_grid(model,prepared['full_bundle'],
        prepared['dataset'].normalizer,spec['config'],spec['model_type'],device,dates,scenarios)
    directory.mkdir(parents=True,exist_ok=True)
    rows=[]; factor_rows=[]; yearly=[]; bootstrap_results={}
    for i,s in enumerate(scenarios):
        frame=pd.DataFrame(weights[i],index=dates_index,columns=prepared['full_bundle']['permnos'])
        series=pd.Series(rewards[i],index=dates_index)
        factors=v19.factor_policy_series(frame,prepared['full_bundle'])
        rows.append(dict(s,seed=seed,study=spec['id'],period=period,
            **compute_performance_metrics(series),**compute_policy_diagnostics(frame),
            forecast_return=float(factors.expected_return.mean()),
            forecast_variance=float(factors.variance.mean()),
            beta_exposure=float(factors.beta_exposure.mean()),
            initial_requested_rtg=float(rtgs[i,0])))
        if s['role']=='lambda_frontier':
            for day,q,r in zip(dates_index,factors.expected_return,factors.variance):
                factor_rows.append(dict(date=str(day.date()),lambda_value=s['lambda_value'],
                    rtg_mode=s['rtg_mode'],forecast_return=q,forecast_variance=r))
            for year,part in series.groupby(series.index.year):
                yearly.append(dict(s,seed=seed,year=year,**compute_performance_metrics(part)))
            if s['lambda_value'] in [.05,20.] and spec['model_type']=='lambda':
                bootstrap_results.setdefault(s['rtg_mode'],[]).append(dict(
                    lambda_value=s['lambda_value'],daily_returns=series,weights=frame,family='lambda_dt'))
    metrics=pd.DataFrame(rows)
    _csv(directory/'metrics.csv',metrics)
    _csv(directory/'yearly_metrics.csv',pd.DataFrame(yearly))
    _csv(directory/'forecast_policy.csv',pd.DataFrame(factor_rows))
    _csv(directory/'lambda_sensitivity.csv',_order_table(
        metrics[metrics.role=='lambda_frontier'],'lambda_value',['rtg_mode']))
    _csv(directory/'rtg_sensitivity.csv',_order_table(
        metrics[metrics.role=='rtg_surface'],'target_rtg',['rtg_mode','lambda_value']))
    action_rows=[]
    for mode in ['legacy_carry','annual_reset']:
        for axis in ['lambda','rtg']:
            subset=[i for i,s in enumerate(scenarios) if s['rtg_mode']==mode and
                    s['role']==('lambda_frontier' if axis=='lambda' else 'rtg_surface')]
            held_values=[DEFAULT_TARGET] if axis=='lambda' else sorted({scenarios[i]['lambda_value'] for i in subset})
            for held in held_values:
                indices=[i for i in subset if axis=='lambda' or scenarios[i]['lambda_value']==held]
                indices.sort(key=lambda i:scenarios[i]['lambda_value' if axis=='lambda' else 'target_rtg'])
                if len(indices)<2: continue
                lo,hi=indices[0],indices[-1]
                action_rows.append(dict(axis=axis,held_constant=held,rtg_mode=mode,
                    action_l1=float(np.abs(weights[hi]-weights[lo]).sum(-1).mean()),
                    return_delta=rows[hi]['annualized_return']-rows[lo]['annualized_return'],
                    volatility_delta=rows[hi]['annualized_volatility']-rows[lo]['annualized_volatility']))
    _csv(directory/'conditioning_effects.csv',pd.DataFrame(action_rows))
    # Store complete action paths, enabling new diagnostic questions without
    # rerunning either training or autoregressive inference.
    np.savez_compressed(directory/'rollouts.npz',weights=weights,returns=rewards,rtgs=rtgs,
        dates=dates_index.to_numpy(dtype='datetime64[D]').astype(str),
        assets=np.array(prepared['full_bundle']['permnos']).astype(str),
        scenarios=np.array([json.dumps(s) for s in scenarios]))
    if 'development' in period:
        from frontier_recovery import paired_endpoint_block_bootstrap
        boot=[]
        for mode,results in bootstrap_results.items():
            for block in [21,63]:
                f=paired_endpoint_block_bootstrap({'results_by_seed':{seed:results}},
                    resamples=500,block_length=block,seed=20260928)
                f['rtg_mode']=mode;boot.append(f)
        if boot: _csv(directory/'endpoint_bootstrap.csv',pd.concat(boot,ignore_index=True))
    if replay and period in PERIODS:
        old_stage='confirmation_validation_2021' if period=='validation_2021' else 'locked_test_2022_2024'
        old=pd.read_csv(REFERENCE/old_stage/'lambda_metrics.csv')
        old=old[old.seed==seed]
        new=metrics[(metrics.role=='lambda_frontier')&(metrics.rtg_mode=='legacy_carry')]
        comp=old.merge(new,on='lambda_value',suffixes=('_saved','_replay'))
        for metric in ['annualized_return','annualized_volatility','max_drawdown']:
            comp[metric+'_absolute_error']=np.abs(comp[metric+'_saved']-comp[metric+'_replay'])
        _csv(directory/'v18_replay_comparison.csv',comp)
    _json(marker,dict(signature=fingerprint,seconds=time.perf_counter()-started,
                      scenarios=len(scenarios),observations=len(dates_index)))


def run_experiments(plan: list[dict] | None = None) -> pd.DataFrame:
    """Run every requested fit and period; cache hits count as completed work."""
    plan=experiment_plan() if plan is None else plan
    for spec in plan:
        print(f"\n{spec['id']}: {spec['question']}",flush=True)
        for seed in spec['seeds']:
            directory=_run_dir(spec,seed)
            p=None;model=None
            try:
                _json(directory/'training_status.json',dict(status='running',seed=seed))
                p=prepare_data(spec['config'])
                model,device=train_or_resume(spec,seed,p)
                _csv(directory/'selected_conditioning.csv',fixed_state_probe(
                    model,p,spec['config'],spec['model_type'],device))
                _json(directory/'training_status.json',dict(status='completed',seed=seed))
            except Exception as error:
                _json(directory/'training_status.json',dict(status='error',error=str(error),
                    traceback=traceback.format_exc(),seed=seed))
                print(f"ERROR {spec['id']} seed {seed}: {error}. Recorded; continuing queue.",flush=True)
            if model is not None and p is not None and (directory/'training_status.json').exists():
                status=json.loads((directory/'training_status.json').read_text())
                if status['status']=='completed':
                    for period,dates in _periods(spec).items():
                        try:
                            evaluate_and_save(model,p,spec,seed,device,period,dates)
                        except Exception as error:
                            _json(directory/period/'error.json',dict(error=str(error),traceback=traceback.format_exc()))
                            print(f'ERROR evaluating {period}: {error}. Continuing queue.',flush=True)
            del model,p
            gc.collect()
            if torch.backends.mps.is_available(): torch.mps.empty_cache()
    return status_table(plan)


def status_table(plan: list[dict] | None = None) -> pd.DataFrame:
    rows=[]
    for spec in experiment_plan() if plan is None else plan:
        for seed in spec['seeds']:
            d=_run_dir(spec,seed); status='pending';error=''
            if (d/'training_status.json').exists():
                saved=json.loads((d/'training_status.json').read_text())
                status=saved['status'];error=saved.get('error','')
            row=dict(study=spec['id'],seed=seed,training_status=status,error=error)
            for period in _periods(spec):
                row[period]='completed' if (d/period/'complete.json').exists() else (
                    'error' if (d/period/'error.json').exists() else 'pending')
            rows.append(row)
    return pd.DataFrame(rows)


def replay_v18(seeds=(42,84,126)) -> pd.DataFrame:
    """Load original best weights directly. No trainer is called on this path."""
    c=reference_config(); spec=dict(id='frozen_v18',group='reference',config=c,
                                   model_type='lambda',seeds=list(seeds))
    for seed in seeds:
        try:
            seeded=deepcopy(c);seeded['seed']=seed
            checkpoint=REFERENCE/f'seed_{seed}'/'training_checkpoint.pt'
            saved=m._load_training_checkpoint(checkpoint,torch.device('cpu'))
            if not saved.get('completed') or saved['signature']!=m._training_checkpoint_signature(seeded,'lambda'):
                raise ValueError(f'Original checkpoint/config mismatch: {checkpoint}')
            p=prepare_data(c);device=resolve_device(c['train'].get('device','auto'))
            model=build_model(c,p['dataset'],'lambda').to(device)
            model.load_state_dict(saved['best_state'],strict=True)
            _json(_run_dir(spec,seed)/'source.json',dict(checkpoint=str(checkpoint),
                original_signature=saved['signature'],source_epoch=saved['epoch'],optimizer_updates=0))
            for period,dates in PERIODS.items():
                evaluate_and_save(model,p,spec,seed,device,period,dates,replay=True)
            del p,model,saved;gc.collect()
        except Exception as error:
            _json(_run_dir(spec,seed)/'error.json',dict(error=str(error),traceback=traceback.format_exc()))
            print(f'V18 replay error, seed {seed}: {error}. Other planned studies remain scheduled.')
    comparisons=[]
    for path in (OUTPUT/'frozen_v18').glob('seed_*/*/v18_replay_comparison.csv'):
        f=pd.read_csv(path)
        comparisons.append(dict(seed=int(path.parent.parent.name.split('_')[1]),period=path.parent.name,
            max_metric_error=float(f.filter(like='_absolute_error').max().max())))
    return pd.DataFrame(comparisons)


def register_protocol(plan: list[dict]) -> pd.DataFrame:
    """Refuse silent changes to a resumed experiment, not poor performance."""
    for key in ['membership_path','membership_daily_path']:
        m.assert_materialized_file(Path(reference_config()['data'][key]),key)
    sources = ['lambda_mechanism_v23.py', 'masked_full_universe.py', 'metrics.py', 'utils.py',
               'lambda_mechanism_v19.py', 'frontier_recovery.py']
    payload = dict(schema=SCHEMA, plan=plan, periods=PERIODS, rolling_periods=ROLLING_PERIODS,
        source_hashes={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in sources},
        interpretation='2022-2024 is model-held-out but repeatedly inspected development data.',
        performance_gates=False, reference=str(REFERENCE))
    signature = _hash(payload)
    path = OUTPUT/'protocol.json'
    if path.exists() and json.loads(path.read_text())['signature'] != signature:
        raise ValueError(f'Protocol/code changed: choose a new OUTPUT directory rather than mix results in {OUTPUT}.')
    _json(path, dict(signature=signature, registered_utc=datetime.now(timezone.utc).isoformat(), **payload))
    table = plan_table(plan)
    _csv(OUTPUT/'plan.csv', table)
    print(f"{len(plan)} configurations; {int(table.fits.sum())} new fits; "
          f"up to {int((table.fits*table.updates_per_fit).sum()):,} optimizer updates.")
    print('Three frozen V18 models are replayed separately, without training.')
    print('All experiments are scheduled. Completed identical work is reused, never silently retrained.')
    free_gb=shutil.disk_usage(OUTPUT).free/(1024**3)
    print(f'Free disk space: {free_gb:.1f} GiB. Complete portfolio-path exports can require several GiB.')
    if free_gb < 15:
        print('WARNING: limited free disk space; free space before starting the full queue.')
    return table


def saved_anchor_table() -> pd.DataFrame:
    """Show the previously achieved result immediately, before new computation."""
    rows=[]
    for period, stage in [('validation_2021','confirmation_validation_2021'),
                          ('development_2022_2024','locked_test_2022_2024')]:
        f=pd.read_csv(REFERENCE/stage/'lambda_metrics.csv')
        for (seed,lam), b in f.groupby(['seed','lambda_value']):
            rows.append(dict(period=period,seed=seed,lambda_value=lam,
                **b[['annualized_return','annualized_volatility','max_drawdown']].iloc[0].to_dict()))
    return pd.DataFrame(rows)


def data_teacher_audit(plan: list[dict]) -> dict[str,pd.DataFrame]:
    """Audit actual support, not an assumption that more teachers are better."""
    root=OUTPUT/'audits'; manifest=root/'data_complete.json'
    signature=_hash([SCHEMA,[s['config'] for s in plan]])
    names=['data_partitions','teacher_support','teacher_metrics','action_checks']
    if manifest.exists() and json.loads(manifest.read_text())['signature']==signature:
        return {name:pd.read_csv(root/f'{name}.csv') for name in names}
    partitions=[]; support=[]; teachers=[]; checks=[]
    wanted=['A2_sparse_consensus','R1_separate_variants','R2_blend_support','F1_earlier_fold']
    for spec in [s for s in plan if s['id'] in wanted]:
        print(f"  Teacher/data audit: {spec['id']}",flush=True)
        p=prepare_data(spec['config']);d=p['dataset'];b=p['train_bundle']
        train,val=m.build_masked_dataloaders(d,spec['config']['train'],42)
        for name,loader in [('gradient_training',train),('validation',val)]:
            steps=np.array([d.samples[i][1] for i in loader.dataset.indices])
            partitions.append(dict(study=spec['id'],partition=name,windows=len(steps),
                first_date=str(d.dates[steps.min()]),last_date=str(d.dates[steps.max()]),
                normalizer_fit_last_date=str(d.dates[d.normalizer_fit_length-1]),
                assets=d.action_dim,state_dim=d.state_dim,
                subset_selection_end=spec['config']['data']['asset_subset_selection_end_date']))
        support.append(p['rtg_support'].assign(study=spec['id']))
        year=spec['config']['train']['validation_years'][0]
        for t in p['trajectories']:
            w=t['actions'].astype(np.float32);mask=b['tradable_mask']
            checks.append(dict(study=spec['id'],trajectory=t['id'],
                max_sum_error=float(np.abs(w.sum(-1)-1).max()),min_weight=float(w.min()),
                max_untradable_weight=float((w*(1-mask)).max()),mean_cash=float(w[:,-1].mean())))
            for name,idx in [('training',np.arange(d.normalizer_fit_length)),
                             ('validation',np.flatnonzero(pd.DatetimeIndex(b['dates']).year==year))]:
                r=pd.Series(np.sum(w[idx]*b['forward_returns'][idx],axis=1),index=b['dates'][idx])
                teachers.append(dict(study=spec['id'],partition=name,trajectory=t['id'],
                    lambda_value=m._teacher_lambda_value(t),**compute_performance_metrics(r)))
        del p,d,b,train,val;gc.collect()
    frames=dict(data_partitions=pd.DataFrame(partitions),teacher_support=pd.concat(support,ignore_index=True),
                teacher_metrics=pd.DataFrame(teachers),action_checks=pd.DataFrame(checks))
    for name,frame in frames.items(): _csv(root/f'{name}.csv',frame)
    source=Path(reference_config()['data']['membership_daily_path'])
    header=pd.read_csv(source,nrows=0).columns.tolist()
    _json(root/'data_limitations.json',dict(raw_columns=header,
        delisting_columns_present=[x for x in header if 'dlret' in x.lower()],
        notes=['This audit does not certify the raw CRSP extraction or missing/delisting-return treatment.',
               'Training-selected 500-stock subset, not all historical constituents.',
               'Point-in-time membership masks; 5% synthetic cash at 2% annual return.',
               'No transaction costs. Sharpe column is CAGR divided by volatility, not excess-return Sharpe.']))
    _json(manifest,dict(signature=signature))
    return frames


def teacher_optimality_audit(snapshots=8) -> pd.DataFrame:
    """Sparse convex-teacher checks; no neural training and no hindsight inputs."""
    path=OUTPUT/'audits'/'teacher_optimality.csv'
    if path.exists(): return pd.read_csv(path)
    p=prepare_data(reference_config());b=p['full_bundle'];calendar=pd.DatetimeIndex(b['dates'])
    indices=np.linspace(126,len(calendar)-1,snapshots,dtype=int);rows=[]
    for idx in indices:
        active=np.flatnonzero(b['tradable_mask'][idx,:-1])
        mu=b['ex_ante_expected_returns'][idx,active].astype(float)
        idio=b['ex_ante_idiosyncratic_variance'][idx,active].astype(float)
        beta=b['ex_ante_factor_beta'][idx,active].astype(float)
        fv=float(np.asarray(b['ex_ante_factor_variance'][idx]).item())
        # Optimize a normalized risky sleeve; 95% exposure changes effective lambda.
        caps=np.full(len(active),max(.02/.95,1/len(active)))
        initial=np.full(len(active),1/len(active));cash_mu=float(b['ex_ante_expected_returns'][idx,-1])
        for iterations in [60,600]:
            for lam in TRAIN_LAMBDAS:
                r=m._solve_factor_utility_portfolio(mu,idio,beta,fv,6*lam*.95,caps,initial,iterations,1e-8)
                w=.95*r; q=float(mu@w+.05*cash_mu)
                covw=idio*w+fv*beta*float(beta@w);risk=float(w@covw)
                # Frank-Wolfe gap upper-bounds suboptimality for this concave QP.
                gradient=mu-2*6*lam*covw;linear=np.zeros_like(w);remaining=.95
                for j in np.argsort(-gradient):
                    linear[j]=min(caps[j]*.95,remaining);remaining-=linear[j]
                    if remaining<1e-12: break
                gap=max(float(gradient@(linear-w)),0.)
                rows.append(dict(date=str(calendar[idx].date()),iterations=iterations,lambda_value=lam,
                    forecast_return=q,forecast_variance=risk,utility=q-6*lam*risk,
                    frank_wolfe_gap=gap,largest_weight=float(w.max()),cash_weight=.05))
    frame=pd.DataFrame(rows);_csv(path,frame)
    _csv(path.with_name('teacher_monotonicity.csv'),_order_table(frame,'lambda_value',['date','iterations']))
    return frame


def benchmark_audit() -> pd.DataFrame:
    """Causal full-history benchmarks with the same fixed 5% cash sleeve."""
    path=OUTPUT/'audits'/'benchmarks.csv'
    if path.exists(): return pd.read_csv(path)
    p=prepare_data(reference_config());b=p['full_bundle'];dates=pd.DatetimeIndex(b['dates'])
    rolling=m._rolling_arrays(b,[63,126]);rows=[]
    definitions=[('equal_weight',{}),('risk_parity',{'window':126,'power':1.0}),
                 ('minimum_variance',{'window':126,'top_k':None}),
                 ('mean_variance',{'window':126,'risk_aversion':4.,'top_k':100}),
                 ('momentum',{'lookback':126,'top_k':100})]
    for name,variant in definitions:
        w=m._weights_for_strategy(name,variant,b,rolling)
        w[:,-1]=0
        total=w.sum(-1,keepdims=True)
        fallback=b['tradable_mask'].copy();fallback[:,-1]=0
        fallback/=np.maximum(fallback.sum(-1,keepdims=True),1)
        w=.95*np.where(total>1e-12,w/np.maximum(total,1e-12),fallback);w[:,-1]=.05
        for period,(start,end) in PERIODS.items():
            idx=np.flatnonzero((dates>=start)&(dates<=end))
            r=pd.Series(np.sum(w[idx]*b['forward_returns'][idx],axis=1),index=dates[idx])
            frame=pd.DataFrame(w[idx],index=dates[idx],columns=b['permnos'])
            label={'minimum_variance':'diagonal_minimum_variance','risk_parity':'inverse_volatility'}.get(name,name)
            rows.append(dict(benchmark=label,period=period,**compute_performance_metrics(r),
                             **compute_policy_diagnostics(frame)))
    f=pd.DataFrame(rows);_csv(path,f);return f


def collect_metrics() -> pd.DataFrame:
    frames=[]
    for marker in OUTPUT.glob('*/seed_*/*/complete.json'):
        frames.append(pd.read_csv(marker.with_name('metrics.csv')))
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()


def contrast_table(plan: list[dict], metrics: pd.DataFrame) -> pd.DataFrame:
    """Pair actual common seeds, not unmatched averages or selected winners."""
    if metrics.empty: return pd.DataFrame()
    metrics=metrics[metrics.role=='lambda_frontier'];rows=[]
    columns=['annualized_return','annualized_volatility','max_drawdown','avg_effective_assets']
    keys=['seed','period','lambda_value','rtg_mode']
    for spec in plan:
        a=metrics[metrics.study==spec['id']];b=metrics[metrics.study==spec['parent']]
        both=a.merge(b,on=keys,suffixes=('_child','_parent'))
        for _,r in both.iterrows():
            rows.append(dict(study=spec['id'],parent=spec['parent'],question=spec['question'],
                **{k:r[k] for k in keys},**{f'{x}_difference':r[x+'_child']-r[x+'_parent'] for x in columns}))
    result=pd.DataFrame(rows);_csv(OUTPUT/'paired_parent_contrasts.csv',result);return result


def conditioning_summary() -> pd.DataFrame:
    import ast
    rows=[]
    for path in OUTPUT.glob('*/seed_*/*_conditioning.csv'):
        f=pd.read_csv(path)
        f['weights']=f.weights.map(lambda x:np.asarray(ast.literal_eval(x)))
        for axis,hold in [('lambda_value','target_rtg'),('target_rtg','lambda_value')]:
            for (day,fixed),b in f.groupby(['date',hold]):
                b=b.sort_values(axis);lo=b.iloc[0];hi=b.iloc[-1]
                rows.append(dict(study=path.parent.parent.name,seed=int(path.parent.name.split('_')[1]),
                    stage=path.stem.replace('_conditioning',''),axis=axis,date=day,held_value=fixed,
                    action_l1=float(np.abs(hi.weights-lo.weights).sum()),
                    forecast_return_delta=hi.forecast_return-lo.forecast_return,
                    forecast_variance_delta=hi.forecast_variance-lo.forecast_variance))
    f=pd.DataFrame(rows);_csv(OUTPUT/'fixed_state_conditioning.csv',f);return f


def evidence_tables(plan: list[dict]) -> dict[str,pd.DataFrame]:
    metrics=collect_metrics();tables={'status':status_table(plan),'metrics':metrics,
        'contrasts':contrast_table(plan,metrics),'conditioning':conditioning_summary()}
    for name in ['lambda_sensitivity','rtg_sensitivity','endpoint_bootstrap','yearly_metrics','conditioning_effects']:
        frames=[]
        for marker in OUTPUT.glob('*/seed_*/*/complete.json'):
            path=marker.with_name(name+'.csv')
            if path.exists():
                try: f=pd.read_csv(path)
                except pd.errors.EmptyDataError: continue
                frames.append(f.assign(study=path.parent.parent.parent.name,
                    seed=int(path.parent.parent.name.split('_')[1]),period=path.parent.name))
        tables[name]=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    for name,frame in tables.items(): _csv(OUTPUT/'summary'/f'{name}.csv',frame)
    return tables


def plot_frontiers(metrics: pd.DataFrame, studies: list[str], period='development_2022_2024',
                   mode='legacy_carry'):
    if metrics.empty: print('No completed evaluation yet.');return
    f=metrics[(metrics.study.isin(studies))&(metrics.period==period)&
              (metrics.rtg_mode==mode)&(metrics.role=='lambda_frontier')]
    fig,axes=plt.subplots(1,4,figsize=(19,4),layout='constrained')
    columns=['annualized_return','annualized_volatility','max_drawdown','avg_effective_assets']
    for study,b in f.groupby('study'):
        summary=b.groupby('lambda_value')[columns].agg(['mean','std'])
        x=summary.index.to_numpy(float)
        for ax,column in zip(axes,columns):
            y=summary[(column,'mean')].to_numpy();sd=summary[(column,'std')].fillna(0).to_numpy()
            ax.plot(x,y,'o-',ms=3,label=study)
            ax.fill_between(x,y-sd,y+sd,alpha=.12)
    for ax,column in zip(axes,columns):
        ax.set(xscale='log',xlabel='lambda',title=column);ax.grid(alpha=.2)
    axes[0].legend(fontsize=7);fig.suptitle(f'{period} / {mode}; band = seed SD, not a confidence interval')
    root=OUTPUT/'plots';root.mkdir(parents=True,exist_ok=True)
    fig.savefig(root/f'frontier_{period}_{mode}_{_hash(studies)[:8]}.pdf')
    plt.show()
    plt.close(fig)


def plot_training(studies: list[str]):
    for study in studies:
        files=sorted((OUTPUT/study).glob('seed_*/training_history.csv'))
        if not files: continue
        fig,axes=plt.subplots(1,3,figsize=(15,3.5),layout='constrained')
        for path in files:
            h=pd.read_csv(path);label=path.parent.name
            for ax,columns in zip(axes,[['train_loss'],['train_fixed_loss','val_fixed_loss'],
                                       ['val_selection_score']]):
                for column in columns:
                    if column in h:
                        valid=h[['epoch',column]].dropna()
                        ax.plot(valid.epoch,valid[column],label=f'{label} {column}')
        for ax,title in zip(axes,['Training objective','Fixed objective','Validation selection']):
            ax.set(xlabel='epoch',title=title);ax.grid(alpha=.2);ax.legend(fontsize=6)
        fig.suptitle(study);plt.show();plt.close(fig)


def plot_rtg_surfaces(metrics: pd.DataFrame, study='R2_blend_support',
                      period='development_2022_2024',mode='annual_reset'):
    if metrics.empty: return
    f=metrics[(metrics.study==study)&(metrics.period==period)&(metrics.rtg_mode==mode)&
              (metrics.role=='rtg_surface')]
    if f.empty: print(f'No completed RTG surface: {study} / {period}');return
    fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
    for ax,column in zip(axes,['annualized_return','annualized_volatility']):
        for lam,b in f.groupby('lambda_value'):
            for seed,bb in b.groupby('seed'):
                bb=bb.sort_values('target_rtg')
                ax.plot(bb.target_rtg,bb[column],'o-',label=f'lambda={lam:g}, seed={seed}')
        ax.set(xlabel='Requested annual arithmetic RTG (not CAGR)',title=column);ax.grid(alpha=.2)
    axes[0].legend(fontsize=7);fig.suptitle(f'{study} / {period} / {mode}');plt.show();plt.close(fig)


def plot_risk_return(metrics: pd.DataFrame, studies: list[str], period='development_2022_2024',
                     mode='legacy_carry'):
    if metrics.empty: return
    f=metrics[(metrics.study.isin(studies))&(metrics.period==period)&
              (metrics.rtg_mode==mode)&(metrics.role=='lambda_frontier')]
    fig,ax=plt.subplots(figsize=(9,6),layout='constrained')
    for study,b in f.groupby('study'):
        means=b.groupby('lambda_value')[['annualized_return','annualized_volatility']].mean()
        ax.plot(means.annualized_volatility,means.annualized_return,'o-',ms=3,label=study)
        for lam in [.05,1.,20.]:
            if lam in means.index:
                q=means.loc[lam];ax.annotate(f'{lam:g}',(q.annualized_volatility,q.annualized_return),fontsize=7)
    path=OUTPUT/'audits'/'benchmarks.csv'
    if path.exists():
        benchmarks=pd.read_csv(path)
        for _,row in benchmarks[benchmarks.period==period].iterrows():
            ax.scatter(row.annualized_volatility,row.annualized_return,marker='x',s=40,label=row.benchmark)
    ax.set(xlabel='Annualized volatility',ylabel='Annualized return',title=f'{period}: mean across available seeds')
    ax.legend(fontsize=7);ax.grid(alpha=.2);plt.show();plt.close(fig)


def run_audits(plan: list[dict]) -> dict:
    """Diagnostics are independent jobs; an audit error cannot gate training."""
    outputs={}
    for name,action in [('data',lambda:data_teacher_audit(plan)),
                        ('teacher_optimality',teacher_optimality_audit),('benchmarks',benchmark_audit)]:
        print(f'Audit: {name}',flush=True)
        try:
            outputs[name]=action()
        except Exception as error:
            _json(OUTPUT/'audits'/f'{name}_error.json',dict(error=str(error),traceback=traceback.format_exc()))
            print(f'Audit failed: {name}: {error}. Recorded; remaining work continues.',flush=True)
    return outputs


def question_status(plan: list[dict]) -> pd.DataFrame:
    status=status_table(plan);rows=[]
    for spec in plan:
        subset=status[status.study==spec['id']]
        complete=(subset.training_status=='completed')
        for period in _periods(spec): complete &= subset[period]=='completed'
        rows.append(dict(study=spec['id'],question=spec['question'],planned_seeds=len(spec['seeds']),
            completed_seeds=int(complete.sum()),answer_status='ready to interpret' if complete.all() else 'incomplete',
            strength='exploratory: one seed' if len(spec['seeds'])==1 else 'multi-seed comparison'))
    f=pd.DataFrame(rows);_csv(OUTPUT/'question_status.csv',f);return f
