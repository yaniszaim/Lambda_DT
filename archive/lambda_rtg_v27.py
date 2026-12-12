"""V27: matched, restartable lambda x RTG experiments. No work runs on import.

Historical modules provide the market, teachers and asset encoder. Their files
and saved experiments are not modified by this study.
"""
from __future__ import annotations

from copy import deepcopy
import gc
import hashlib
import math
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import masked_full_universe as m
import rtg_data_v26 as data
import lambda_mechanism_v26 as legacy
from utils import set_seed

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'data/outputs/lambda_rtg_v27'


def default_settings():
    s = data.default_settings()
    s.update(epochs=150, validation_every=5, train_log_samples=960,
             validation_samples=960, checkpoint_batches=16, horizon=63,
             learning_rate=1e-4, minimum_lr=1e-5, warmup_epochs=10,
             weight_decay=2e-4, gradient_clip=.5, state_noise=.001,
             model=deepcopy(data.configuration()['model']),
             lambda_grid=list(data.GRID), goal_grid=[.1, .25, .5, .75, .9],
             support_quantiles=[.1, .9], evaluation_chunk_size=6,
             bootstrap_resamples=500, bootstrap_blocks=[21, 63],
             shuffle_seed=90210, lambda_shuffle_bins=5,
             evaluate_last=True, run_shuffles=True, validation_monitor_every=50)
    # These are not switches for inherited V26 searches or extra training fits.
    for key in ['run_confirmation', 'extension_epochs', 'extend_finalists',
                'auxiliary_weight', 'paired_weight', 'utility_weight']:
        s.pop(key, None)
    return s


def experiment_plan(settings=None):
    s = settings or default_settings()
    definitions = [
        ('A_rtg_only', 'transformer', False, True, None, 'Return control without lambda'),
        ('B_lambda_only', 'transformer', True, False, None, 'Risk control without RTG'),
        ('C_joint', 'transformer', True, True, None, 'Joint risk/return control'),
        ('D_neither', 'transformer', False, False, None, 'State/history imitation control'),
        ('E_lambda_mlp', 'mlp', True, False, None, 'Lambda without temporal attention'),
        ('F_joint_mlp', 'mlp', True, True, None, 'Joint conditioning without attention'),
    ]
    if s['run_shuffles']:
        definitions += [
            ('G_shuffle_rtg', 'transformer', True, True, 'rtg', 'Correct RTG assignment control'),
            ('H_shuffle_lambda', 'transformer', True, True, 'lambda', 'Correct lambda assignment control'),
        ]
    return [dict(id=name, architecture=arch, use_lambda=lam, use_rtg=rtg,
                 corruption=corrupt, question=question)
            for name, arch, lam, rtg, corrupt, question in definitions]


def csv(path, frame):
    legacy.save_csv(Path(path), frame)


def validate_settings(s):
    for key in ['epochs', 'batches', 'batch_size', 'context', 'horizon', 'threads',
                'validation_every', 'validation_samples', 'train_log_samples',
                'checkpoint_batches', 'evaluation_chunk_size', 'bootstrap_resamples']:
        if int(s[key]) != s[key] or s[key] <= 0:
            raise ValueError(f'{key} must be a positive integer.')
    if not s['seeds'] or len(set(s['seeds'])) != len(s['seeds']):
        raise ValueError('Use a nonempty list of distinct seeds.')
    for key in ['lambda_grid', 'goal_grid']:
        if len(s[key]) < 3 or sorted(set(s[key])) != s[key]:
            raise ValueError(f'{key} must have at least three strictly increasing values.')
    if s['lambda_grid'][0] <= 0 or not 0 <= s['goal_grid'][0] < s['goal_grid'][-1] <= 1:
        raise ValueError('Lambda must be positive and goal fractions must be in [0, 1].')
    if not 0 <= s['support_quantiles'][0] < s['support_quantiles'][1] <= 1:
        raise ValueError('Invalid training support quantiles.')
    if s['minimum_lr'] <= 0 or s['minimum_lr'] > s['learning_rate']:
        raise ValueError('Invalid learning-rate range.')
    if s['model']['hidden_size'] % s['model']['n_head']:
        raise ValueError('hidden_size must be divisible by n_head.')


def register(settings, root=OUTPUT):
    validate_settings(settings)
    torch.set_num_threads(settings['threads'])
    torch.backends.mha.set_fastpath_enabled(False)
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(ROOT.glob('*.py')) if not p.name.startswith('test_')}
    source['v26_base_config.json'] = hashlib.sha256((ROOT/'v26_base_config.json').read_bytes()).hexdigest()
    payload = dict(schema=1, settings=settings, plan=experiment_plan(settings), source=source,
                   runtime=dict(python=platform.python_version(), torch=torch.__version__,
                                numpy=np.__version__, pandas=pd.__version__, device='cpu',
                                machine=platform.machine(), threads=torch.get_num_threads()),
                   selection='Minimum representative factual validation scaled MSE per fit.',
                   evaluation='2022-2024 is previously inspected development, not a fresh final test.')
    signature = data.digest(payload)
    path = Path(root)/'protocol.json'
    if path.exists() and data.read_json(path)['signature'] != signature:
        raise ValueError(f'Code, settings or runtime changed. Use a NEW output directory, not {root}.')
    data.write_json(path, dict(signature=signature, **payload))
    table = pd.DataFrame(experiment_plan(settings))
    table['fits'] = len(settings['seeds'])
    table['updates_per_fit'] = settings['epochs']*settings['batches']
    csv(Path(root)/'plan.csv', table)
    print(f'{table.fits.sum()} fits, {settings["epochs"]} epochs x {settings["batches"]} updates; '
          f'CPU, seeds={settings["seeds"]}. No early stopping or performance gates.', flush=True)
    print('A grid point is an inference request, NOT a new training fit. No old notebook is required.')
    return table


class RepresentativeDataset(data.RTGDataset):
    def evaluation_pairs(self, validation=True, count=960):
        ends = self.val_ends if validation else self.train_ends
        # Every teacher spans the period, even with a small requested budget.
        per_teacher = min(len(ends), max(2, int(np.ceil(count/len(self.trajectories)))))
        fractions = (np.arange(per_teacher)+.5)/per_teacher
        return [(teacher, int(ends[min(len(ends)-1, int(f*len(ends)))]))
                for teacher in range(len(self.trajectories)) for f in fractions]


def reuse_teachers(bundle, config, settings, root):
    """Reuse matching V26 teacher arrays read-only; never write into V26."""
    signature = data.digest([data.market_signature(bundle), 'controlled',
        {k: settings[k] for k in ['teacher_iterations', 'teacher_noise', 'behavior_seeds',
                                  'teacher_signals', 'stock_cap', 'rebalance']},
        config['trajectories']['factor_utility_base_variants'],
        hashlib.sha256(Path(data.__file__).read_bytes()).hexdigest()])
    directory = ROOT/'data/outputs/lambda_rtg_v26/cache'/signature
    marker = directory/'complete.json'
    if marker.exists():
        meta = data.read_json(marker)
        if meta['signature'] == signature and all((directory/f'{data.digest(v)}.npy').exists()
                                                 for v in meta['catalog']):
            teachers = []
            for variant in meta['catalog']:
                key = data.digest(variant)
                w = np.load(directory/f'{key}.npy', mmap_mode='r', allow_pickle=False)
                if w.shape != bundle['tradable_mask'].shape:
                    raise ValueError('Teacher cache has unexpected dimensions.')
                teachers.append(dict(id=key, strategy_name='controlled', variant=variant,
                    trajectory_lambda=variant['risk_aversion'], actions=w,
                    rewards=np.sum(w*bundle['forward_returns'], axis=-1).astype(np.float32)))
            print(f'Reusing {len(teachers)} matching V26 teacher arrays read-only.', flush=True)
            return teachers
    return data.teacher_bank(bundle, config, settings, 'controlled', root)


def prepare(settings, root=OUTPUT, bundle=None, teachers=None):
    c = data.configuration()
    c['data']['asset_subset_selection_end_date'] = settings['train_cutoff']
    bundle = data.load_market(c) if bundle is None else bundle
    if teachers is None:
        teachers = reuse_teachers(bundle, c, settings, root)
    opt = dict(legacy.options(), horizon=settings['horizon'], rtg='raw', shuffle=False,
               rtg_dropout=0., context=settings['context'])
    items, codec, states, starts, ends = data.labels_and_codec(bundle, teachers, settings, opt)
    d = RepresentativeDataset(bundle, items, states, codec, starts, ends, settings, opt)
    p = dict(bundle=bundle, teachers=items, codec=codec, dataset=d)
    p['signature'] = data.digest([data.market_signature(bundle), settings,
        [data.array_digest(t['actions'], t['raw_rtg']) for t in items]])
    directory = Path(root)/'audits'
    csv(directory/'teacher_integrity.csv', data.data_audit(p))
    csv(directory/'conditional_support.csv', data.support_audit(p))
    for validation, name in [(False, 'train'), (True, 'validation')]:
        count = settings['validation_samples'] if validation else settings['train_log_samples']
        pairs = d.evaluation_pairs(validation, count)
        csv(directory/f'{name}_loss_samples.csv', pd.DataFrame([
            dict(teacher=i, endpoint=j, date=str(d.dates[j].date())) for i, j in pairs]))
    # Calibrate once on a representative TRAIN-only sample, identically for all models.
    numerator = denominator = 0.
    pairs = d.evaluation_pairs(False, settings['train_log_samples'])
    for a in range(0, len(pairs), settings['batch_size']):
        b = d.batch(pairs[a:a+settings['batch_size']], factual=True)
        w = b['action_mask'].clone(); w[..., -1] = 0
        w = .95*w/w.sum(-1, keepdim=True).clamp_min(1); w[..., -1] = .05
        comp = legacy.fixed_components(w, b); n = int(b['attention_mask'].sum())
        numerator += n*float(comp['loss']); denominator += n*float(comp['mse_loss'])
    p['mse_scale'] = max(numerator, 1e-8)/max(denominator, 1e-12)
    summary = dict(signature=p['signature'], teachers=len(items), assets=d.action_dim,
        state_dim=d.state_dim, mse_scale=p['mse_scale'], rtg='Raw sum of daily teacher returns',
        train_action_start=str(d.dates[0].date()), train_action_end=str(d.dates[d.fit_stop-1].date()),
        validation_action_start=str(d.dates[d.val_start].date()),
        validation_action_end=str(d.dates[d.val_stop-1].date()),
        development_start=settings['development_start'], development_end=settings['development_end'],
        limitations=['500 training-selected stocks plus 5% fixed cash, not the full historical universe',
                     'No costs or impact; softmax students do not enforce the teachers stock cap',
                     'Risk labels reflect forecast variance, not guaranteed realized drawdown',
                     'Shared market paths across teachers; seeds are not independent market histories'])
    path = directory/'data.json'
    if path.exists() and data.read_json(path)['signature'] != p['signature']:
        raise ValueError('Market/teacher content changed. Use a new output directory.')
    data.write_json(path, summary)
    print(f'Data ready: {len(items)} teachers, {d.action_dim} assets, '
          f'{len(d.train_ends)} training endpoints per teacher.', flush=True)
    return p


class HistoryMLP(m.AssetLevelMaskedDecisionTransformer):
    """Ordered causal lag window, same state/goal history, no temporal attention."""
    def __init__(self, state_dim, action_dim, config):
        super().__init__(state_dim, action_dim, config)
        for name in ['transformer', 'return_embed', 'time_embed', 'modality_embed', 'embed_ln']:
            delattr(self, name)
        h = self.hidden_size
        self.history_mlp = nn.Sequential(nn.Linear(self.context_length*(h+2), h),
            nn.GELU(), nn.Dropout(config['dropout']), nn.Linear(h, h), nn.GELU())

    def forward(self, states, prev_actions, returns_to_go, timesteps, attention_mask,
                action_mask, lambdas, **kwargs):
        previous = torch.zeros_like(prev_actions)
        assets = self._asset_embeddings(states, previous, action_mask)
        state, _ = self._aggregate_tokens(assets, previous, action_mask)
        x = torch.cat([state, returns_to_go, lambdas], -1)*attention_mask.unsqueeze(-1)
        # unfold returns [B, T, channels, lags]; preserve explicit lag order.
        x = F.pad(x, (0, 0, self.context_length-1, 0)).unfold(1, self.context_length, 1)
        x = x.permute(0, 1, 3, 2).reshape(states.shape[0], states.shape[1], -1)
        return self._score_assets(assets, self.history_mlp(x), previous, action_mask)


class Policy(nn.Module):
    def __init__(self, spec, prepared, settings):
        super().__init__()
        self.spec = deepcopy(spec)
        c = deepcopy(settings['model'])
        c.update(context_length=settings['context'], condition_on_previous_action=False,
                 condition_on_rtg=True, fixed_cash_weight=.05, hierarchical_cash_head=True)
        d = prepared['dataset']
        if spec['architecture'] == 'mlp':
            self.core = HistoryMLP(d.state_dim, d.action_dim, c)
        else:
            # Identical four-slot backbone in the 2x2 experiment. Disabled controls
            # are constant slots, including the FiLM route, not hidden labels.
            self.core = m.AssetLevelMaskedLambdaDecisionTransformer(
                d.state_dim, d.action_dim, c, conditioning='token_film')

    def forward(self, batch):
        goal = batch.get('model_returns_to_go', batch['returns_to_go'])
        lam = batch['lambdas']
        if not self.spec['use_rtg']: goal = torch.zeros_like(goal)
        if not self.spec['use_lambda']: lam = torch.zeros_like(lam)
        return self.core(states=batch['states'], prev_actions=torch.zeros_like(batch['prev_actions']),
            returns_to_go=goal, timesteps=batch['timesteps'], attention_mask=batch['attention_mask'],
            action_mask=batch['action_mask'], lambdas=lam)


class LabelIntervention:
    """Episode-coherent TRAIN-only controls. Normalization always stays factual."""
    def __init__(self, prepared, spec, settings):
        self.d = prepared['dataset']; self.mode = spec['corruption']; self.donors = {}
        self.rows = []
        if self.mode is None: return
        rng = np.random.default_rng(settings['shuffle_seed'])
        d = self.d
        for start in np.unique(d.starts[:d.fit_stop]):
            if self.mode == 'rtg':
                groups = list(d.by_lambda.values())
            else:
                # Preserve lambda counts within contemporaneous RTG rank strata.
                order = np.argsort([t['raw_rtg'][start] for t in d.trajectories], kind='stable')
                groups = np.array_split(order, min(settings['lambda_shuffle_bins'], len(order)//2))
            for group in groups:
                group = np.asarray(group, dtype=int)
                permutation = rng.permutation(group)
                donor = np.roll(permutation, 1)
                for target, source in zip(permutation, donor):
                    self.donors[(int(target), int(start))] = int(source)
                    old, new = d.trajectories[target], d.trajectories[source]
                    changed = (not np.isclose(old['trajectory_lambda'], new['trajectory_lambda'])
                               if self.mode == 'lambda' else not np.array_equal(
                                   old['raw_rtg'][start:d.ends[start]], new['raw_rtg'][start:d.ends[start]]))
                    self.rows.append(dict(teacher=int(target), source=int(source), episode_start=int(start),
                                          mode=self.mode, changed=changed))

    def apply(self, batch, pairs):
        if self.mode is None: return batch
        d = self.d
        for row, (teacher, step) in enumerate(pairs):
            if step >= d.fit_stop: continue
            start = int(d.starts[step]); donor = self.donors[(teacher, start)]
            begin = max(start, step-d.context_length+1); length = step-begin+1
            if self.mode == 'rtg':
                values = (d.trajectories[donor]['raw_rtg'][begin:step+1]-d.codec.mean)/d.codec.std
                batch['returns_to_go'][row, -length:, 0] = torch.as_tensor(values)
            else:
                lam = d.trajectories[donor]['trajectory_lambda']
                value = float(((np.log10(lam)-d.normalizer.lambda_mean)/d.normalizer.lambda_std).item())
                batch['lambdas'][row, -length:, 0] = value
                batch['raw_lambdas'][row, -length:, 0] = lam
        return batch


def loss(policy, batch, prepared):
    comp = legacy.fixed_components(policy(batch), batch)
    result = dict(objective=comp['mse_loss']*prepared['mse_scale'],
                  mse=comp['mse_loss'], fixed_composite=comp['loss'],
                  active_share=comp['active_share_loss'], js=comp['distribution_loss'])
    if not all(bool(torch.isfinite(x)) for x in result.values()):
        raise FloatingPointError('Nonfinite loss. Stopped rather than masking a failed fit.')
    return result


@torch.no_grad()
def evaluate_loss(policy, prepared, settings, validation=True):
    policy.eval(); d = prepared['dataset']; totals = {}; count = 0
    pairs = d.evaluation_pairs(validation, settings['validation_samples'] if validation else settings['train_log_samples'])
    for a in range(0, len(pairs), settings['batch_size']):
        batch = d.batch(pairs[a:a+settings['batch_size']], factual=True)
        terms = loss(policy, batch, prepared); n = int(batch['attention_mask'].sum())
        for key, value in terms.items(): totals[key] = totals.get(key, 0.)+n*float(value)
        count += n
    return {key: value/count for key, value in totals.items()}


def learning_rate(update, settings):
    total = settings['epochs']*settings['batches']
    warm = min(settings['warmup_epochs']*settings['batches'], max(1, total//10))
    if update < warm: return settings['learning_rate']*(update+1)/warm
    progress = (update-warm)/max(1, total-warm-1)
    return settings['minimum_lr']+.5*(settings['learning_rate']-settings['minimum_lr'])*(1+math.cos(math.pi*progress))


def run_directory(root, spec, seed):
    return Path(root)/'runs'/spec['id']/f'seed_{seed}'


def signature_for(spec, seed, prepared, settings, root):
    return data.digest([data.read_json(Path(root)/'protocol.json')['signature'], spec, seed,
                        prepared['signature'], prepared['mse_scale'], settings])


def fit(spec, seed, prepared, settings, root=OUTPUT, interrupt_after=None):
    directory = run_directory(root, spec, seed); directory.mkdir(parents=True, exist_ok=True)
    signature = signature_for(spec, seed, prepared, settings, root)
    path = directory/'checkpoint.pt'; set_seed(seed)
    policy = Policy(spec, prepared, settings)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=settings['learning_rate'],
                                 weight_decay=settings['weight_decay'], eps=1e-6)
    history = []; update = 0; best_score = float('inf'); best_state = None; selected_epoch = 0
    seconds = 0.; total = settings['epochs']*settings['batches']
    if path.exists():
        state = m._load_training_checkpoint(path, torch.device('cpu'))
        if state['signature'] != signature: raise ValueError(f'Incompatible checkpoint: {path}')
        policy.load_state_dict(state['last_state']); optimizer.load_state_dict(state['optimizer'])
        legacy.restore_rng(state['rng']); update = state['update']; history = state['history']
        best_score = state['best_score']; best_state = state['best_state']
        selected_epoch = state['selected_epoch']; seconds = state['seconds']
        del state
    before = update; started = time.perf_counter()
    intervention = LabelIntervention(prepared, spec, settings)
    if intervention.rows:
        interventions = pd.DataFrame(intervention.rows)
        csv(directory/'label_intervention.csv', interventions)
        data.write_json(directory/'label_intervention_summary.json', dict(
            mode=intervention.mode, assignments=len(interventions),
            changed_fraction=float(interventions.changed.mean()),
            interpretation='Episode-coherent TRAIN labels only; factual validation is unchanged.'))
    print(f'{spec["id"]} / seed {seed}: {"REUSE" if update == total else "TRAIN/RESUME"} '
          f'{update:,}/{total:,} optimizer updates', flush=True)

    def monitor():
        epoch = update//settings['batches']
        every = settings['validation_monitor_every']
        if not every or not update or update % settings['batches'] or epoch % every:
            return
        import joint_evaluation_v27 as evaluation
        saved_rng = legacy.rng_state()
        try:
            evaluation.evaluate_model(policy, prepared, settings, root, seed,
                period='validation', tag=f'epoch_{epoch:04d}', screen=True)
        finally: legacy.restore_rng(saved_rng)

    def checkpoint(completed=False):
        elapsed = seconds+time.perf_counter()-started
        m._atomic_torch_save(dict(signature=signature, last_state=legacy.cpu_state(policy),
            best_state=best_state, optimizer=optimizer.state_dict(), rng=legacy.rng_state(),
            update=update, history=history, best_score=best_score, selected_epoch=selected_epoch,
            seconds=elapsed, completed=completed), path)
        csv(directory/'history.csv', pd.DataFrame(history))
        data.write_json(directory/'progress.json', dict(id=spec['id'], seed=seed,
            updates=update, total_updates=total, completed=completed, seconds=elapsed,
            selected_epoch=selected_epoch, best_selection=best_score,
            parameters=sum(p.numel() for p in policy.parameters())))

    def observe():
        nonlocal best_score, best_state, selected_epoch
        saved_rng = legacy.rng_state()
        try:
            train = evaluate_loss(policy, prepared, settings, False)
            val = evaluate_loss(policy, prepared, settings, True)
        finally: legacy.restore_rng(saved_rng)
        epoch = update//settings['batches']
        if val['objective'] < best_score:
            best_score = val['objective']; best_state = legacy.cpu_state(policy); selected_epoch = epoch
        history.append(dict(epoch=epoch, updates=update, learning_rate=optimizer.param_groups[0]['lr'],
            **{'train_'+k:v for k,v in train.items()}, **{'val_'+k:v for k,v in val.items()}))
        print(f'  epoch {epoch:3d}: train MSE={train["objective"]:.6f}, '
              f'val MSE={val["objective"]:.6f}, best={selected_epoch}', flush=True)

    try:
        if not history: observe(); checkpoint()
        # An interruption may have occurred AFTER committing the epoch but
        # BEFORE completing its monitor; finish that observer before continuing.
        monitor()
        while update < total:
            policy.train(); d = prepared['dataset']
            pairs = d.training_pairs(seed, update, settings['batch_size'])
            batch = intervention.apply(d.batch(pairs), pairs)
            batch['states'] += settings['state_noise']*torch.randn_like(batch['states'])*batch['attention_mask'].unsqueeze(-1)
            for group in optimizer.param_groups: group['lr'] = learning_rate(update, settings)
            optimizer.zero_grad(set_to_none=True)
            loss(policy, batch, prepared)['objective'].backward()
            nn.utils.clip_grad_norm_(policy.parameters(), settings['gradient_clip'], error_if_nonfinite=True)
            optimizer.step(); update += 1
            epoch = update//settings['batches']
            at_epoch = update % settings['batches'] == 0
            if at_epoch and (epoch % settings['validation_every'] == 0 or update == total): observe()
            if update % settings['checkpoint_batches'] == 0 or update == total: checkpoint(update == total)
            if at_epoch and settings['validation_monitor_every'] and epoch % settings['validation_monitor_every'] == 0:
                # Observers are RNG-neutral and NEVER choose a checkpoint.
                checkpoint(update == total)
                monitor()
            if interrupt_after is not None and update >= interrupt_after:
                checkpoint(update == total); raise InterruptedError('Synthetic interruption test')
    except KeyboardInterrupt:
        print(f'Stopped. Resume from {path}; at most '
              f'{settings["checkpoint_batches"]-1} unsaved updates repeat.', flush=True)
        raise
    if before < total: checkpoint(True)
    data.write_json(directory/'summary.json', dict(id=spec['id'], seed=seed, completed=True,
        updates=update, new_updates=update-before, selected_epoch=selected_epoch,
        best_selection=best_score, selected_epoch_zero=selected_epoch == 0,
        selected_hash=legacy.state_hash(best_state), parameters=sum(p.numel() for p in policy.parameters()),
        seconds=seconds+time.perf_counter()-started))
    policy.load_state_dict(best_state); policy.eval()
    return policy


def load_policy(spec, seed, prepared, settings, root, tag='selected'):
    path = run_directory(root, spec, seed)/'checkpoint.pt'
    state = m._load_training_checkpoint(path, torch.device('cpu'))
    if state['signature'] != signature_for(spec, seed, prepared, settings, root):
        raise ValueError(f'Checkpoint provenance mismatch: {path}')
    if not state['completed']: raise RuntimeError(f'Fit not complete: {path}')
    policy = Policy(spec, prepared, settings)
    policy.load_state_dict(state['best_state' if tag == 'selected' else 'last_state'])
    return policy.eval()


def status(root=OUTPUT):
    root = Path(root)
    if not (root/'protocol.json').exists(): return pd.DataFrame()
    protocol = data.read_json(root/'protocol.json'); rows = []
    for spec in protocol['plan']:
        for seed in protocol['settings']['seeds']:
            path = run_directory(root, spec, seed)/'progress.json'
            rows.append(data.read_json(path) if path.exists() else dict(
                id=spec['id'], seed=seed, updates=0,
                total_updates=protocol['settings']['epochs']*protocol['settings']['batches'],
                completed=False, seconds=0.))
    frame = pd.DataFrame(rows)
    frame['progress_pct'] = 100*frame.updates/frame.total_updates
    return frame


def preflight(prepared, settings, root=OUTPUT):
    rows = []; d = prepared['dataset']
    pairs = d.training_pairs(42, 0, min(settings['batch_size'], 2))
    batch = d.batch(pairs, factual=True)
    for spec in experiment_plan(settings):
        set_seed(42); policy = Policy(spec, prepared, settings).eval()
        with torch.no_grad():
            base = policy(batch)
            altered = dict(batch, lambdas=batch['lambdas']+10, raw_lambdas=batch['raw_lambdas']*100)
            lambda_delta = float((base-policy(altered)).abs().max())
            altered = dict(batch, returns_to_go=batch['returns_to_go']+10)
            rtg_delta = float((base-policy(altered)).abs().max())
        if not spec['use_lambda'] and lambda_delta != 0: raise AssertionError('Hidden lambda route.')
        if not spec['use_rtg'] and rtg_delta != 0: raise AssertionError('Hidden RTG route.')
        objective = loss(policy, batch, prepared)['objective']; objective.backward()
        if not all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None):
            raise FloatingPointError('Nonfinite preflight gradients.')
        if not torch.allclose(base.sum(-1)[batch['attention_mask'].bool()], torch.ones_like(base.sum(-1)[batch['attention_mask'].bool()]), atol=1e-5):
            raise AssertionError('Invalid portfolio normalization.')
        lambda_grad = sum(float(p.grad.square().sum()) for name, p in policy.named_parameters()
                          if name.endswith(('lambda_embed.weight', 'lambda_film.weight')) and p.grad is not None)
        rows.append(dict(model=spec['id'], parameters=sum(p.numel() for p in policy.parameters()),
                         lambda_input_delta=lambda_delta, rtg_input_delta=rtg_delta,
                         lambda_embedding_gradient_norm=math.sqrt(lambda_grad), finite_gradients=True,
                         initialization='Transformer lambda routes start at zero; learning creates sensitivity.'
                         if spec['architecture'] == 'transformer' else 'MLP conditional branches use ordinary initialization.'))
    frame = pd.DataFrame(rows); csv(Path(root)/'audits/preflight.csv', frame)
    import joint_evaluation_v27 as evaluation
    csv(Path(root)/'audits/request_support.csv', evaluation.support_table(prepared, settings))
    return frame


def run_training(prepared, settings, root=OUTPUT):
    for spec in experiment_plan(settings):
        for seed in settings['seeds']:
            policy = fit(spec, seed, prepared, settings, root)
            del policy; gc.collect()
    return status(root)


def run_evaluation(prepared, settings, root=OUTPUT):
    import joint_evaluation_v27 as evaluation
    for spec in experiment_plan(settings):
        for seed in settings['seeds']:
            for tag in ['selected']+(['last'] if settings['evaluate_last'] else []):
                policy = load_policy(spec, seed, prepared, settings, root, tag)
                # Last-epoch checks are validation-only, never a second chance to
                # choose a checkpoint by development performance.
                for period in ['validation']+(['development'] if tag == 'selected' else []):
                    evaluation.evaluate_model(policy, prepared, settings, root, seed, period, tag)
                del policy; gc.collect()
    evaluation.evaluate_teachers(prepared, settings, root)
    return evaluation.summarize(root, settings)
