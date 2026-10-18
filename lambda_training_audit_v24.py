"""Training-discrepancy audit and bounded three-seed interface confirmation.

The architecture, loss, sampler and optimizer are the existing implementation.
Diagnostics observe them; no auxiliary objective enforces a frontier here.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

import lambda_mechanism_v23 as v23
import masked_full_universe as m
from utils import resolve_device, set_seed


OUTPUT = Path('data/outputs/lambda_training_audit_v24')
SEEDS = [42, 84, 126]
PERIODS = dict(v23.PERIODS)
SOURCE_FILES = [
    'lambda_training_audit_v24.py', 'lambda_mechanism_v23.py',
    'masked_full_universe.py', 'lambda_mechanism_v19.py',
    'frontier_recovery.py', 'metrics.py', 'utils.py',
]
_json = v23._json
_csv = v23._csv
_hash = v23._hash


def experiment_plan(device='auto', epochs=150, batches=64):
    base = deepcopy(next(s['config'] for s in v23.experiment_plan()
                         if s['id'] == 'A2_sparse_consensus'))
    base['train'].update(device=device, epochs=epochs, max_train_batches=batches)
    base['train']['early_stopping'].update(enabled=False, min_delta=0.0)
    base['study']['output_dir'] = str(OUTPUT)
    variants = [
        ('A_zero_token_film', 'token_film', True,
         'Reproduce the unstable V23 positive control on three seeds.'),
        ('B_token_only', 'token', True,
         'Remove FiLM while retaining a separate lambda token.'),
        ('C_joint_rtg_lambda', 'return_concat', True,
         'Use the joint RTG/lambda embedding that showed an RTG response.'),
        ('D_random_token_film', 'token_film', False,
         'Change lambda-token initialization only; FiLM still starts at zero.'),
    ]
    specs = []
    for name, interface, zero, question in variants:
        c = deepcopy(base)
        c['model'].update(lambda_conditioning=interface, zero_init_lambda_conditioning=zero)
        c['study']['run_name'] = name
        specs.append(dict(id=name, config=c, seeds=SEEDS.copy(), model_type='lambda',
                          group='training_audit', parent='A_zero_token_film', question=question))
    return specs


def environment():
    return dict(python=platform.python_version(), torch=torch.__version__,
                numpy=np.__version__, pandas=pd.__version__, platform=platform.platform(),
                machine=platform.machine(), threads=torch.get_num_threads(),
                mps_available=torch.backends.mps.is_available(),
                cuda_available=torch.cuda.is_available(),
                numerics=dict(mha_fastpath=torch.backends.mha.get_fastpath_enabled(),
                    float32_matmul_precision=torch.get_float32_matmul_precision(),
                    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                    environment_flags={key: os.environ.get(key) for key in
                        ['PYTORCH_ENABLE_MPS_FALLBACK', 'PYTORCH_MPS_FAST_MATH',
                         'PYTORCH_MPS_PREFER_METAL', 'OMP_NUM_THREADS']}),
                packages={name: importlib.metadata.version(name)
                          for name in ['scipy', 'matplotlib']})


def register_protocol(plan, output=OUTPUT, audit_steps=8):
    output = Path(output)
    device = resolve_device(plan[0]['config']['train']['device'])
    env = environment()
    payload = dict(schema=1, plan=plan, audit_steps=audit_steps, periods=PERIODS,
                   sources={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in SOURCE_FILES},
                   backend=str(device), torch=env['torch'], python=env['python'],
                   numpy=env['numpy'], threads=env['threads'], machine=env['machine'],
                   numerics=env['numerics'],
                   selection='minimum existing validation score, min_delta=0; no early stopping',
                   interpretation='2022-2024 is an inspected development holdout, not a final test.')
    signature = _hash(payload)
    path = output / 'protocol.json'
    if path.exists() and json.loads(path.read_text())['signature'] != signature:
        raise ValueError(f'Code/config/backend changed. Use a new output directory, not {output}.')
    _json(path, dict(signature=signature, registered_utc=datetime.now(timezone.utc).isoformat(), **payload))
    _json(output / 'environment.json', env)
    table = v23.plan_table(plan)
    _csv(output / 'plan.csv', table)
    print(f'{int(table.fits.sum())} fits, {int((table.fits * table.updates_per_fit).sum()):,} updates; backend={device}.')
    print('All fits run their full budgets. No frontier/performance-based skips. Completed work is reused.')
    return table


def tensor_hash(values):
    digest = hashlib.sha256()
    for key, value in sorted(values.items()):
        arr = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
        arr = np.ascontiguousarray(arr)
        digest.update(str((key, arr.shape, str(arr.dtype))).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def data_audit(prepared, config, output=OUTPUT):
    """Fingerprint actual arrays, labels, normalizers and splits, not filenames."""
    d = prepared['dataset']
    train, val = v23.build_loaders(prepared, config['train'], 42)
    rows = []
    for name, loader in [('train', train), ('validation', val)]:
        steps = np.array([d.samples[i][1] for i in loader.dataset.indices])
        rows.append(dict(partition=name, windows=len(steps),
                         first_end_date=str(d.dates[steps.min()].date()),
                         last_end_date=str(d.dates[steps.max()].date())))
    train_steps = [d.samples[i][1] for i in train.dataset.indices]
    val_steps = [d.samples[i][1] for i in val.dataset.indices]
    if max(train_steps) >= min(val_steps):
        raise ValueError('Training and validation endpoints are not chronological.')
    if d.normalizer_fit_length > min(val_steps):
        raise ValueError('Normalizer includes validation observations.')
    fingerprints = {}
    for name in ['train_bundle', 'full_bundle']:
        b = prepared[name]
        fingerprints[name] = tensor_hash({k: value for k, value in b.items()
                                          if isinstance(value, np.ndarray) and value.dtype.kind != 'O'})
        fingerprints[name + '_dates_assets'] = _hash([list(map(str, b['dates'])), b['permnos']])
    fingerprints['teachers'] = [tensor_hash({k: t[k] for k in
        ['actions', 'rewards', 'returns_to_go', 'lambdas']}) for t in prepared['trajectories']]
    fingerprints['normalizer'] = tensor_hash(vars(d.normalizer))
    fingerprints['samples'] = _hash(d.samples)
    fingerprints['splits'] = _hash([list(map(int, train.dataset.indices)), list(map(int, val.dataset.indices))])
    signature = _hash(fingerprints)
    path = Path(output) / 'data_audit.json'
    if path.exists() and json.loads(path.read_text())['signature'] != signature:
        raise ValueError('Prepared data changed; refusing to combine different data in this run.')
    _json(path, dict(signature=signature, fingerprints=fingerprints,
                    normalizer_fit_length=d.normalizer_fit_length,
                    action_dim=d.action_dim, state_dim=d.state_dim,
                    trajectories=len(prepared['trajectories']),
                    limitations=['Same training-selected 500-stock subset and fixed 5% cash as V23.',
                                 'This checks pipeline identity/chronology, not complete CRSP data quality.',
                                 'Consensus teachers have no within-state, within-lambda RTG diversity.']))
    _csv(Path(output) / 'partitions.csv', pd.DataFrame(rows))
    _csv(Path(output) / 'rtg_support.csv', prepared['rtg_support'])
    return pd.DataFrame(rows)


def loss_components(model, batch, config):
    prediction = m._predict(model, batch, True)
    optional = {k: batch.get(k) for k in ['forward_returns', 'prev_actions', 'raw_lambdas',
        'ex_ante_expected_returns', 'ex_ante_idiosyncratic_variance',
        'ex_ante_factor_beta', 'ex_ante_factor_variance']}
    components = m.masked_action_loss_components(prediction, batch['actions'],
        batch['attention_mask'], batch['action_mask'], config['train']['loss_weights'], **optional)
    return prediction, components


def cpu_state(model):
    return {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}


def gradient_vector(model):
    return torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).detach().cpu().flatten()
                      for p in model.parameters()]).double()


def parameter_vector(model):
    return torch.cat([p.detach().cpu().flatten() for p in model.parameters()]).double()


def parameter_rows(model, before=None, raw=None):
    rows = []
    for name, p in model.named_parameters():
        current = p.detach().cpu().double()
        grad = None if p.grad is None else p.grad.detach().cpu().double()
        row = dict(parameter=name, weight_norm=float(current.norm()),
                   gradient_norm=0.0 if grad is None else float(grad.norm()),
                   gradient_max=0.0 if grad is None else float(grad.abs().max()),
                   has_gradient=grad is not None)
        if before is not None:
            delta = float((current - before[name].double()).norm())
            row.update(update_norm=delta, relative_update=delta / max(float(before[name].double().norm()), 1e-12),
                       preclip_gradient_norm=raw[name]['gradient_norm'])
        rows.append(row)
    return rows


@contextmanager
def deterministic_audit_mode(model, training=True):
    """Keep the training graph, but remove stochastic dropout for backend comparisons."""
    was_training = model.training
    dropouts = [(x, x.p) for x in model.modules() if isinstance(x, nn.Dropout)]
    attentions = [(x, x.dropout) for x in model.modules() if isinstance(x, nn.MultiheadAttention)]
    fastpath = torch.backends.mha.get_fastpath_enabled()
    model.train(training)
    for x, _ in dropouts:
        x.p = 0.0
    for x, _ in attentions:
        x.dropout = 0.0
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        yield
    finally:
        for x, p in dropouts:
            x.p = p
        for x, p in attentions:
            x.dropout = p
        torch.backends.mha.set_fastpath_enabled(fastpath)
        model.train(was_training)


def make_audit_fixture(prepared, config, output=OUTPUT):
    train, _ = v23.build_loaders(prepared, config['train'], 42)
    rng = m._capture_rng_state(train)
    try:
        iterator = iter(train)
        batches = [next(iterator), next(iterator)]
    finally:
        m._restore_rng_state(rng, train)
    batch_hashes = [tensor_hash(b) for b in batches]
    path = Path(output) / 'audit' / 'fixed_batches.pt'
    if path.exists():
        saved = m._load_training_checkpoint(path, torch.device('cpu'))
        if saved['hashes'] != batch_hashes:
            raise ValueError('Diagnostic batches changed. Use a new output root.')
        batches = saved['batches']
    else:
        m._atomic_torch_save(dict(batches=batches, hashes=batch_hashes), path)
    _json(path.with_suffix('.json'), dict(hashes=batch_hashes,
          shapes=[{k: list(x.shape) for k, x in b.items()} for b in batches],
          source='two factual gradient-training batches; same tensors on every backend'))
    return batches


def one_backward(config, dataset, state, batch, device, mode='train', native=False):
    model = (m.AssetLevelMaskedLambdaDecisionTransformer(
        dataset.state_dim, dataset.action_dim, config['model'],
        conditioning=config['model']['lambda_conditioning']) if native
        else v23.build_model(config, dataset, 'lambda')).to(device)
    model.load_state_dict(state)
    b = {k: x.to(device) for k, x in batch.items()}
    started = time.perf_counter()
    context = nullcontext() if mode == 'stochastic' else deterministic_audit_mode(model, training=mode == 'train')
    with context:
        prediction, components = loss_components(model, b, config)
        components['loss'].backward()
        g = gradient_vector(model)
        result = dict(loss=float(components['loss'].detach().cpu()),
                      gradient_norm=float(g.norm()), finite=bool(torch.isfinite(g).all()),
                      seconds=time.perf_counter()-started)
        rows = parameter_rows(model)
    return result, rows, prediction.detach().cpu(), g


def derivative_check(config, dataset, state, batch):
    """CPU float32 directional checks, by objective component and dominant parameter.

    Active-share is nonsmooth; multiple step sizes are evidence, not a pass/fail
    theorem. This evaluates the same scalar objective, not a surrogate gradient.
    """
    model = v23.build_model(config, dataset, 'lambda')
    model.load_state_dict(state)
    # The model explicitly casts its features to float32; keep its actual dtype.
    rows = []
    with deterministic_audit_mode(model):
        for component in ['loss', 'surrogate_loss', 'active_share_loss', 'distribution_loss']:
            model.zero_grad(set_to_none=True)
            _, losses = loss_components(model, batch, config)
            losses[component].backward()
            named = [(name, p) for name, p in model.named_parameters() if p.grad is not None]
            name, p = max(named, key=lambda pair: float(pair[1].grad.norm()))
            norm = float(p.grad.norm())
            direction = p.grad.detach().clone() / max(norm, 1e-12)
            original = p.detach().clone()
            for epsilon in [1e-2, 1e-3, 1e-4]:
                try:
                    with torch.no_grad():
                        p.copy_(original + epsilon * direction)
                        plus = float(loss_components(model, batch, config)[1][component])
                        p.copy_(original - epsilon * direction)
                        minus = float(loss_components(model, batch, config)[1][component])
                    finite_difference = (plus - minus) / (2 * epsilon)
                    rows.append(dict(component=component, parameter=name, epsilon=epsilon,
                        analytic=norm, finite_difference=finite_difference,
                        relative_error=abs(finite_difference-norm)/max(abs(norm), abs(finite_difference), 1e-8)))
                finally:
                    with torch.no_grad():
                        p.copy_(original)
    return pd.DataFrame(rows)


def matched_updates(config, dataset, state, batches, device, steps):
    model = v23.build_model(config, dataset, 'lambda').to(device)
    model.load_state_dict(state)
    tc = config['train']
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc['learning_rate'],
                                 weight_decay=tc['weight_decay'], eps=tc['adam_eps'])
    rows = []
    with deterministic_audit_mode(model):
        for step in range(steps):
            b = {k: x.to(device) for k, x in batches[step % len(batches)].items()}
            before = parameter_vector(model)
            optimizer.zero_grad(set_to_none=True)
            _, components = loss_components(model, b, config)
            components['loss'].backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), tc['grad_clip_norm'])
            if not torch.isfinite(norm):
                raise FloatingPointError('Non-finite diagnostic gradient.')
            optimizer.step()
            rows.append(dict(step=step+1, loss=float(components['loss'].detach().cpu()),
                             gradient_norm=float(norm.cpu()),
                             clip_coefficient=min(1., tc['grad_clip_norm']/(float(norm.cpu())+1e-6)),
                             update_norm=float((parameter_vector(model)-before).norm())))
    return pd.DataFrame(rows), cpu_state(model)


def run_numerical_audit(plan, prepared, output=OUTPUT, steps=8):
    """No market outcome or validation score is used to decide which fit runs."""
    root = Path(output) / 'audit'
    marker = root / 'complete.json'
    signature = _hash([plan, steps, json.loads((Path(output)/'protocol.json').read_text())['signature'],
                       json.loads((Path(output)/'data_audit.json').read_text())['signature']])
    if marker.exists():
        if json.loads(marker.read_text())['signature'] != signature:
            raise ValueError('Diagnostic signature changed.')
        if not json.loads(marker.read_text())['errors']:
            print('Reusing completed numerical audit, not rerunning updates.')
            return pd.read_csv(root / 'backward_comparison.csv')
        print('Retrying a numerical audit with recorded errors, not treating it as a success.')
    batches = make_audit_fixture(prepared, plan[0]['config'], output)
    accelerator = resolve_device(plan[0]['config']['train']['device'])
    devices = ['cpu'] + ([str(accelerator)] if accelerator.type != 'cpu' else [])
    comparisons, layers, traces, finite_differences, errors = [], [], [], [], []
    for spec in plan:
        c = spec['config']
        set_seed(42)
        initial_model = v23.build_model(c, prepared['dataset'], 'lambda')
        state = cpu_state(initial_model)
        m._atomic_torch_save(state, root / f'{spec["id"]}_initial.pt')
        print(f'Numerical audit: {spec["id"]}; identical state/batches on {devices}', flush=True)
        cpu_reference = {}
        final_cpu = None
        for device in devices:
            try:
                for index, batch in enumerate(batches):
                    for mode in ['train', 'eval']:
                        info, layer, prediction, gradient = one_backward(c, prepared['dataset'], state,
                                                                         batch, device, mode)
                        key = (index, mode)
                        if device == 'cpu':
                            cpu_reference[key] = (prediction, gradient)
                        cp, cg = cpu_reference[key]
                        native_info, _, native_prediction, native_gradient = one_backward(
                            c, prepared['dataset'], state, batch, device, mode, native=True)
                        info.update(study=spec['id'], device=device, mode=mode, batch=index,
                            weight_hash=tensor_hash(state), batch_hash=tensor_hash(batch),
                            cpu_prediction_max_error=float((prediction-cp).abs().max()),
                            cpu_gradient_relative_error=float((gradient-cg).norm()/cg.norm().clamp_min(1e-12)),
                            cpu_gradient_cosine=float(torch.nn.functional.cosine_similarity(gradient, cg, dim=0)),
                            native_wrapper_prediction_error=float((prediction-native_prediction).abs().max()),
                            native_wrapper_gradient_relative_error=float(
                                (gradient-native_gradient).norm()/native_gradient.norm().clamp_min(1e-12)),
                            native_gradient_finite=native_info['finite'])
                        comparisons.append(info)
                        layers.extend(dict(study=spec['id'], device=device, mode=mode, batch=index, **r) for r in layer)
                trace, last = matched_updates(c, prepared['dataset'], state, batches, device, steps)
                trace['study'] = spec['id']; trace['device'] = device
                if device == 'cpu':
                    final_cpu = last
                trace['final_cpu_weight_error'] = max(float((last[k]-final_cpu[k]).abs().max()) for k in last)
                traces.append(trace)
            except Exception as error:
                errors.append(dict(study=spec['id'], device=device, error=str(error), traceback=traceback.format_exc()))
                print(f'Numerical diagnostic failed: {spec["id"]} / {device}: {error}', flush=True)
        check = derivative_check(c, prepared['dataset'], state, batches[0])
        check['study'] = spec['id']; finite_differences.append(check)
        del initial_model, state
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    _csv(root/'backward_comparison.csv', pd.DataFrame(comparisons))
    _csv(root/'parameter_gradients.csv', pd.DataFrame(layers))
    _csv(root/'matched_updates.csv', pd.concat(traces, ignore_index=True) if traces else pd.DataFrame())
    _csv(root/'finite_differences.csv', pd.concat(finite_differences, ignore_index=True))
    _json(root/'errors.json', errors)
    _json(marker, dict(signature=signature, devices=devices, errors=len(errors),
        accelerator_comparison_available=len(devices)>1,
        caution='Dropout/noise disabled for paired diagnostic only; full training retains them.'))
    if errors:
        print('Some diagnostics failed. Read audit/errors.json; this is not evidence of backend equivalence.')
    return pd.DataFrame(comparisons)


def saved_checkpoint_audit(prepared, output=OUTPUT):
    """Backward probes at learned states, not just the benign initial network.

    The exact same numeric batch is used within each backend comparison. V18's
    normalization differed: these are algebra checks, not V18 backtests.
    """
    root = Path(output)/'audit'/'saved_states'
    marker = root/'complete.json'
    sources = [
        ('frozen_v18', v23.REFERENCE/'seed_42'/'training_checkpoint.pt', v23.reference_config()),
    ]
    for name in ['A0_exact_v18_replication', 'A2_sparse_consensus', 'I1_random_lambda_initialization']:
        directory = v23.OUTPUT/name/'seed_42'
        manifest = directory/'manifest.json'
        if manifest.exists():
            sources.append((name, directory/'training_checkpoint.pt', json.loads(manifest.read_text())['config']))
    source_hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else 'missing'
                     for name, path, _ in sources}
    signature = _hash([source_hashes, json.loads((Path(output)/'protocol.json').read_text())['signature']])
    if marker.exists() and json.loads(marker.read_text())['signature'] == signature:
        return pd.read_csv(root/'backward.csv')
    batch = m._load_training_checkpoint(Path(output)/'audit'/'fixed_batches.pt', torch.device('cpu'))['batches'][0]
    device = resolve_device(json.loads((Path(output)/'protocol.json').read_text())['backend'])
    devices = ['cpu'] + ([str(device)] if device.type != 'cpu' else [])
    rows, layers, derivatives, stochastic = [], [], [], []
    for name, path, config in sources:
        if not path.exists():
            rows.append(dict(study=name, status='missing', checkpoint=str(path)))
            continue
        saved = m._load_training_checkpoint(path, torch.device('cpu'))
        state = saved['best_state']
        baseline = None
        for backend in devices:
            try:
                info, layer, prediction, gradient = one_backward(config, prepared['dataset'], state, batch, backend)
                if backend == 'cpu':
                    baseline = (prediction, gradient)
                cp, cg = baseline
                rows.append(dict(study=name, device=backend, status='ok', checkpoint=str(path), **info,
                    cpu_prediction_max_error=float((prediction-cp).abs().max()),
                    cpu_gradient_relative_error=float((gradient-cg).norm()/cg.norm().clamp_min(1e-12))))
                layers.extend(dict(study=name, device=backend, **r) for r in layer)
                # Backend dropout masks need not match. These are magnitude
                # screens with normal dropout, NOT pointwise parity checks.
                for draw in range(3):
                    set_seed(4200+draw)
                    if backend == 'mps':
                        torch.mps.manual_seed(4200+draw)
                    noise_info, noise_layers, _, _ = one_backward(
                        config, prepared['dataset'], state, batch, backend, mode='stochastic')
                    stochastic.append(dict(study=name, device=backend, draw=draw,
                                           mode='normal_dropout', **noise_info))
                    layers.extend(dict(study=name, device=backend, mode='normal_dropout', draw=draw, **r)
                                  for r in noise_layers)
            except Exception as error:
                rows.append(dict(study=name, device=backend, status='error', error=str(error)))
        if name == 'A2_sparse_consensus':
            check = derivative_check(config, prepared['dataset'], state, batch)
            check['study'] = name
            derivatives.append(check)
        del saved, state
        gc.collect()
    _csv(root/'backward.csv', pd.DataFrame(rows))
    _csv(root/'parameter_gradients.csv', pd.DataFrame(layers))
    if stochastic:
        _csv(root/'stochastic_gradients.csv', pd.DataFrame(stochastic))
    if derivatives:
        _csv(root/'finite_differences.csv', pd.concat(derivatives, ignore_index=True))
    _json(marker, dict(signature=signature, source_hashes=source_hashes,
                       interpretation='Saved-weight algebra checks on common inputs; not re-training or backtesting.'))
    return pd.DataFrame(rows)


def require_numerical_integrity(initial, saved):
    """A safety check, never a frontier/validation performance gate.

    Large mismatches warrant investigation, not a claim that one backend is
    defective. Modest differences are left in the tables for interpretation.
    """
    problems = []
    for label, frame in [('initial', initial), ('saved', saved)]:
        if frame.empty:
            continue
        if 'status' in frame:
            problems.extend(f'{label}: {r.get("study")}: {r.get("error", "backward failed")}'
                            for r in frame[frame.status=='error'].to_dict('records'))
            frame = frame[frame.status=='ok']
        if frame.empty:
            continue
        bad = (~frame.finite.astype(bool)) | (frame.cpu_prediction_max_error > 1e-3) | (
            frame.cpu_gradient_relative_error > 1.0)
        if 'native_gradient_finite' in frame:
            bad |= (~frame.native_gradient_finite.astype(bool)) | (frame.native_wrapper_prediction_error > 1e-3) | (
                frame.native_wrapper_gradient_relative_error > 1.0)
        for r in frame[bad].to_dict('records'):
            problems.append(f"{label}: {r.get('study')} / {r.get('device')}: "
                            f"gradient relative error={r.get('cpu_gradient_relative_error')}")
    if problems:
        raise RuntimeError('Numerical preflight requires investigation before costly fits. '
            'No return/loss performance gate was applied. Inspect the saved audit; '
            'a separate CPU study requires TRAIN_DEVICE="cpu" and a fresh OUTPUT_DIR.\n'+'\n'.join(problems))


@torch.no_grad()
def compact_probe(model, prepared, config, device):
    small = dict(prepared)
    targets = prepared['rtg_targets']
    small['rtg_targets'] = [targets[0], targets[len(targets)//2], targets[-1]]
    frame = v23.fixed_state_probe(model, small, config, 'lambda', device, samples=6)
    rows = []
    for axis, group, values in [('lambda', 'target_rtg', 'lambda_value'),
                                 ('rtg', 'lambda_value', 'target_rtg')]:
        for (date, fixed), subset in frame.groupby(['date', group]):
            subset = subset.sort_values(values)
            lo, hi = subset.iloc[0], subset.iloc[-1]
            rows.append(dict(axis=axis, date=date, held_constant=fixed,
                action_l1=float(np.abs(np.array(hi.weights)-np.array(lo.weights)).sum()),
                forecast_return_delta=hi.forecast_return-lo.forecast_return,
                forecast_variance_delta=hi.forecast_variance-lo.forecast_variance))
    return pd.DataFrame(rows)


class TrainingObserver:
    """Read-only sparse diagnostics. Preserve RNG and model mode around probes."""

    def __init__(self, directory, prepared, config, loader, device, prior_updates=0):
        self.directory = Path(directory)
        self.prepared, self.config, self.loader, self.device = prepared, config, loader, device
        self.rows = self._restore('parameter_updates.csv', prior_updates)
        self.probes = self._restore('conditioning_history.csv', prior_updates)
        self.before = self.raw = None

    def _restore(self, name, updates):
        path = self.directory/name
        if not path.exists():
            return []
        frame = pd.read_csv(path)
        return frame[frame.updates <= updates].to_dict('records')

    def __call__(self, event, model, optimizer, epoch, updates, **kwargs):
        interval = int(self.config['train']['max_train_batches'])
        observe = updates == 1 or updates % interval == 0
        if event == 'before_step' and observe:
            self.before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
            self.raw = {r['parameter']: r for r in parameter_rows(model)}
        elif event == 'after_step' and observe:
            rows = parameter_rows(model, self.before, self.raw)
            total = sum(r['gradient_norm']**2 for r in self.raw.values())**.5
            for row in rows:
                row.update(epoch=epoch, updates=updates, total_preclip_norm=total,
                    clip_coefficient=min(1., self.config['train']['grad_clip_norm']/(total+1e-6)),
                    learning_rate=float(optimizer.param_groups[0]['lr']))
            self.rows.extend(rows)
            self.before = self.raw = None
        elif event == 'checkpoint':
            # Completion restores the selected state; do not mislabel it as the final epoch's weights.
            due = epoch % self.config['train']['validation_every_epochs'] == 0
            if not kwargs.get('completed') and (due or epoch == self.config['train']['epochs']):
                rng, training = m._capture_rng_state(self.loader), model.training
                try:
                    frame = compact_probe(model, self.prepared, self.config, self.device)
                    frame['epoch'] = epoch; frame['updates'] = updates
                    self.probes = [r for r in self.probes if r['updates'] != updates]
                    self.probes.extend(frame.to_dict('records'))
                finally:
                    model.train(training)
                    m._restore_rng_state(rng, self.loader)
            if self.rows:
                _csv(self.directory/'parameter_updates.csv', pd.DataFrame(self.rows))
            if self.probes:
                _csv(self.directory/'conditioning_history.csv', pd.DataFrame(self.probes))
            _csv(self.directory/'training_history.csv', pd.DataFrame(kwargs['history']))


def run_signature(spec, seed, output):
    return _hash([spec, seed,
        json.loads((Path(output)/'protocol.json').read_text())['signature'],
        json.loads((Path(output)/'data_audit.json').read_text())['signature']])


def fit(spec, seed, prepared, output=OUTPUT):
    c = deepcopy(spec['config']); c['seed'] = seed
    signature = run_signature(spec, seed, output)
    directory = Path(output)/spec['id']/f'seed_{seed}'
    checkpoint = directory/'training_checkpoint.pt'
    prior_updates, completed = 0, False
    if checkpoint.exists():
        saved = m._load_training_checkpoint(checkpoint, torch.device('cpu'))
        if saved['signature'] != signature:
            raise ValueError(f'Incompatible checkpoint: {checkpoint}')
        prior_updates = int(saved['history'][-1]['optimizer_updates'])
        completed = bool(saved['completed'])
        del saved
    set_seed(seed)
    device = resolve_device(c['train']['device'])
    # Explicitly seed MPS for backends where torch.manual_seed does not do so.
    if device.type == 'mps':
        torch.mps.manual_seed(seed)
    model = v23.build_model(c, prepared['dataset'], 'lambda').to(device)
    train, val = v23.build_loaders(prepared, c['train'], seed)
    _json(directory/'manifest.json', dict(signature=signature, config=c, seed=seed,
                                         device=str(device), model_type='lambda', question=spec['question']))
    tc = deepcopy(c['train'])
    tc['checkpoint'] = dict(enabled=True, resume=True, every_epochs=1,
                            path=str(checkpoint), signature=signature)
    observer = None if completed else TrainingObserver(directory, prepared, c, train, device, prior_updates)
    print(f"{spec['id']} seed {seed}: {'REUSE completed, zero updates' if completed else f'RUN/RESUME after {prior_updates} updates'}", flush=True)
    started = time.perf_counter()
    model, history = m.train_masked_model(model, train, val, tc, device, True,
        normalizer=prepared['dataset'].normalizer, training_observer=observer)
    h = pd.DataFrame(history)
    best = h.loc[h.val_selection_score.idxmin()]
    updates = int(h.iloc[-1].optimizer_updates)
    summary_path = directory/'training_summary.json'
    previous = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary = dict(study=spec['id'], seed=seed, selected_epoch=int(best.epoch),
        epochs_run=int(h.epoch.max()), updates=updates, new_updates_this_invocation=updates-prior_updates,
        reused_completed=completed, best_validation=float(best.val_fixed_loss),
        initial_validation=float(h.iloc[0].val_fixed_loss), best_selection=float(best.val_selection_score),
        parameters=sum(p.numel() for p in model.parameters()), device=str(device),
        invocation_seconds=time.perf_counter()-started,
        successful_invocation_seconds=previous.get('successful_invocation_seconds',0)+(
            0 if completed else time.perf_counter()-started))
    _csv(directory/'training_history.csv', h)
    _json(summary_path, summary)
    _csv(directory/'selected_conditioning.csv', compact_probe(model, prepared, c, device))
    return model, device


def scenarios(prepared):
    # Nine lambda points and three RTG requests at three lambdas: 27 paths total,
    # versus >100 per V23 evaluation. Preserve both rollout conventions.
    full = v23.evaluation_scenarios(prepared, 'lambda')
    targets = prepared['rtg_targets']
    wanted = [targets[0], targets[len(targets)//2], targets[-1]]
    return [s for s in full if
        (s['role'] == 'lambda_frontier' and any(np.isclose(s['lambda_value'], x) for x in v23.OLD_LAMBDAS))
        or (s['role'] == 'rtg_surface' and s['rtg_mode'] == 'annual_reset'
            and any(np.isclose(s['target_rtg'], x) for x in wanted))]


def evaluate(model, prepared, spec, seed, device, period, dates, output=OUTPUT):
    directory = Path(output)/spec['id']/f'seed_{seed}'/period
    sweep = scenarios(prepared)
    signature = _hash([run_signature(spec, seed, output), period, dates, sweep])
    marker = directory/'complete.json'
    if marker.exists():
        if json.loads(marker.read_text())['signature'] != signature:
            raise ValueError(f'Evaluation signature changed: {marker}')
        print(f'Reuse evaluation {spec["id"]} / {seed} / {period}', flush=True)
        return pd.read_csv(directory/'metrics.csv')
    started = time.perf_counter()
    dates_index, weights, returns, rtgs = v23.rollout_grid(model, prepared['full_bundle'],
        prepared['dataset'].normalizer, spec['config'], 'lambda', device, dates, sweep)
    rows, yearly = [], []
    for i, request in enumerate(sweep):
        frame = pd.DataFrame(weights[i], index=dates_index, columns=prepared['full_bundle']['permnos'])
        series = pd.Series(returns[i], index=dates_index)
        factors = v23.v19.factor_policy_series(frame, prepared['full_bundle'])
        rows.append(dict(study=spec['id'], seed=seed, period=period, **request,
            **v23.compute_performance_metrics(series), **v23.compute_policy_diagnostics(frame),
            forecast_return=float(factors.expected_return.mean()),
            forecast_variance=float(factors.variance.mean())))
        for year, part in series.groupby(series.index.year):
            yearly.append(dict(study=spec['id'], seed=seed, period=period, year=year, **request,
                               **v23.compute_performance_metrics(part)))
    metrics = pd.DataFrame(rows)
    _csv(directory/'metrics.csv', metrics)
    _csv(directory/'yearly_metrics.csv', pd.DataFrame(yearly))
    _csv(directory/'lambda_sensitivity.csv', v23._order_table(
        metrics[metrics.role=='lambda_frontier'], 'lambda_value', ['rtg_mode']))
    _csv(directory/'rtg_sensitivity.csv', v23._order_table(
        metrics[metrics.role=='rtg_surface'], 'target_rtg', ['rtg_mode','lambda_value']))
    # A marker is written only after the portfolio export finishes successfully.
    with (directory/'rollouts.npz.tmp').open('wb') as file:
        np.savez_compressed(file, weights=weights, returns=returns, rtgs=rtgs,
            dates=dates_index.to_numpy(dtype='datetime64[D]').astype(str),
            assets=np.asarray(prepared['full_bundle']['permnos']).astype(str),
            scenarios=np.array([json.dumps(s) for s in sweep]))
    (directory/'rollouts.npz.tmp').replace(directory/'rollouts.npz')
    _json(marker, dict(signature=signature, seconds=time.perf_counter()-started,
                       scenarios=len(sweep), observations=len(dates_index)))
    return metrics


def run_training(plan, prepared, output=OUTPUT):
    """Train and validate every seed, including negative results, before development evaluation."""
    for spec in plan:
        for seed in spec['seeds']:
            directory = Path(output)/spec['id']/f'seed_{seed}'
            model = None
            try:
                _json(directory/'status.json', dict(status='training'))
                model, device = fit(spec, seed, prepared, output)
                _json(directory/'status.json', dict(status='trained'))
                evaluate(model, prepared, spec, seed, device, 'validation_2021', PERIODS['validation_2021'], output)
                _json(directory/'status.json', dict(status='validated'))
            except Exception as error:
                _json(directory/'status.json', dict(status='error', error=str(error), traceback=traceback.format_exc()))
                print(f'ERROR {spec["id"]}/{seed}: {error}; recorded, continuing other fits.', flush=True)
            finally:
                del model
                gc.collect()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
    return status_table(plan, output)


def run_development(plan, prepared, output=OUTPUT):
    """No fitting, no selection and no performance gate in this phase."""
    for spec in plan:
        for seed in spec['seeds']:
            directory = Path(output)/spec['id']/f'seed_{seed}'
            checkpoint = directory/'training_checkpoint.pt'
            model = None
            try:
                if not checkpoint.exists():
                    raise FileNotFoundError('No trained checkpoint; complete the training phase first.')
                saved = m._load_training_checkpoint(checkpoint, torch.device('cpu'))
                if not saved['completed'] or saved['signature'] != run_signature(spec, seed, output):
                    raise ValueError('Missing, incomplete or incompatible fit; not silently retraining.')
                device = resolve_device(spec['config']['train']['device'])
                model = v23.build_model(spec['config'], prepared['dataset'], 'lambda').to(device)
                model.load_state_dict(saved['best_state'])
                del saved
                evaluate(model, prepared, spec, seed, device, 'development_2022_2024',
                         PERIODS['development_2022_2024'], output)
            except Exception as error:
                _json(directory/'development_error.json', dict(error=str(error), traceback=traceback.format_exc()))
                print(f'Development evaluation failed for {spec["id"]}/{seed}: {error}', flush=True)
            finally:
                del model
                gc.collect()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
    return status_table(plan, output)


def status_table(plan, output=OUTPUT):
    rows = []
    for spec in plan:
        for seed in spec['seeds']:
            d = Path(output)/spec['id']/f'seed_{seed}'
            status = json.loads((d/'status.json').read_text()) if (d/'status.json').exists() else {'status':'pending'}
            row = dict(study=spec['id'], seed=seed, **status)
            for period in PERIODS:
                row[period] = (d/period/'complete.json').exists()
            rows.append(row)
    frame = pd.DataFrame(rows)
    _csv(Path(output)/'status.csv', frame)
    return frame.drop(columns='traceback', errors='ignore')


def evidence_tables(plan, output=OUTPUT):
    root = Path(output)
    metrics, summaries, endpoints, rtg_rows = [], [], [], []
    for spec in plan:
        for seed in spec['seeds']:
            d = root/spec['id']/f'seed_{seed}'
            if (d/'training_summary.json').exists():
                summaries.append(json.loads((d/'training_summary.json').read_text()))
            for period in PERIODS:
                if not (d/period/'complete.json').exists():
                    continue
                f = pd.read_csv(d/period/'metrics.csv')
                metrics.append(f)
                for mode, block in f[f.role=='lambda_frontier'].groupby('rtg_mode'):
                    block = block.sort_values('lambda_value')
                    low, high = block.iloc[0], block.iloc[-1]
                    endpoints.append(dict(study=spec['id'], seed=seed, period=period, rtg_mode=mode,
                        return_delta=high.annualized_return-low.annualized_return,
                        volatility_delta=high.annualized_volatility-low.annualized_volatility,
                        drawdown_delta=high.max_drawdown-low.max_drawdown,
                        low_lambda_return=low.annualized_return, high_lambda_return=high.annualized_return,
                        risk_order_fraction=float((np.diff(block.annualized_volatility) <= 1e-10).mean())))
                for lam, block in f[f.role=='rtg_surface'].groupby('lambda_value'):
                    supported = block[block.request_in_training_range.astype(str).str.lower()=='true'].sort_values('target_rtg')
                    count = len(supported)
                    rtg_rows.append(dict(study=spec['id'], seed=seed, period=period, lambda_value=lam,
                        supported_requests=count,
                        supported_return_delta=(supported.iloc[-1].annualized_return-supported.iloc[0].annualized_return)
                            if count >= 2 else np.nan,
                        return_order_fraction=float((np.diff(supported.annualized_return) >= -1e-10).mean())
                            if count >= 2 else np.nan))
    tables = dict(metrics=pd.concat(metrics, ignore_index=True) if metrics else pd.DataFrame(),
                  training=pd.DataFrame(summaries), endpoints=pd.DataFrame(endpoints),
                  rtg_supported=pd.DataFrame(rtg_rows))
    if summaries:
        training = tables['training']
        aggregate = training.groupby('study').agg(
            completed_seeds=('seed', 'nunique'), validation_mean=('best_selection', 'mean'),
            validation_std=('best_selection','std'), validation_worst=('best_selection','max'),
            initial_loss_mean=('initial_validation','mean'), selected_loss_mean=('best_validation','mean'),
            selected_epoch_min=('selected_epoch','min'), selected_epoch_max=('selected_epoch','max'))
        expected = {s['id']:len(s['seeds']) for s in plan}
        aggregate['all_planned_seeds'] = [row.completed_seeds == expected[index] for index,row in aggregate.iterrows()]
        if endpoints:
            val = tables['endpoints'].query("period == 'validation_2021' and rtg_mode == 'legacy_carry'")
            control = val.groupby('study').agg(validation_vol_gap_mean=('volatility_delta','mean'),
                validation_vol_gap_worst=('volatility_delta','max'), validation_risk_order_min=('risk_order_fraction','min'))
            aggregate = aggregate.join(control)
        # Descriptive comparison only: a smaller imitation score alone is not a declaration of useful control.
        tables['validation_comparison'] = aggregate.sort_values('validation_mean').reset_index()
    for name, frame in tables.items():
        _csv(root/'summary'/f'{name}.csv', frame)
    return tables


def bootstrap_endpoints(plan, output=OUTPUT, resamples=500):
    from frontier_recovery import paired_endpoint_block_bootstrap
    rows = []
    for spec in plan:
        for seed in spec['seeds']:
            directory = Path(output)/spec['id']/f'seed_{seed}'/'development_2022_2024'
            if not (directory/'complete.json').exists():
                continue
            path = directory/'endpoint_bootstrap.csv'
            if path.exists():
                saved = pd.read_csv(path)
                if (saved.resamples == resamples).all():
                    rows.append(saved)
                    continue
            with np.load(directory/'rollouts.npz') as archive:
                requests = [json.loads(s) for s in archive['scenarios']]
                dates = pd.to_datetime(archive['dates'])
                per_mode = []
                for mode in ['legacy_carry', 'annual_reset']:
                    results = [dict(family='lambda_dt', lambda_value=s['lambda_value'],
                                    daily_returns=pd.Series(archive['returns'][i], index=dates))
                               for i,s in enumerate(requests) if s['role']=='lambda_frontier' and
                               s['rtg_mode']==mode and s['lambda_value'] in [.05,20.]]
                    for block in [21,63]:
                        f = paired_endpoint_block_bootstrap({'results_by_seed':{seed:results}},
                                                            resamples=resamples, block_length=block)
                        f['study']=spec['id']; f['rtg_mode']=mode
                        per_mode.append(f)
                frame = pd.concat(per_mode, ignore_index=True)
                _csv(path, frame); rows.append(frame)
    result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    _csv(Path(output)/'summary'/'endpoint_bootstrap.csv', result)
    return result


def reference_metrics():
    """Previously saved results, explicitly historical; no fitting or inference."""
    frames = []
    for period in PERIODS:
        stage = 'confirmation_validation_2021' if period=='validation_2021' else 'locked_test_2022_2024'
        path = v23.REFERENCE/stage/'lambda_metrics.csv'
        if not path.exists():
            continue
        f = pd.read_csv(path)
        f['study']='V18_saved_reference'; f['period']=period
        f['role']='lambda_frontier'; f['rtg_mode']='legacy_carry'
        frames.append(f)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def save_figure(fig, name, output):
    directory = Path(output)/'plots'; directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory/f'{name}.pdf', bbox_inches='tight')
    plt.show()
    plt.close(fig)


def plot_optimization(plan, output=OUTPUT):
    for spec in plan:
        fig, axes = plt.subplots(1,4,figsize=(20,4),layout='constrained')
        for seed in spec['seeds']:
            d = Path(output)/spec['id']/f'seed_{seed}'
            if not (d/'training_history.csv').exists():
                continue
            h = pd.read_csv(d/'training_history.csv')
            for col, style in [('train_fixed_loss','-'), ('val_fixed_loss','--')]:
                valid = h[['optimizer_updates',col]].dropna()
                axes[0].plot(valid.optimizer_updates,valid[col],style,label=f'{seed} {col}')
            valid = h[['optimizer_updates','train_gradient_norm']].dropna()
            axes[1].plot(valid.optimizer_updates,valid.train_gradient_norm,label=str(seed))
            if (d/'parameter_updates.csv').exists():
                f = pd.read_csv(d/'parameter_updates.csv')
                subset = f[f.parameter.str.contains('lambda')]
                norms = subset.groupby('updates').update_norm.apply(lambda x:float(np.linalg.norm(x)))
                axes[2].plot(norms.index,norms,label=str(seed))
            if (d/'conditioning_history.csv').exists():
                f = pd.read_csv(d/'conditioning_history.csv')
                for axis, style in [('lambda','-'),('rtg','--')]:
                    b = f[f.axis==axis].groupby('updates').action_l1.mean()
                    axes[3].plot(b.index,b,style,label=f'{seed} {axis}')
        for ax,title in zip(axes,['Fixed train / validation loss','Pre-clip gradient norm',
                                  'Lambda parameter update norm','Fixed-state action L1']):
            ax.set(title=title,xlabel='optimizer updates'); ax.grid(alpha=.2)
            if ax.lines:
                ax.legend(fontsize=6)
        axes[1].set_yscale('log'); axes[2].set_yscale('symlog',linthresh=1e-8)
        fig.suptitle(spec['id'])
        save_figure(fig, f'optimization_{spec["id"]}', output)


def plot_numerics(output=OUTPUT):
    path = Path(output)/'audit'/'matched_updates.csv'
    if not path.exists() or path.stat().st_size < 3:
        return
    f = pd.read_csv(path)
    fig, axes = plt.subplots(1,3,figsize=(16,4),layout='constrained')
    for (study,device), b in f.groupby(['study','device']):
        for ax,col in zip(axes,['loss','gradient_norm','update_norm']):
            ax.plot(b.step,b[col],'o-',ms=3,label=f'{study} {device}')
    for ax,title in zip(axes,['Matched-batch diagnostic loss','Raw gradient norm','Actual AdamW update norm']):
        ax.set(title=title,xlabel='diagnostic update');ax.grid(alpha=.2)
    axes[1].set_yscale('log');axes[0].legend(fontsize=6)
    save_figure(fig,'matched_backend_updates',output)


def plot_frontiers(metrics, period, output=OUTPUT, mode='legacy_carry'):
    frames = [metrics] if not metrics.empty else []
    reference = reference_metrics()
    if not reference.empty:
        frames.append(reference)
    if not frames:
        return
    f = pd.concat(frames,ignore_index=True)
    f = f[(f.period==period)&(f.role=='lambda_frontier')&(f.rtg_mode==mode)]
    fig, axes = plt.subplots(1,4,figsize=(20,4),layout='constrained')
    columns = ['annualized_return','annualized_volatility','max_drawdown','avg_effective_assets']
    for study, b in f.groupby('study'):
        for ax, column in zip(axes, columns):
            if column not in b:
                continue
            stats = b.groupby('lambda_value')[column].agg(['mean','std'])
            line, = ax.plot(stats.index,stats['mean'],'o-',ms=3,label=study)
            ax.fill_between(stats.index,stats['mean']-stats['std'].fillna(0),
                            stats['mean']+stats['std'].fillna(0),alpha=.12,color=line.get_color())
    for ax,title in zip(axes,['Return','Volatility','Max drawdown','Effective assets']):
        ax.set(title=title,xscale='log',xlabel='lambda');ax.grid(alpha=.2)
    axes[0].legend(fontsize=6)
    fig.suptitle(f'{period}: seed mean +/- SD (not CI); V18 is the saved historical reference')
    save_figure(fig,f'four_panel_{period}_{mode}',output)
    fig, ax = plt.subplots(figsize=(9,6),layout='constrained')
    for study,b in f.groupby('study'):
        means = b.groupby('lambda_value')[['annualized_return','annualized_volatility']].mean()
        line, = ax.plot(means.annualized_volatility,means.annualized_return,'o-',ms=4,label=study)
        for _, one in b.groupby('seed'):
            one=one.sort_values('lambda_value')
            ax.plot(one.annualized_volatility,one.annualized_return,color=line.get_color(),alpha=.2,lw=.8)
    ax.set(xlabel='Annualized volatility',ylabel='Annualized return',
           title=f'{period}: thick means, thin individual seeds; not a proven efficient frontier')
    ax.grid(alpha=.2);ax.legend(fontsize=7)
    save_figure(fig,f'risk_return_{period}_{mode}',output)


def plot_rtg(metrics, period, output=OUTPUT):
    if metrics.empty:
        return
    f = metrics[(metrics.period==period)&(metrics.role=='rtg_surface')]
    for study, b in f.groupby('study'):
        fig, axes = plt.subplots(1,3,figsize=(16,4),layout='constrained')
        for ax, (lam, group) in zip(axes,b.groupby('lambda_value')):
            for seed, one in group.groupby('seed'):
                one=one.sort_values('target_rtg')
                line, = ax.plot(one.target_rtg,one.annualized_return,'--',label=str(seed),alpha=.6)
                supported=one.request_in_training_range.astype(str).str.lower()=='true'
                ax.scatter(one.loc[supported,'target_rtg'],one.loc[supported,'annualized_return'],color=line.get_color())
                ax.scatter(one.loc[~supported,'target_rtg'],one.loc[~supported,'annualized_return'],marker='x',color=line.get_color())
            ax.set(title=f'lambda={lam:g}',xlabel='Requested annual arithmetic RTG',ylabel='Realized CAGR')
            ax.grid(alpha=.2);ax.legend(title='seed',fontsize=7)
        fig.suptitle(f'{study} / {period}: x = outside marginal training range; annual reset')
        save_figure(fig,f'rtg_{study}_{period}',output)


def next_step_table():
    return pd.DataFrame([
        (1,'Numerical/restart reproducibility','This notebook: matched backends, learned-state gradients, MPS RNG and clipping/update traces.',
         'Backend agreement is not guaranteed; inspect CPU/MPS differences before choosing a backend.'),
        (2,'Bounded architecture selection','This notebook: 4 interfaces/initializations x 3 seeds; same width 160, depth 3.',
         'Next: width/depth search around a numerically healthy, reproducible interface.'),
        (3,'Training and objective alignment','This notebook: full update budgets, fixed logs, exact minimum validation selection.',
         'Next: matched budget extensions if still improving; imitation vs scaled utility objective.'),
        (4,'Data and teacher quality','This notebook: exact data identity, chronology and RTG support audit only.',
         'Next: total-return/delisting and concentration audit; diverse causal teachers at each lambda.'),
        (5,'Independent RTG control','This notebook: fixed-state and closed-loop RTG probes across every seed.',
         'Not causal proof. Next: factual/no/constant/within-lambda-shuffled RTG on diverse teachers.'),
        (6,'Lambda mechanism','This notebook: distinguish gradient/update collapse from successful teacher-to-policy transfer.',
         'Next: real/shuffled/constant/reversed labels and regularizer controls around a working baseline.'),
        (7,'Theory and scope','Teacher monotonicity and a student approximation bound are stated in the notebook.',
         'Next: connect measured errors to ordering margins; controlled synthetic market and related-work comparison.'),
    ], columns=['priority','question','covered_now','unresolved_and_next'])
