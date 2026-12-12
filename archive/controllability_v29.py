"""V29 manifest, atomic resumable training, status and study reporting.

Importing this module never starts an experiment. Historical source and output
directories are read-only inputs, not training prerequisites to execute again.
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
import rtg_data_v26 as data

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'data/outputs/controllability_v29'
PARENT = ROOT / 'data/outputs/lambda_rtg_v27'


def settings():
    return dict(seeds=[42, 84, 126], threads=4, parent=str(PARENT),
        real_epochs=150, real_batches=64, real_batch_size=12,
        validation_samples=960, checkpoint_batches=16, validation_every=5,
        probe_dates=24, bootstrap_resamples=500,
        toy=dict(horizon=21, episodes_per_teacher=24, validation_episodes=8,
                 evaluation_paths=128, updates=2400, batch_size=64,
                 observe_every=100, checkpoint_every=50, hidden=64, layers=2,
                 entropy_weight=.01, augmentation_fraction=.25,
                 signal_strengths=[0., .002], noises=[.005, .025],
                 fees=[0., .002], lambdas=[.05, .2, 1., 5., 20.],
                 goals=[.1, .5, .9], quality=[0., .5, 1.],
                 train_seed=29001, validation_seed=29002, test_seed=29003))


def real_plan():
    return [dict(id=name, architecture=arch, use_lambda=True, use_rtg=rtg,
                 corruption=None, budget=budget)
            for name, arch, rtg, budget in [
                ('R_lambda_state', 'transformer', False, False),
                ('R_joint_state', 'transformer', True, False),
                ('R_joint_mlp_state', 'mlp', True, False),
                ('R_budget_state', 'transformer', True, True)]]


def toy_plan():
    return [dict(id=name, architecture=arch, control=control, goal=goal,
                 augment=aug, stochastic=stochastic)
            for name, arch, control, goal, aug, stochastic in [
                ('S_lambda', 'transformer', 'lambda', 'none', False, False),
                ('S_rtg', 'transformer', 'none', 'raw', False, False),
                ('S_joint', 'transformer', 'lambda', 'raw', False, False),
                ('S_expected_oracle', 'transformer', 'lambda', 'oracle', False, False),
                ('S_expected_estimated', 'transformer', 'lambda', 'estimated', False, False),
                ('S_budget_token', 'transformer', 'budget', 'raw', False, False),
                ('S_cdt', 'transformer', 'budget', 'raw', True, True),
                ('S_cdt_no_augment', 'transformer', 'budget', 'raw', False, True),
                ('S_history_mlp', 'mlp', 'lambda', 'raw', False, False),
                ('S_current_mlp', 'current', 'lambda', 'raw', False, False)]]


def source_hashes():
    # Historical modules have transitive imports; preserve their provenance too.
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(ROOT.glob('*.py')) if not p.name.startswith('test_')}


def register(s, root=OUTPUT):
    root = Path(root).resolve()
    parent = Path(s['parent']).resolve()
    if root == parent or root in parent.parents or parent in root.parents:
        raise ValueError('V29 and historical outputs must be disjoint.')
    if not s['seeds'] or len(set(s['seeds'])) != len(s['seeds']):
        raise ValueError('Use distinct nonempty training seeds.')
    for k in ['threads', 'real_epochs', 'real_batches', 'real_batch_size',
              'validation_samples', 'checkpoint_batches', 'validation_every', 'probe_dates']:
        if int(s[k]) != s[k] or s[k] <= 0:
            raise ValueError(f'{k} must be a positive integer.')
    t = s['toy']
    for k in ['horizon', 'episodes_per_teacher', 'validation_episodes', 'evaluation_paths',
              'updates', 'batch_size', 'observe_every', 'checkpoint_every', 'hidden', 'layers']:
        if int(t[k]) != t[k] or t[k] < 1:
            raise ValueError(f'toy.{k} must be a positive integer.')
    if t['hidden'] % 4 or min(t['lambdas']) <= 0 or min(t['noises']) <= 0:
        raise ValueError('Toy width must divide four heads; lambdas/noise must be positive.')
    if len({t[k] for k in ['train_seed', 'validation_seed', 'test_seed']}) != 3:
        raise ValueError('Simulation train/validation/test market seeds must differ.')
    torch.set_num_threads(s['threads'])
    torch.backends.mha.set_fastpath_enabled(False)
    payload = dict(schema=1, settings=s, source=source_hashes(),
                   base_config=hashlib.sha256((ROOT/'v26_base_config.json').read_bytes()).hexdigest(),
                   real_plan=real_plan(), toy_plan=toy_plan(),
                   runtime=dict(python=platform.python_version(), torch=torch.__version__,
                                numpy=np.__version__, machine=platform.machine(), device='cpu'),
                   interpretation='Historical 2022-2024 is inspected development; synthetic tests use independent paths.')
    signature = data.digest(payload)
    path = root/'protocol.json'
    if path.exists() and data.read_json(path)['signature'] != signature:
        raise ValueError(f'Changed code/settings/runtime: use a new output directory, not {root}.')
    data.write_json(path, dict(signature=signature, **payload))
    frame = pd.DataFrame([
        dict(stage=stage, model=x['id'], fits=len(s['seeds']), updates_per_fit=updates)
        for stage, plan, updates in [('historical', real_plan(), s['real_epochs']*s['real_batches']),
                                    ('simulation', toy_plan(), t['updates'])] for x in plan])
    base.csv(root/'plan.csv', frame)
    print(f'{len(real_plan())*len(s["seeds"])} historical fits and '
          f'{len(toy_plan())*len(s["seeds"])} small simulation fits. No performance gates.', flush=True)
    return frame


def validate_parent(s):
    parent = Path(s['parent'])
    path = parent/'protocol.json'
    if not path.exists():
        raise FileNotFoundError(f'Restore completed V27 outputs at {parent}. Do NOT retrain V27 automatically.')
    meta = data.read_json(path)
    for name, expected in meta['source'].items():
        p = ROOT/name
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Historical source changed: {name}. Restore or explicitly investigate before reuse.')
    if not (parent/'audits/data.json').exists():
        raise FileNotFoundError(f'Restore historical data provenance: {parent}/audits/data.json')
    for model in ['B_lambda_only', 'C_joint', 'F_joint_mlp']:
        for seed in s['seeds']:
            directory = parent/'runs'/model/f'seed_{seed}'
            if not (directory/'checkpoint.pt').exists() or not (directory/'progress.json').exists():
                raise FileNotFoundError(f'Restore historical checkpoint and progress: {directory}')
            if not data.read_json(directory/'progress.json')['completed']:
                raise RuntimeError(f'Historical fit incomplete: {directory}')
            for period in ['validation', 'development']:
                evaluated = directory/f'{period}_selected'
                if not (evaluated/'metrics.csv').exists():
                    raise FileNotFoundError(f'Restore saved historical evaluation: {evaluated}/metrics.csv')
                if model == 'F_joint_mlp':
                    continue
                index_path = evaluated/'paths_index.csv'
                if not index_path.exists():
                    raise FileNotFoundError(f'Restore saved portfolio index: {index_path}')
                index = pd.read_csv(index_path)
                if index.empty or not {'path', 'scenario', 'request_type'}.issubset(index):
                    raise ValueError(f'Incomplete historical portfolio index: {index_path}')
                for relative in index['path'].unique():
                    if not (parent/relative).exists():
                        raise FileNotFoundError(f'Restore saved portfolio arrays: {parent/relative}')
    return meta


def fit(model, directory, signature, train_step, observe, total, observe_every,
        checkpoint_every, seed, learning_rate=1e-4, weight_decay=2e-4,
        interrupt_after=None):
    """Save last optimizer/RNG separately from best fixed-validation checkpoint."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=weight_decay, eps=1e-6)
    path = directory/'checkpoint.pt'; update = 0; history = []
    best = float('inf'); best_state = None; selected = 0; seconds = 0.
    if path.exists():
        saved = base.m._load_training_checkpoint(path, torch.device('cpu'))
        if saved['signature'] != signature:
            raise ValueError(f'Incompatible checkpoint: {path}')
        model.load_state_dict(saved['last_state']); optimizer.load_state_dict(saved['optimizer'])
        base.legacy.restore_rng(saved['rng'])
        update, history, best = saved['update'], saved['history'], saved['best_score']
        best_state, selected, seconds = saved['best_state'], saved['selected_update'], saved['seconds']
    else:
        base.set_seed(seed)
    before = update; start = time.perf_counter(); in_update = False
    print(f'{directory.parent.name}/{directory.name}: '
          f'{"REUSE" if update == total else "TRAIN/RESUME"} {update}/{total}', flush=True)

    def save():
        elapsed = seconds+time.perf_counter()-start
        base.m._atomic_torch_save(dict(signature=signature, update=update, history=history,
            best_score=best, best_state=best_state, selected_update=selected,
            last_state=base.legacy.cpu_state(model), optimizer=optimizer.state_dict(),
            rng=base.legacy.rng_state(), seconds=elapsed, completed=update == total), path)
        base.csv(directory/'history.csv', pd.DataFrame(history))
        data.write_json(directory/'progress.json', dict(updates=update, total_updates=total,
            completed=update == total, seconds=elapsed, best_score=best,
            selected_update=selected, new_updates=update-before))

    def measure():
        nonlocal best, best_state, selected
        rng = base.legacy.rng_state()
        try:
            model.eval(); record = observe(model)
        finally:
            base.legacy.restore_rng(rng)
        if not all(np.isfinite(v) for v in record.values()):
            raise FloatingPointError('Nonfinite fixed validation loss.')
        if record['val_loss'] < best:
            best = record['val_loss']; best_state = base.legacy.cpu_state(model); selected = update
        history.append(dict(updates=update, **record))
        print(f'  {update}/{total}: train={record["train_loss"]:.6f}, '
              f'val={record["val_loss"]:.6f}, selected={selected}', flush=True)

    try:
        if not history:
            measure(); save()
        while update < total:
            in_update = True
            model.train()
            warm = max(1, min(total//10, 640))
            lr = learning_rate*min(1., (update+1)/warm)
            if update >= warm:
                lr = learning_rate*(.1+.9*.5*(1+np.cos(np.pi*(update-warm)/max(1, total-warm))))
            for group in optimizer.param_groups: group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = train_step(model, update)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optimizer.step(); update += 1; in_update = False
            if update % observe_every == 0 or update == total: measure()
            if update % checkpoint_every == 0 or update == total: save()
            if interrupt_after is not None and update >= interrupt_after:
                save(); raise InterruptedError('Controlled interruption for resume test.')
    except KeyboardInterrupt:
        # A signal inside AdamW could leave a partially applied update. Never
        # replace the last committed checkpoint with that ambiguous state.
        if not in_update: save()
        print('Resume from the last committed checkpoint with unchanged settings. '
              'An interrupted optimizer step is not committed.', flush=True)
        raise
    if best_state is None: raise RuntimeError('No selected checkpoint.')
    model.load_state_dict(best_state); model.eval()
    return model


def status(root=OUTPUT):
    root = Path(root)
    if not (root/'protocol.json').exists(): return pd.DataFrame()
    meta = data.read_json(root/'protocol.json'); s = meta['settings']; rows = []
    for stage, plan, total in [('historical', real_plan(), s['real_epochs']*s['real_batches']),
                               ('simulation', toy_plan(), s['toy']['updates'])]:
        for spec in plan:
            for seed in s['seeds']:
                path = root/stage/spec['id']/f'seed_{seed}'/'progress.json'
                rec = data.read_json(path) if path.exists() else dict(updates=0, total_updates=total,
                                                                     completed=False, seconds=0.)
                rows.append(dict(stage=stage, model=spec['id'], seed=seed, **rec))
    frame = pd.DataFrame(rows)
    frame['progress_pct'] = frame.updates/frame.total_updates*100
    rate = frame.seconds/np.maximum(frame.updates, 1)
    frame['training_hours_remaining'] = np.where(frame.updates > 0,
        rate*(frame.total_updates-frame.updates)/3600, np.nan)
    return frame


def evidence_report(root=OUTPUT):
    root = Path(root)
    rows = []
    for question, file, caveat in [
        ('A: action-dependent state?', 'audits/task_dependencies.csv', 'Additive myopic argument excludes wealth/drawdown goals.'),
        ('B: can lambda substitute for RTG?', 'diagnostics/substitution.csv', 'Validation-selected scalar substitution, not proof of causality.'),
        ('C: skill or lucky outcomes?', 'simulation_metrics.csv', 'Synthetic independent futures are not financial evidence.'),
        ('D: preference or cost budget?', 'historical_metrics.csv', 'Budget is cumulative forecast variance, not a volatility guarantee.'),
        ('E: market-state representation?', 'historical_comparisons.csv', 'Summaries are derived causal features, not new information.'),
        ('F: teacher selection or imitation?', 'diagnostics/teacher_gap.csv', 'Hindsight bound is not deployable.'),
        ('G: intertemporal consequences?', 'simulation_metrics.csv', 'Position-cost simulator; no claim attention must win.')]:
        rows.append(dict(question=question, available=(root/file).exists(), artifact=file, limitation=caveat))
    frame = pd.DataFrame(rows); base.csv(root/'evidence.csv', frame)
    return frame
