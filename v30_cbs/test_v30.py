from copy import deepcopy
import os
from pathlib import Path
import tempfile
import subprocess
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

import runtime as rt
import simulation as sim
from evaluation import fit_gate, save_evaluation, load_shard, write_shard, support_from_neighbors
from training import device_setup, fit, evaluate


@pytest.fixture(scope='session', autouse=True)
def headless_fonts(tmp_path_factory):
    # macOS system_profiler can hang in a sandbox. Use bundled/system font files,
    # not that hardware inventory subprocess, for these tests only.
    os.environ['MPLCONFIGDIR'] = str(tmp_path_factory.mktemp('matplotlib'))
    original = subprocess.check_output
    def bounded(args, *positional, **kwargs):
        if args[0] == 'system_profiler':
            raise OSError('Skip hardware font inventory in the test sandbox.')
        return original(args, *positional, **kwargs)
    with patch.object(subprocess, 'check_output', bounded):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot
    device_setup('cpu', 1)
    yield


def tiny():
    c = deepcopy(rt.read(rt.ROOT/'config.json'))
    c['seeds'] = [42]
    c['simulation'].update(assets=3, horizon=5, context=3, train_episodes=10, validation_episodes=4,
        gate_fit_histories=8, gate_tune_histories=3, evaluation_histories=4,
        futures_per_history=2, epochs=2, batches=2, batch_size=2,
        validation_every=1, validation_samples=4, hidden_size=8, layers=1)
    c['runtime'].update(threads=1, checkpoint_updates=1, inference_batch_size=8)
    c['gate'].update(bootstrap_resamples=10, random_gate_repetitions=2, neighbor_count=3)
    return c


def test_plan_and_chronology():
    c = rt.read(rt.ROOT/'config.json')
    rt.validate_config(c)
    assert len(rt.tasks(c)) == 24
    c['historical']['gate_fit'][0] = '2015-01-01'
    with pytest.raises(ValueError):
        rt.validate_config(c)


def test_fail_closed_gpu_guard(monkeypatch):
    for name in ['CUDA_VISIBLE_DEVICES', 'JOB_ID', 'V30_ALLOCATION_EVIDENCE', 'V30_DIRECT_AUTHORIZATION']:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError):
        rt.gpu_guard('cuda', 'scheduler')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-a')
    monkeypatch.setenv('JOB_ID', '123')
    with pytest.raises(RuntimeError):
        rt.gpu_guard('cuda', 'scheduler')
    monkeypatch.setenv('V30_ALLOCATION_EVIDENCE', 'Test-only allocator mapping')
    rt.gpu_guard('cuda', 'scheduler')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1')
    with pytest.raises(RuntimeError):
        rt.gpu_guard('cuda', 'scheduler')


def test_lock_and_completion(tmp_path):
    with rt.lock(tmp_path/'lock'):
        with pytest.raises(RuntimeError):
            with rt.lock(tmp_path/'lock'):
                pass
    (tmp_path/'artifact').write_text('original')
    rt.mark_complete(tmp_path, 'x', [tmp_path/'artifact'])
    assert rt.complete(tmp_path, 'x')
    (tmp_path/'artifact').write_text('changed')
    with pytest.raises(RuntimeError):
        rt.complete(tmp_path)


def test_same_observed_history_independent_futures():
    start = sim.history(3, 5)
    a, b = sim.future(start, 10, 5), sim.future(start, 11, 5)
    np.testing.assert_array_equal(a['states'][0], b['states'][0])
    assert not np.array_equal(a['returns'], b['returns'])
    changed = deepcopy(start)
    changed['regime']['drift'] = 100
    np.testing.assert_array_equal(sim.future(changed, 10, 5)['states'][0], a['states'][0])
    w = sim.teachers(a, [.05, 1, 20], 6)
    np.testing.assert_allclose(w.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(w[..., -1], .05)


def test_conditional_support_does_not_promise_extreme_goals():
    x = np.arange(20)[:, None]/20
    labels = np.ones((20, 2))*.03
    cfg = tiny()['gate']
    assert support_from_neighbors(x, labels, [.5], .03, cfg)
    assert not support_from_neighbors(x, labels, [50], .03, cfg)
    assert not support_from_neighbors(x, labels, [.5], 1, cfg)


def test_gate_never_uses_evaluation_outcomes():
    rng = np.random.default_rng(3)
    rows = []
    for split in ['gate_fit', 'gate_tune', 'evaluation']:
        for group in range(10):
            for lam in [.05, 1, 20]:
                for fork in range(2):
                    rows.append(dict(split=split, group=f'{split}_{group}', lambda_value=lam,
                        goal_fraction=.5, requested=.03, supported=True, fork=fork,
                        x=[group/10, .15, 0, .2, .5]))
    frame = pd.DataFrame(rows)
    y = np.stack(frame.x)[:, 0]*.1-.04+rng.normal(0, .001, len(frame))
    a = fit_gate(frame, y, tiny())
    y[frame.split == 'evaluation'] = 100
    b = fit_gate(frame, y, tiny())
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert a[2] == b[2]


def test_training_resume_exact_and_disabled_rtg(tmp_path):
    c = tiny()
    device = device_setup('cpu', 1)
    sim.prepare(c, tmp_path, 's')
    engine = sim.Simulation(c, tmp_path, 's')
    task = next(t for t in rt.tasks(c) if t['domain'] == 'simulation' and t['control'] == 'joint')
    assert fit(engine, task, tmp_path/'full', 's', device, c['runtime'])
    assert not fit(engine, task, tmp_path/'resumed', 's', device, c['runtime'], max_updates=1)
    assert fit(engine, task, tmp_path/'resumed', 's', device, c['runtime'])
    a = torch.load(tmp_path/'full/fits'/task['id']/'last.pt', weights_only=False)
    b = torch.load(tmp_path/'resumed/fits'/task['id']/'last.pt', weights_only=False)
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
    assert a['history'] == b['history']
    for architecture in ['transformer', 'mlp']:
        model = engine.policy(dict(task, control='lambda', architecture=architecture)).eval()
        batch = engine.batch(42, 0)
        with torch.no_grad():
            pred = model(batch)
            batch['returns_to_go'] += 100
            torch.testing.assert_close(pred, model(batch), atol=0, rtol=0)


def test_simulation_full_pipeline_and_completed_reuse(tmp_path):
    from evaluation import report
    c = tiny()
    device = device_setup('cpu', 1)
    sim.prepare(c, tmp_path, 's')
    engine = sim.Simulation(c, tmp_path, 's')
    for task in rt.tasks(c):
        if task['domain'] != 'simulation' or task['architecture'] != 'transformer':
            continue
        assert fit(engine, task, tmp_path, 's', device, c['runtime'])
        evaluate(engine, task, tmp_path, 's', device)
        evaluate(engine, task, tmp_path, 's', device)
    destination = report(c, tmp_path, 's')
    assert rt.complete(destination, 's')
    coverage = rt.read(destination/'coverage.json')
    assert len(coverage['included']) == 1 and len(coverage['missing']) == 3
    metrics = pd.read_csv(destination/'metrics.csv')
    assert {'lambda_only', 'always_joint', 'learned_gate'}.issubset(set(metrics.controller))
    assert np.isfinite(metrics.utility).all()
    assert (destination/'simulation_lambda_curves.png').exists()


def test_historical_adapter_and_causal_features(tmp_path):
    from historical import base, data, Historical, causal_features
    c = tiny()
    c['historical'].update(horizon=4, context=3, assets=5, batch_size=2, validation_samples=20)
    s = base.default_settings()
    s.update(c['historical'], development_start=c['historical']['gate_fit'][0], development_end='2024-12-31')
    s['model'].update(hidden_size=16, n_layer=1, n_head=2, asset_hidden_size=8, asset_score_hidden_size=8)
    dates = pd.DatetimeIndex([d for year in range(2012, 2025) for d in pd.bdate_range(f'{year}-01-04', periods=16)])
    rng = np.random.default_rng(3)
    n, assets = len(dates), 6
    r = rng.normal(.0003, .01, (n, assets)).astype(np.float32)
    r[:, -1] = .02/252
    bundle = dict(dates=dates, permnos=list(map(str, range(5)))+['CASH'],
        states=rng.normal(size=(n, assets*3)).astype(np.float32), returns=r,
        forward_returns=np.roll(r, -1, axis=0), tradable_mask=np.ones_like(r),
        ex_ante_expected_returns=np.full_like(r, .06),
        ex_ante_idiosyncratic_variance=np.full_like(r, .02),
        ex_ante_factor_beta=np.ones_like(r), ex_ante_factor_variance=np.full(n, .02, np.float32))
    teachers = []
    for lam in c['lambda_grid']:
        for j in range(2):
            w = data.fixed_cash(rng.uniform(.01, 1, r.shape), bundle['tradable_mask']).astype(np.float32)
            teachers.append(dict(id=f'{lam}_{j}', strategy_name='test', variant={}, trajectory_lambda=lam,
                                 actions=w, rewards=(w*bundle['forward_returns']).sum(-1)))
    p = base.prepare(s, tmp_path, bundle=bundle, teachers=teachers)
    engine = object.__new__(Historical)
    engine.config, engine.settings, engine.p, engine.d = c, s, p, p['dataset']
    task = next(t for t in rt.tasks(c) if t['domain'] == 'historical' and t['control'] == 'joint')
    model = engine.policy(task).eval()
    engine.loss(model, engine.batch(42, 0)).backward()
    with torch.no_grad():
        engine.evaluation(model, torch.device('cpu'), tmp_path/'evaluation')
    records = pd.DataFrame(rt.read(tmp_path/'evaluation/records.json'))
    assert set(records.split) == {'gate_fit', 'gate_tune', 'evaluation'}
    first = causal_features(bundle, [30])
    bundle['returns'][31:] *= 100
    bundle['forward_returns'] *= -100
    np.testing.assert_array_equal(first, causal_features(bundle, [30]))
    assert np.all(p['dataset'].ends[:p['dataset'].fit_stop] <= p['dataset'].fit_stop)


def test_evaluation_resume_shards_identically(tmp_path, monkeypatch):
    import evaluation as evidence
    c = tiny()
    c['simulation'].update(gate_fit_histories=2, gate_tune_histories=1, evaluation_histories=1)
    sim.prepare(c, tmp_path, 's')
    engine = sim.Simulation(c, tmp_path, 's')
    task = next(t for t in rt.tasks(c) if t['domain'] == 'simulation' and t['control'] == 'joint')
    policy = engine.policy(task).eval()
    with torch.no_grad():
        engine.evaluation(policy, torch.device('cpu'), tmp_path/'full')
    original = evidence.write_shard
    def pause_after_first(*args):
        original(*args)
        engine.deadline = 0
    monkeypatch.setattr(evidence, 'write_shard', pause_after_first)
    with torch.no_grad(), pytest.raises(rt.PauseRun):
        engine.evaluation(policy, torch.device('cpu'), tmp_path/'resume')
    assert not (tmp_path/'resume/paths.npz').exists()
    monkeypatch.setattr(evidence, 'write_shard', original)
    engine.deadline = float('inf')
    with torch.no_grad():
        engine.evaluation(policy, torch.device('cpu'), tmp_path/'resume')
    assert rt.read(tmp_path/'full/records.json') == rt.read(tmp_path/'resume/records.json')
    with np.load(tmp_path/'full/paths.npz') as a, np.load(tmp_path/'resume/paths.npz') as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
