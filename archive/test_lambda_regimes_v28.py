"""Synthetic tests only: no WRDS download or financial research training."""
from copy import deepcopy
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import lambda_regimes_v28 as v
import regime_evaluation_v28 as e
import lambda_rtg_v27 as base
import joint_evaluation_v27 as old
import rtg_data_v26 as data
from test_lambda_rtg_v27 import fixture as parent_fixture


def fixture():
    b, teachers, training = parent_fixture()
    # The older synthetic fixture aliases these arrays; real market bundles do
    # not. Separate them so a future-outcome intervention is not an input edit.
    b['returns'] = b['returns'].copy()
    b['forward_returns'] = b['forward_returns'].copy()
    training.update(teacher_signals=['factor'], teacher_noise=[0.], behavior_seeds=[17, 29],
                    teacher_iterations=3, rebalance=3, stock_cap=.3, bootstrap_blocks=[2, 4])
    for i, t in enumerate(teachers):
        t['variant'] = dict(signal='factor', noise=0., behavior_seed=[17, 29][i % 2],
                            risk_aversion=t['trajectory_lambda'])
    settings = dict(training=training, trend_window=3, volatility_window=3, volatility_quantile=.67,
        diagnostic_lambdas=[.05, 1., 20.], diagnostic_goals=[.1, .5, .9], support_min_episodes=2,
        forecast_horizon=2, forecast_min_dates=6, forecast_fold_sessions=10,
        forecast_inner_dates=3, forecast_stride=1, forecast_assets_per_date=5,
        ridge_alphas=[.1, 1.], learned_shares=[.5], quality_min_episodes=2,
        quality_strength=1., quality_bounds=[.5, 2.], evaluation_checkpoint_steps=3,
        evaluation_chunk_size=8, risk_budgets=[.12, .3], seed=2801)
    return b, teachers, settings


def prepare(root):
    b, t, s = fixture()
    p = base.prepare(s['training'], Path(root)/'prepared', b, t)
    data.write_json(Path(root)/'protocol.json', dict(signature='synthetic-only'))
    return p, s


def complete_parent(root):
    b, t, s = fixture(); base.register(s['training'], root)
    p = base.prepare(s['training'], root, b, t)
    for spec in base.experiment_plan(s['training']):
        if spec['id'] not in v.PARENT_MODELS:
            continue
        policy = base.fit(spec, 42, p, s['training'], root)
        for period in ['validation', 'development']:
            old.evaluate_model(policy, p, s['training'], root, 42, period)
    frames = [pd.read_csv(path) for path in Path(root).glob('runs/*/seed_*/*_selected/metrics.csv')]
    base.csv(Path(root)/'summary/metrics.csv', pd.concat(frames, ignore_index=True))
    return p, s, b, t


class V28Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.backends.mha.set_fastpath_enabled(False)

    def test_bounded_plan_and_unique_requests(self):
        _, _, s = fixture()
        self.assertEqual(len(v.experiment_plan()), 4)
        self.assertEqual(sum(x['weighted'] for x in v.experiment_plan()), 3)
        for name in v.PARENT_MODELS:
            scenarios = e.scenarios(s, name)
            self.assertEqual(len({x['scenario'] for x in scenarios}), len(scenarios))
            self.assertEqual(sum(x['family'] == 'grid' for x in scenarios), 9)

    def test_regimes_do_not_use_forward_or_future_returns(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = prepare(root); r = v.causal_regimes(p, s); cut = p['dataset'].fit_stop
            q = dict(p, bundle=deepcopy(p['bundle']))
            q['bundle']['forward_returns'] *= 50
            q['bundle']['returns'][cut:] *= 10
            other = v.causal_regimes(q, s)
            np.testing.assert_array_equal(r.regime[:cut], other.regime[:cut])
            self.assertEqual(r.threshold.iloc[0], other.threshold.iloc[0])
            q = dict(p, bundle=deepcopy(p['bundle']))
            q['bundle']['forward_returns'] *= 50
            np.testing.assert_array_equal(r.regime, v.causal_regimes(q, s).regime)

    def test_forecaster_is_out_of_fold_and_frozen_after_training(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = prepare(root)
            f, audit = v.learned_forecasts(p, s, root)
            real = audit[~audit.fallback]
            self.assertTrue((real.max_target_end <= real.prediction_start).all())
            self.assertTrue((real.max_target_end <= p['dataset'].fit_stop).all())
            with patch.object(v, 'ridge_fit', side_effect=AssertionError('Must reuse forecast cache')):
                again, _ = v.learned_forecasts(p, s, root)
            np.testing.assert_array_equal(f, again)
            q = dict(p, bundle=deepcopy(p['bundle']))
            cut = int(real.iloc[1].prediction_start)
            q['bundle']['forward_returns'][cut:] += .2
            other_root = Path(root)/'other'; data.write_json(other_root/'protocol.json', dict(signature='synthetic-only'))
            other, _ = v.learned_forecasts(q, s, other_root)
            np.testing.assert_array_equal(f[:cut], other[:cut])

    def test_quality_is_bounded_balanced_and_uses_matured_episodes(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = prepare(root); regimes = v.causal_regimes(p, s)
            w, audit = v.quality_weights(p, regimes, s, 'original', root)
            self.assertTrue((audit.max_fit_outcome_end <= audit.start).all())
            self.assertTrue(np.all(w >= .5)); self.assertTrue(np.all(w <= 2))
            np.testing.assert_allclose(audit.groupby(['start', 'lambda_value']).weight.mean(), 1., atol=1e-6)
            np.testing.assert_array_equal(w[:, p['dataset'].fit_stop:], 1.)
            for value in [np.arange(10)*10., np.zeros(5), np.array([-100., 100.])]:
                weight = v.bounded_weights(value)
                self.assertAlmostEqual(weight.mean(), 1.)
                self.assertTrue(np.all((weight >= .5) & (weight <= 2)))
            q = deepcopy(p)
            cut = int(sorted(audit.start.unique())[3])
            for teacher in q['teachers']:
                teacher['rewards'][cut:] += .1
            other, _ = v.quality_weights(q, regimes, s, 'changed', root)
            np.testing.assert_array_equal(w[:, :cut+1], other[:, :cut+1])

    def test_upgraded_bank_preserves_normalization_not_labels(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = prepare(root); forecast, _ = v.learned_forecasts(p, s, root)
            teachers = v.upgraded_teachers(p, forecast, s, root)
            q = v.prepare_upgraded(p, teachers, s, root)
            self.assertEqual(len(q['teachers']), len(p['teachers']))
            self.assertEqual(q['codec'].mean, p['codec'].mean)
            self.assertEqual(q['codec'].std, p['codec'].std)
            self.assertEqual(q['mse_scale'], p['mse_scale'])
            np.testing.assert_array_equal(q['dataset'].normalizer.state_mean, p['dataset'].normalizer.state_mean)
            for teacher in q['teachers']:
                np.testing.assert_allclose(teacher['actions'].sum(-1), 1, atol=1e-6)
                np.testing.assert_allclose(teacher['actions'][:, -1], .05)
                self.assertLess(np.abs(teacher['actions']*(1-p['bundle']['tradable_mask'])).max(), 1e-7)
            self.assertFalse(np.array_equal(q['teachers'][0]['raw_rtg'], p['teachers'][0]['raw_rtg']))

    def test_uniform_loss_matches_v27_and_resume_is_exact(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = prepare(root); spec = v.experiment_plan()[1]
            policy = base.Policy(spec, p, s['training']).eval()
            batch = p['dataset'].batch([(0, 3), (1, 4)], factual=True)
            torch.testing.assert_close(v.weighted_loss(policy, batch, p)['objective'], base.loss(policy, batch, p)['objective'])
            weights = np.ones((len(p['teachers']), len(p['dataset'].dates)), np.float32)
            weights[0] = .5; weights[1] = 1.5; spec = v.experiment_plan()[0]
            full = Path(root)/'full'; resume = Path(root)/'resume'
            for directory in [full, resume]:
                data.write_json(directory/'protocol.json', dict(signature='synthetic-only'))
            a = v.fit(spec, 42, p, s, weights, full)
            with self.assertRaises(InterruptedError):
                v.fit(spec, 42, p, s, weights, resume, interrupt_after=1)
            b = v.fit(spec, 42, p, s, weights, resume)
            for key in a.state_dict():
                torch.testing.assert_close(a.state_dict()[key], b.state_dict()[key], rtol=0, atol=0)
            v.fit(spec, 42, p, s, weights, resume)
            self.assertEqual(data.read_json(resume/'runs/T_old_weighted/seed_42/summary.json')['new_updates'], 0)
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                v.fit(spec, 42, p, s, weights*1.1, resume)

    def test_budget_recurrences_and_exact_inference_resume(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = prepare(root); regimes = v.causal_regimes(p, s)
            spec = next(x for x in base.experiment_plan(s['training']) if x['id'] == 'C_joint')
            policy = base.Policy(spec, p, s['training']).eval()
            sweep = [x for x in e.scenarios(s) if x['family'] in ['grid', 'feedback'] and x['lambda_value'] == 1 and x['goal_fraction'] == .5]
            a = e.rollout(policy, p, p, regimes, s, sweep, 'validation')
            with self.assertRaises(InterruptedError):
                e.rollout(policy, p, p, regimes, s, sweep, 'validation', Path(root)/'partial.npz', 'test', 3)
            b = e.rollout(policy, p, p, regimes, s, sweep, 'validation', Path(root)/'partial.npz', 'test')
            for key in ['weights', 'returns', 'goals', 'lambdas', 'support']:
                np.testing.assert_array_equal(a[key], b[key])
            steps = a['indices']; d = p['dataset']
            for t in range(1, len(steps)):
                if d.starts[steps[t]] != d.starts[steps[t-1]]:
                    continue
                for j, scenario in enumerate(sweep):
                    if scenario['feedback'] == 'portfolio':
                        expected = a['goals'][j, t-1]-a['returns'][j, t-1]
                    elif scenario['feedback'] == 'benchmark':
                        expected = a['goals'][j, t-1]-regimes.iloc[steps[t-1]].benchmark_forward_return
                    else:
                        expected = a['goals'][j, t-1]*d.codec.horizons[steps[t]]/d.codec.horizons[steps[t-1]]
                    self.assertAlmostEqual(a['goals'][j, t], expected)

    def test_adaptive_requests_support_fallback_and_no_rtg_invariance(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = prepare(root); regimes = v.causal_regimes(p, s)
            sparse = dict(s, support_min_episodes=10000)
            support = e.RequestSupport(p, regimes, sparse); t = p['dataset'].val_start
            regimes.loc[t, ['regime', 'stress']] = [3, True]
            candidates = e.scenarios(s)
            cautious = next(x for x in candidates if x['family'] == 'adaptive' and x['lambda_value'] == 1 and x['rule'] == 'cautious')
            recovery = dict(cautious, rule='recovery')
            self.assertLess(support.initial(cautious, t)[0], support.initial(recovery, t)[0])
            conditional = dict(cautious, support_mode='regime', family='conditional')
            value, _, fraction, reason = support.initial(conditional, t)
            self.assertTrue(reason); self.assertEqual(fraction, .5)
            expected = old.target(p, dict(cautious, goal_fraction=.5), p['codec'].horizons[t], s['training'])
            self.assertAlmostEqual(value, expected)
            spec = next(x for x in base.experiment_plan(s['training']) if x['id'] == 'B_lambda_only')
            policy = base.Policy(spec, p, s['training']).eval()
            sweep = [dict(cautious, scenario=0), dict(recovery, scenario=1)]
            result = e.rollout(policy, p, p, regimes, s, sweep, 'validation')
            np.testing.assert_allclose(result['weights'][0], result['weights'][1], atol=1e-7)

    def test_cache_resume_and_complete_synthetic_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root, parent = Path(directory)/'v28', Path(directory)/'v27'
            p, s, bundle, teachers = complete_parent(parent)
            before = {str(path.relative_to(parent)):path.stat().st_mtime_ns for path in parent.rglob('*') if path.is_file()}
            v.register(s, root, parent)
            original = v.prepare_original(s, root, parent, bundle, teachers)
            regimes = v.causal_regimes(original, s); e.audit_regimes(original, regimes, s, root)
            frame = e.run_frozen(original, regimes, s, root, parent)
            self.assertEqual(set(frame.model), set(v.PARENT_MODELS))
            with patch.object(e, 'rollout', side_effect=AssertionError('Must reuse all completed evaluations')):
                e.run_frozen(original, regimes, s, root, parent)
            e.run_probes(original, regimes, s, root, parent)
            forecast, _ = v.learned_forecasts(original, s, root)
            upgraded = v.prepare_upgraded(original, v.upgraded_teachers(original, forecast, s, root), s, root)
            banks = dict(original=original, upgraded=upgraded)
            weights = {name:v.quality_weights(bank, regimes, s, name, root)[0] for name, bank in banks.items()}
            e.teacher_comparison(banks, s, root)
            v.train_factorial(banks, weights, s, root)
            result = e.run_factorial(banks, weights, regimes, s, root)
            self.assertEqual(result.model.nunique(), 8)
            e.selected_loss_audit(banks, weights, s, root, parent)
            for period in ['validation', 'development']:
                for figure in e.plot_results(root, period):
                    plt.close(figure)
            plt.close(e.plot_training(root))
            frame, path = e.export_weights(root, seed=42)
            self.assertTrue(path.exists()); np.testing.assert_allclose(frame.sum(axis=1), 1, atol=1e-6)
            self.assertTrue((e.evidence_table(root).records > 0).all())
            after = {str(path.relative_to(parent)):path.stat().st_mtime_ns for path in parent.rglob('*') if path.is_file()}
            self.assertEqual(before, after)
            with self.assertRaisesRegex(ValueError, 'NEW directory'):
                v.register(dict(s, quality_strength=.3), root, parent)

    def test_validation_selection_does_not_use_development_returns(self):
        with tempfile.TemporaryDirectory() as root:
            _, _, s = fixture(); rows = []
            for period in ['validation', 'development']:
                for scenario, ret in [(0, .1), (1, .2)]:
                    rows.append(dict(model='C_joint', seed=42, period=period, scenario=scenario,
                        family='grid', available=True, annualized_return=ret if period == 'validation' else -ret,
                        annualized_volatility=.1, max_drawdown=-.1))
            frame = pd.DataFrame(rows); e.select_rules(root, frame, s)
            chosen = pd.read_csv(Path(root)/'summary/validation_rule_choices.csv')
            self.assertTrue((chosen.scenario == 1).all())
            frame.loc[frame.period == 'development', 'annualized_return'] = [100., -100.]
            e.select_rules(root, frame, s)
            other = pd.read_csv(Path(root)/'summary/validation_rule_choices.csv')
            np.testing.assert_array_equal(chosen.scenario, other.scenario)

    def test_notebook_schema_and_syntax_with_saved_results(self):
        import nbformat
        notebook = nbformat.read(v.ROOT/'lambda_dt_regime_teacher_v28.ipynb', as_version=4)
        nbformat.validate(notebook)
        for i, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']), filename=f'cell {i}')
                # Saved outputs are evidence, not a notebook validity failure.

    def test_every_notebook_cell_executes_with_synthetic_data(self):
        notebook = json.loads((v.ROOT/'lambda_dt_regime_teacher_v28.ipynb').read_text())
        with tempfile.TemporaryDirectory() as directory:
            root, parent = Path(directory)/'v28', Path(directory)/'v27'
            _, settings, bundle, teachers = complete_parent(parent)
            namespace = {'__name__': '__main__'}
            with patch.object(v, 'OUTPUT', root), patch.object(v, 'PARENT', parent), \
                 patch.object(v, 'default_settings', return_value=settings), \
                 patch.object(data, 'load_market', return_value=bundle), \
                 patch.object(base, 'reuse_teachers', return_value=teachers), \
                 patch('IPython.display.display', return_value=None):
                for number, cell in enumerate(notebook['cells']):
                    if cell['cell_type'] == 'code':
                        exec(compile(''.join(cell['source']), f'V28 notebook cell {number}', 'exec'), namespace)
            self.assertTrue(namespace['training_status'].completed.all())
            self.assertEqual(namespace['all_results'].model.nunique(), 8)
            self.assertTrue((root/'summary/questions.csv').exists())
            plt.close('all')


if __name__ == '__main__':
    unittest.main()
