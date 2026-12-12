"""Fast synthetic V27 checks. No financial research fits are run by this file."""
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

import lambda_rtg_v27 as v
import joint_evaluation_v27 as e
import rtg_data_v26 as data
from test_lambda_mechanism_v26 import fixture as old_fixture


def fixture():
    bundle, teachers, _ = old_fixture()
    settings = v.default_settings()
    settings.update(seeds=[42], epochs=2, batches=2, batch_size=2, threads=1, context=3,
        horizon=5, validation_every=1, validation_samples=20, train_log_samples=20,
        checkpoint_batches=1, bootstrap_resamples=8, validation_monitor_every=0,
        lambda_grid=[.05, 1., 20.], goal_grid=[.1, .5, .9], evaluation_chunk_size=8)
    settings['model'].update(hidden_size=16, n_layer=1, n_head=2,
                             asset_hidden_size=8, asset_score_hidden_size=8, dropout=.05)
    # Common market variation ensures overlapping training requests across lambda.
    r = bundle['forward_returns']
    r[:, :-1] = .007*np.sin(np.arange(len(r))[:, None]/3)+r[:, :-1]*.05
    for teacher in teachers: teacher['rewards'] = np.sum(teacher['actions']*r, -1)
    return bundle, teachers, settings


class V27Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setup_study(self, directory):
        b, t, s = fixture(); v.register(s, directory)
        p = v.prepare(s, directory, b, t)
        return p, s

    def test_plan_is_matched_and_bounded(self):
        specs = v.experiment_plan()
        self.assertEqual(len(specs), 8)
        self.assertEqual(len(v.default_settings()['seeds']), 3)
        self.assertEqual([(s['use_lambda'], s['use_rtg']) for s in specs[:4]],
                         [(False, True), (True, False), (True, True), (False, False)])

    def test_representative_sampling_includes_later_dates(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = self.setup_study(root); d = p['dataset']
            pairs = d.evaluation_pairs(False, 1)
            for teacher in range(len(d.trajectories)):
                times = [j for i, j in pairs if i == teacher]
                self.assertGreater(len(set(times)), 1)
                self.assertGreater(max(times), .5*d.fit_stop)

    def test_no_future_leak_into_training_labels_and_request_ranges(self):
        with tempfile.TemporaryDirectory() as root:
            b, t, s = fixture(); p = v.prepare(s, Path(root)/'a', b, t)
            cut = p['dataset'].fit_stop
            changed, teachers = deepcopy(b), deepcopy(t)
            changed['forward_returns'][cut:] *= 3
            for teacher in teachers: teacher['rewards'][cut:] *= 3
            q = v.prepare(s, Path(root)/'b', changed, teachers)
            self.assertEqual(p['codec'].mean, q['codec'].mean)
            self.assertEqual(p['mse_scale'], q['mse_scale'])
            for a, z in zip(p['teachers'], q['teachers']):
                np.testing.assert_array_equal(a['raw_rtg'][:cut], z['raw_rtg'][:cut])
            for scenario in e.scenarios(s):
                self.assertAlmostEqual(e.target(p, scenario, 5, s), e.target(q, scenario, 5, s))

    def test_model_routes_gradients_and_matching_backbones(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = self.setup_study(root); d = p['dataset']; batch = d.batch([(0, 3), (1, 4)])
            states = []
            for spec in v.experiment_plan(s):
                v.set_seed(42); model = v.Policy(spec, p, s).eval()
                if spec['architecture'] == 'transformer': states.append(v.legacy.cpu_state(model))
                with torch.no_grad():
                    a = model(batch)
                    other = dict(batch, lambdas=batch['lambdas']+13, raw_lambdas=batch['raw_lambdas']*100)
                    if not spec['use_lambda']: torch.testing.assert_close(a, model(other), rtol=0, atol=0)
                    other = dict(batch, returns_to_go=batch['returns_to_go']+17)
                    if not spec['use_rtg']: torch.testing.assert_close(a, model(other), rtol=0, atol=0)
                valid = batch['attention_mask'].bool()
                torch.testing.assert_close(a.sum(-1)[valid], torch.ones_like(a.sum(-1)[valid]), atol=1e-6, rtol=0)
                self.assertLess(float((a*(1-batch['action_mask'])).abs().max()), 1e-7)
                v.loss(model, batch, p)['objective'].backward()
                self.assertTrue(all(torch.isfinite(x.grad).all() for x in model.parameters() if x.grad is not None))
            for state in states[1:]:
                for key in states[0]: torch.testing.assert_close(state[key], states[0][key], rtol=0, atol=0)

    def test_models_are_causal_and_mlp_uses_history(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = self.setup_study(root); batch = p['dataset'].batch([(0, 2)])
            for name in ['C_joint', 'F_joint_mlp']:
                spec = next(x for x in v.experiment_plan(s) if x['id'] == name)
                model = v.Policy(spec, p, s).eval()
                other = {k: x.clone() for k, x in batch.items()}
                other['states'][:, -1] += 100
                with torch.no_grad():
                    a, b = model(batch), model(other)
                torch.testing.assert_close(a[:, :-1], b[:, :-1], rtol=0, atol=0)
                if name == 'F_joint_mlp':
                    other = {k: x.clone() for k, x in batch.items()}; other['states'][:, 0] += 10
                    with torch.no_grad(): self.assertGreater(float((a[:, -1]-model(other)[:, -1]).abs().max()), 0)

    def test_shuffles_preserve_marginals_and_leave_validation_alone(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = self.setup_study(root); d = p['dataset']
            for spec in v.experiment_plan(s)[-2:]:
                intervention = v.LabelIntervention(p, spec, s)
                for start in np.unique(d.starts[:d.fit_stop]):
                    sources = [intervention.donors[i, int(start)] for i in range(len(d.trajectories))]
                    self.assertEqual(sorted(sources), list(range(len(d.trajectories))))
                    if spec['corruption'] == 'rtg':
                        for i, source in enumerate(sources):
                            self.assertEqual(d.trajectories[i]['trajectory_lambda'], d.trajectories[source]['trajectory_lambda'])
                pairs = [(0, d.val_start+1)]
                original = d.batch(pairs); changed = intervention.apply(d.batch(pairs), pairs)
                for key in original: torch.testing.assert_close(original[key], changed[key], rtol=0, atol=0)

    def test_mid_epoch_resume_and_complete_reuse_are_exact(self):
        with tempfile.TemporaryDirectory() as root:
            a, z = Path(root)/'full', Path(root)/'resume'
            p, s = self.setup_study(a); v.register(s, z)
            spec = v.experiment_plan(s)[2]
            full = v.fit(spec, 42, p, s, a)
            with self.assertRaises(InterruptedError): v.fit(spec, 42, p, s, z, interrupt_after=1)
            resumed = v.fit(spec, 42, p, s, z)
            for key in full.state_dict(): torch.testing.assert_close(full.state_dict()[key], resumed.state_dict()[key], rtol=0, atol=0)
            full_checkpoint = v.m._load_training_checkpoint(a/'runs/C_joint/seed_42/checkpoint.pt', torch.device('cpu'))
            resumed_checkpoint = v.m._load_training_checkpoint(z/'runs/C_joint/seed_42/checkpoint.pt', torch.device('cpu'))
            for key in full_checkpoint['last_state']:
                torch.testing.assert_close(full_checkpoint['last_state'][key], resumed_checkpoint['last_state'][key], rtol=0, atol=0)
            v.fit(spec, 42, p, s, z)
            summary = data.read_json(z/'runs/C_joint/seed_42/summary.json')
            self.assertEqual(summary['new_updates'], 0)
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                v.fit(spec, 42, p, dict(s, epochs=3), z)
            with self.assertRaisesRegex(ValueError, 'NEW output'):
                v.register(dict(s, epochs=3), z)

    def test_common_grid_is_numeric_and_rewards_deplete_budget(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = self.setup_study(root); spec = v.experiment_plan(s)[2]
            model = v.Policy(spec, p, s).eval(); sweep = e.scenarios(s, screen=True)
            for goal in [.1, .5, .9]:
                values = [e.target(p, row, 5, s) for row in sweep if row['goal_fraction'] == goal]
                np.testing.assert_allclose(values, values[0], atol=0)
            result = e.rollout(model, p, s, sweep, 'validation')
            d = p['dataset']
            for t in range(1, len(result['indices'])):
                if d.starts[result['indices'][t]] == d.starts[result['indices'][t-1]]:
                    np.testing.assert_allclose(result['goals'][:, t], result['goals'][:, t-1]-result['returns'][:, t-1], atol=1e-8)

    def test_no_rtg_and_no_lambda_rollout_invariance(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = self.setup_study(root)
            for spec in v.experiment_plan(s)[:4]:
                model = v.Policy(spec, p, s).eval(); sweep = e.scenarios(s, screen=True)
                result = e.rollout(model, p, s, sweep, 'validation')
                for i, a in enumerate(sweep):
                    for j, b in enumerate(sweep):
                        same = (not spec['use_lambda'] or a['lambda_value'] == b['lambda_value']) and (not spec['use_rtg'] or a['goal_fraction'] == b['goal_fraction'])
                        if same: np.testing.assert_allclose(result['weights'][i], result['weights'][j], atol=2e-7)

    def test_unavailable_requests_are_not_substituted(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = self.setup_study(root)
            for j, lam in enumerate(p['codec'].tables): p['codec'].tables[lam][:, 1] = j+1
            spec = v.experiment_plan(s)[2]; model = v.Policy(spec, p, s).eval()
            result = e.evaluate_model(model, p, s, root, 42)
            self.assertFalse(result[result.request_type == 'common'].available.any())
            self.assertTrue(result[result.request_type == 'within_lambda'].available.all())
            summary = e.summarize(root, s)
            self.assertFalse(summary[summary.request_type == 'common'].available.any())

    def test_evaluation_chunks_resume_after_interruption(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = self.setup_study(root); spec = v.experiment_plan(s)[2]
            model = v.Policy(spec, p, s).eval(); original = e.rollout
            calls = []
            def interrupt(*args):
                calls.append([x['scenario'] for x in args[3]])
                if len(calls) == 2: raise InterruptedError('Synthetic evaluation interruption')
                return original(*args)
            with patch.object(e, 'rollout', side_effect=interrupt):
                with self.assertRaises(InterruptedError): e.evaluate_model(model, p, s, root, 42)
            first_completed = calls[0]; resumed_calls = []
            def resume(*args):
                resumed_calls.append([x['scenario'] for x in args[3]])
                return original(*args)
            with patch.object(e, 'rollout', side_effect=resume): e.evaluate_model(model, p, s, root, 42)
            self.assertNotIn(first_completed, resumed_calls)

    def test_validation_monitor_is_rng_neutral_and_resumable(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = self.setup_study(Path(root)/'plain')
            spec = v.experiment_plan(s)[2]
            plain = v.fit(spec, 42, p, s, Path(root)/'plain')
            settings = dict(s, validation_monitor_every=1)
            directory = Path(root)/'monitored'; v.register(settings, directory)
            with patch.object(e, 'evaluate_model', side_effect=InterruptedError('Observer interrupted')):
                with self.assertRaises(InterruptedError): v.fit(spec, 42, p, settings, directory)
            with patch.object(e, 'evaluate_model', return_value=pd.DataFrame()) as observer:
                resumed = v.fit(spec, 42, p, settings, directory)
            self.assertEqual(observer.call_count, 2)
            for key in plain.state_dict(): torch.testing.assert_close(plain.state_dict()[key], resumed.state_dict()[key], rtol=0, atol=0)

    def test_evaluation_cache_provenance_and_export(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = self.setup_study(root); spec = v.experiment_plan(s)[2]
            model = v.Policy(spec, p, s).eval()
            first = e.evaluate_model(model, p, s, root, 42)
            with patch.object(e, 'rollout', side_effect=AssertionError('Must not run again')):
                second = e.evaluate_model(model, p, s, root, 42)
            np.testing.assert_allclose(first.annualized_return, second.annualized_return)
            weights, path = e.export_portfolio(root, period='validation')
            self.assertTrue(path.exists()); np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)
            with torch.no_grad(): next(model.parameters()).add_(.01)
            with self.assertRaisesRegex(ValueError, 'Stale evaluation'): e.evaluate_model(model, p, s, root, 42)

    def test_end_to_end_tables_plots_and_no_development_selection(self):
        with tempfile.TemporaryDirectory() as root:
            p, s = self.setup_study(root)
            s.update(epochs=1, batches=1, run_shuffles=False)
            # New protocol after changing synthetic settings, before any fit.
            root = Path(root)/'study'; v.register(s, root)
            v.run_training(p, s, root); result = v.run_evaluation(p, s, root)
            self.assertEqual(set(result.model), {x['id'] for x in v.experiment_plan(s)})
            self.assertTrue((root/'summary/factorial_interactions.csv').exists())
            self.assertFalse(any((root/'runs').glob('*/seed_*/development_last')))
            figures = e.plot_history(root)+e.plot_results(root, 'validation')+e.plot_results(root)
            self.assertGreater(len(figures), 5)
            for fig in figures: plt.close(fig)

    def test_notebook_is_valid_and_cells_compile(self):
        import nbformat
        path = Path(__file__).with_name('lambda_dt_joint_control_v27.ipynb')
        notebook = nbformat.read(path, as_version=4); nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == 'code': ast.parse(cell.source)
        # Completed research notebooks intentionally retain their outputs.

    def test_all_notebook_cells_execute_with_synthetic_inputs(self):
        import nbformat
        notebook = nbformat.read(Path(__file__).with_name('lambda_dt_joint_control_v27.ipynb'), as_version=4)
        b, t, s = fixture(); s.update(epochs=1, batches=1, run_shuffles=False)
        original_prepare = v.prepare
        with tempfile.TemporaryDirectory() as directory:
            def prepare(settings, root): return original_prepare(settings, root, b, t)
            namespace = {'__name__': '__main__'}
            with patch.object(v, 'default_settings', return_value=s), patch.object(v, 'prepare', side_effect=prepare), patch('IPython.display.display'):
                for cell in notebook.cells:
                    if cell.cell_type != 'code': continue
                    tree = ast.parse(cell.source)
                    for node in tree.body:
                        if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == 'OUTPUT' for x in node.targets):
                            node.value = ast.Call(func=ast.Name(id='Path', ctx=ast.Load()), args=[ast.Constant(directory)], keywords=[])
                    ast.fix_missing_locations(tree)
                    exec(compile(tree, '<v27 notebook cell>', 'exec'), namespace)
            self.assertTrue((Path(directory)/'summary/metrics.csv').exists())
            plt.close('all')


if __name__ == '__main__': unittest.main()
