"""Small deterministic V29 verification; never starts the financial research run."""
from copy import deepcopy
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import numpy as np
import torch

import controllability_v29 as study
import controlled_market_v29 as toy
import historical_control_v29 as real
import lambda_rtg_v27 as base
import rtg_data_v26 as data
from test_lambda_rtg_v27 import fixture


def small_settings():
    s = study.settings()
    s.update(seeds=[42], threads=1, real_epochs=2, real_batches=2,
             real_batch_size=2, validation_samples=20, checkpoint_batches=1,
             validation_every=1, bootstrap_resamples=8)
    s['toy'].update(horizon=3, episodes_per_teacher=4, validation_episodes=2,
        evaluation_paths=4, updates=2, batch_size=4, observe_every=1,
        checkpoint_every=1, hidden=8, layers=1, signal_strengths=[.002],
        noises=[.005], fees=[0., .002], lambdas=[.05, 1., 20.], quality=[0., 1.])
    return s


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_plan_and_immutable_manifest(self):
        self.assertEqual(len(study.real_plan()), 4)
        self.assertEqual(len(study.toy_plan()), 10)
        with tempfile.TemporaryDirectory() as root:
            s = small_settings(); study.register(s, root); study.register(s, root)
            s['real_epochs'] += 1
            with self.assertRaises(ValueError): study.register(s, root)

    def test_dp_value_and_myopic_limit(self):
        env = dict(id=0, alpha=.002, sigma=.01, fee=0.)
        a, v, c = toy.teacher_policy(env, 1., 1., True, 4)
        b, _, _ = toy.teacher_policy(env, 1., 1., False, 4)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(v).all()); self.assertTrue((c >= 0).all())
        signals, returns = toy.market_paths(env, 4, 40000, 123)
        h = np.zeros(len(returns), int); reward = np.zeros(len(h)); risk = reward.copy()
        for t in range(4):
            action = a[t, signals[:, t], h]; x = toy.POSITIONS[action]
            reward += x*returns[:, t]; risk += x*x*env['sigma']**2; h = action
        self.assertAlmostEqual(reward.mean(), v[0, 1, 0], delta=.0002)
        self.assertAlmostEqual(risk.mean(), c[0, 1, 0], delta=.00001)

    def test_signal_exogenous_but_fees_link_positions(self):
        env = dict(id=0, alpha=.002, sigma=.005, fee=.002)
        a, _, _ = toy.teacher_policy(env, .05, 1., True, 8)
        self.assertTrue(np.any(a[:, :, 0] != a[:, :, -1]))
        z, r = toy.market_paths(env, 8, 20, 20)
        zz, rr = toy.market_paths(env, 8, 20, 20)
        np.testing.assert_array_equal(z, zz); np.testing.assert_array_equal(r, rr)

    def test_independent_market_splits_and_crossfit(self):
        s = small_settings()['toy']
        a, b = toy.make_bank(s, 'train'), toy.make_bank(s, 'validation')
        self.assertFalse(np.array_equal(a['raw'][:len(b['raw'])], b['raw']))
        x, y = toy.estimate_labels(a, b)
        self.assertTrue(np.isfinite(x).all()); self.assertEqual(y.shape, b['raw'].shape)
        changed = deepcopy(b); changed['raw'] += 100
        xx, yy = toy.estimate_labels(a, changed)
        np.testing.assert_array_equal(x, xx); np.testing.assert_array_equal(y, yy)

    def test_no_signal_cell_has_risky_lucky_demonstrations(self):
        s = small_settings()['toy']; s['signal_strengths'] = [0.]; s['fees'] = [0.]
        bank = toy.make_bank(s, 'train')
        self.assertGreater(bank['actions'].max(), 0)
        self.assertGreater(float(bank['raw'].std()), 0)
        np.testing.assert_allclose(bank['oracle'], 0, atol=1e-12)

    def test_toy_causality_control_disabling_and_augmentation(self):
        s = small_settings()['toy']; a = toy.make_bank(s, 'train'); b = toy.make_bank(s, 'validation')
        a['estimated'], b['estimated'] = toy.estimate_labels(a, b)
        augmented = toy.augment_bank(a, s)
        np.testing.assert_array_equal(augmented['actions'][:len(a['actions'])], a['actions'])
        self.assertGreater(len(augmented['actions']), len(a['actions']))
        for spec in study.toy_plan():
            model = toy.ToyPolicy(spec, s, toy.scales(a)).eval()
            states, g, c, _ = toy.batch(a, np.array([0, 1]), spec)
            with torch.no_grad():
                pred = model(states, g, c)
                changed = states.clone(); changed[:, -1] += 10
                torch.testing.assert_close(pred[:, :-1], model(changed, g, c)[:, :-1], rtol=0, atol=1e-6)
                if spec['goal'] == 'none': torch.testing.assert_close(pred, model(states, g+100, c))
                if spec['control'] == 'none': torch.testing.assert_close(pred, model(states, g, c*50))

    def test_resume_exact_and_completed_zero_updates(self):
        with tempfile.TemporaryDirectory() as root:
            def create():
                base.set_seed(42)
                return torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Dropout(.2), torch.nn.Linear(4, 1))
            x = torch.ones(2, 2)
            def train_step(model, update): return (model(x).square()).mean()
            def observe(model):
                with torch.no_grad(): value = float(model(x).square().mean())
                return dict(train_loss=value, val_loss=value)
            args = dict(signature='same', train_step=train_step, observe=observe, total=4,
                        observe_every=1, checkpoint_every=1, seed=42)
            a = study.fit(create(), Path(root)/'a', **args)
            with self.assertRaises(InterruptedError):
                study.fit(create(), Path(root)/'b', interrupt_after=2, **args)
            b = study.fit(create(), Path(root)/'b', **args)
            for k, v in a.state_dict().items(): torch.testing.assert_close(v, b.state_dict()[k], rtol=0, atol=0)
            saved = base.m._load_training_checkpoint(Path(root)/'b/checkpoint.pt', torch.device('cpu'))
            count = saved['update']
            study.fit(create(), Path(root)/'b', **args)
            saved = base.m._load_training_checkpoint(Path(root)/'b/checkpoint.pt', torch.device('cpu'))
            self.assertEqual(count, saved['update'])

    def setup_real(self, root):
        b, teachers, parent_settings = fixture()
        original = base.prepare(parent_settings, Path(root)/'original', b, teachers)
        s = small_settings(); study.register(s, root)
        return (*real.prepare(s, root, original), s)

    def test_real_summaries_and_budget_labels_are_partition_safe(self):
        with tempfile.TemporaryDirectory() as root:
            original, p, s = self.setup_real(root)
            d = p['dataset']; cut = d.fit_stop
            self.assertGreater(d.state_dim, original['dataset'].state_dim)
            b = deepcopy(p['bundle']); before = real.causal_summaries(b)
            b['returns'][cut:] += 10
            np.testing.assert_array_equal(before[:cut], real.causal_summaries(b)[:cut])
            for i, c in enumerate(d.costs):
                self.assertTrue((c >= 0).all())
                self.assertAlmostEqual(c[cut-1], real.risk_cost(
                    d.trajectories[i]['actions'][cut-1:cut], p['bundle'], np.array([cut-1]))[0], places=7)

    def test_all_real_models_training_and_budget_route(self):
        with tempfile.TemporaryDirectory() as root:
            original, p, s = self.setup_real(root); d = p['dataset']
            batch = d.batch([(0, 3), (1, 4)])
            for spec in study.real_plan():
                model = real.Policy(spec, p, p['settings']).eval()
                pred = model(batch)
                base.loss(model, batch, p)['objective'].backward()
                self.assertTrue(all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None))
                if spec['budget']:
                    altered = dict(batch, lambdas=batch['lambdas']+100)
                    torch.testing.assert_close(pred, model(altered), rtol=0, atol=0)
            real.train(p, s, root)
            result = real.evaluate(p, s, root)
            self.assertTrue(result.available.any())
            # Second evaluation must reuse completed chronological rollout arrays.
            again = real.evaluate(p, s, root)
            np.testing.assert_allclose(result.annualized_return, again.annualized_return)

    def test_toy_full_path_small(self):
        with tempfile.TemporaryDirectory() as root:
            s = small_settings(); study.register(s, root)
            a, b = toy.prepare(s, root)
            results = toy.run(s, root, a, b)
            self.assertEqual(results.model.nunique(), 10)
            self.assertTrue(np.isfinite(results.expected_return).all())
            self.assertTrue(study.status(root).query("stage == 'simulation'").completed.all())

    def test_notebook_syntax(self):
        path = Path(__file__).with_name('lambda_dt_controllability_v29.ipynb')
        notebook = json.loads(path.read_text())
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code': ast.parse(''.join(cell['source']))

    def test_notebook_all_cells_on_tiny_data(self):
        notebook = json.loads(Path(__file__).with_name('lambda_dt_controllability_v29.ipynb').read_text())
        cells = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            namespace = {}; exec(cells[0], namespace)
            bundle, teachers, parent_settings = fixture()
            original = base.prepare(parent_settings, Path(root)/'original_fixture', bundle, teachers)
            s = small_settings(); s['parent'] = str(Path(root).with_name(Path(root).name + '_absent_parent'))
            prepare_function = real.prepare
            substitution = __import__('pandas').DataFrame([dict(control='B_lambda_only', period='development',
                action_l1=.1, return_difference=.0, volatility_difference=.0)])
            with patch.object(study, 'settings', return_value=s), \
                 patch.object(study, 'validate_parent', return_value={}), \
                 patch.object(real, 'prepare', side_effect=lambda cfg, output: prepare_function(cfg, output, original)), \
                 patch.object(real, 'substitution', return_value=substitution), \
                 patch('subprocess.run', return_value=SimpleNamespace(stdout='', stderr='', check_returncode=lambda: None)):
                for code in cells[1:]:
                    code = code.replace("OUTPUT = ROOT / 'data/outputs/controllability_v29'", f'OUTPUT = Path({root!r})')
                    exec(code, namespace)
            self.assertTrue(namespace['progress'].completed.all())
            self.assertTrue((Path(root)/'plots/real_lambda_four_panel.png').exists())


if __name__ == '__main__': unittest.main()
