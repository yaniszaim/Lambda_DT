"""Fast synthetic checks; these do not run any research experiment."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import lambda_mechanism_v23 as v


def fixture():
    rng = np.random.default_rng(7)
    dates = pd.DatetimeIndex(list(pd.bdate_range('2020-12-18', periods=8)) +
                             list(pd.bdate_range('2021-01-04', periods=8)))
    t, a = len(dates), 6
    states = rng.normal(size=(t, a*3)).astype(np.float32)
    mask = np.ones((t, a), np.float32); mask[4:7, 0] = 0
    returns = rng.normal(0, .01, (t, a)).astype(np.float32)
    actions = mask/mask.sum(-1, keepdims=True)
    trajectories = []
    for lam in [.05, 20.]:
        rewards = np.sum(actions*returns, axis=1)
        trajectories.append(dict(id=str(lam), strategy_name='factor_utility',
            variant={'risk_aversion':lam}, lambdas=np.full(t, lam, np.float32),
            trajectory_lambda=lam, actions=actions.copy(), rewards=rewards,
            returns_to_go=np.cumsum(rewards[::-1])[::-1].copy(), risk_proxy=np.minimum(rewards, 0)**2))
    b = dict(dates=dates, permnos=[str(i) for i in range(a)], states=states,
        forward_returns=returns, returns=returns, tradable_mask=mask,
        ex_ante_expected_returns=np.full((t,a), .05, np.float32),
        ex_ante_idiosyncratic_variance=np.full((t,a), .01, np.float32),
        ex_ante_factor_beta=np.ones((t,a), np.float32),
        ex_ante_factor_variance=np.full(t, .02, np.float32))
    d = v.m.MaskedTrajectoryDataset(states, returns, mask, dates, trajectories, 4, 1,
        normalizer_fit_length=8, **{k:b[k] for k in b if k.startswith('ex_ante_')})
    c = v._base_config()
    c['model'].update(hidden_size=16, n_head=2, n_layer=1, context_length=4,
        asset_hidden_size=8, asset_score_hidden_size=8, dropout=0.)
    c['train'].update(epochs=2, max_train_batches=2, batch_size=2, validation_max_batches=1,
        validation_every_epochs=1, validation_batch_size=2, validation_embargo_steps=0,
        progress_every_epochs=0, device='cpu')
    c['train']['fixed_objective_log'].update(every_epochs=1, max_train_batches=1)
    c['train']['balanced_sampling']['enabled'] = False
    p = dict(dataset=d, train_bundle=b, full_bundle=b, trajectories=trajectories,
             rtg_targets=[-.1, .1, .3], rtg_support=pd.DataFrame({'lambda_value':[.05,20.]}))
    return c,p


class ExperimentChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_interfaces_forward_and_backward(self):
        c,p = fixture()
        batch = next(iter(DataLoader(p['dataset'], batch_size=3)))
        for kind, interface, mlp in [('lambda','token_film',False),('lambda','token',False),
                                    ('lambda','return_concat',False),('standard','token',False),
                                    ('lambda','token',True),('standard','token',True)]:
            with self.subTest(kind=kind, interface=interface, mlp=mlp):
                c['model'].update(lambda_conditioning=interface, v23_mlp=mlp)
                model=v.build_model(c,p['dataset'],kind)
                weights=v.m._predict(model,batch,kind=='lambda')
                self.assertTrue(torch.isfinite(weights).all())
                valid=batch['attention_mask'].bool()
                torch.testing.assert_close(weights.sum(-1)[valid],torch.ones_like(weights.sum(-1)[valid]))
                self.assertLess(float((weights*(1-batch['action_mask']))[valid].abs().max().detach()),1e-7)
                (weights.square().sum()).backward()
                self.assertTrue(all(torch.isfinite(x.grad).all() for x in model.parameters() if x.grad is not None))

    def test_no_rtg_is_invariant(self):
        c,p=fixture();c['model']['condition_on_rtg']=False
        model=v.build_model(c,p['dataset'],'lambda').eval()
        batch=next(iter(DataLoader(p['dataset'],batch_size=3)))
        first=v.m._predict(model,batch,True)
        batch['returns_to_go']+=100
        torch.testing.assert_close(first,v.m._predict(model,batch,True))

    def test_shuffle_is_datewise_and_preserves_actions(self):
        t=[dict(lambdas=np.full(30,x,dtype=np.float32),actions=np.ones((30,2))) for x in [1,2,3]]
        v.shuffle_at_each_date(t,'lambdas',12)
        values=np.stack([q['lambdas'] for q in t])
        np.testing.assert_array_equal(np.sort(values,axis=0),np.tile([1,2,3],(30,1)).T)
        self.assertTrue(all(np.unique(q['lambdas']).size>1 for q in t))
        self.assertTrue(all(np.all(q['actions']==1) for q in t))

    def test_horizon_reset_and_rollout_masks(self):
        c,p=fixture();b=p['full_bundle'];d=p['dataset']
        model=v.build_model(c,d,'lambda').eval()
        scenarios=[dict(lambda_value=1.,target_rtg=.1,rtg_mode=mode) for mode in ['legacy_carry','annual_reset']]
        dates,w,r,g=v.rollout_grid(model,b,d.normalizer,c,'lambda',torch.device('cpu'),
            ('2020-01-01','2021-12-31'),scenarios)
        self.assertAlmostEqual(float(g[1,8]),.1,places=6)
        self.assertAlmostEqual(float(g[0,8]),.1-float(r[0,:8].sum()),places=6)
        np.testing.assert_allclose(g[:,1:8],g[:,:7]-r[:,:7],atol=1e-7)
        self.assertTrue(np.isfinite(w).all())

    def test_plan_has_no_performance_gate_and_no_duplicate_grid(self):
        plan=v.experiment_plan()
        self.assertEqual(sum(len(s['seeds']) for s in plan),45)
        self.assertGreater(np.diff(np.log(v.DENSE_LAMBDAS)).min(),1e-6)
        self.assertTrue(all(not s['config']['train']['early_stopping']['enabled'] for s in plan[1:]))
        self.assertTrue(all(s['config']['model']['condition_on_rtg'] for s in plan if s['id'].startswith('A')))

    def test_completed_checkpoint_does_not_optimize_again(self):
        c,p=fixture()
        spec=dict(id='synthetic',config=c,model_type='lambda',question='test',seeds=[42],group='anchor')
        with tempfile.TemporaryDirectory() as directory, patch.object(v,'OUTPUT',Path(directory)):
            model,device=v.train_or_resume(spec,42,p)
            summary=json.loads((Path(directory)/'synthetic/seed_42/training_summary.json').read_text())
            self.assertEqual(summary['updates'],4)
            with patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('unexpected retraining')):
                resumed,_=v.train_or_resume(spec,42,p)
            summary=json.loads((Path(directory)/'synthetic/seed_42/training_summary.json').read_text())
            self.assertEqual(summary['new_updates_this_invocation'],0)
            for key,value in model.state_dict().items():
                torch.testing.assert_close(value,resumed.state_dict()[key])

    def test_corruption_preserves_scaling_and_sampling(self):
        c,p=fixture()
        with patch.object(v.m,'prepare_masked_full_universe_data',side_effect=lambda _:deepcopy(p)):
            factual=v.prepare_data(c)
            c['trajectories']['lambda_label_ablation']='within_state_shuffle'
            corrupted=v.prepare_data(c)
        np.testing.assert_array_equal(factual['dataset'].normalizer.lambda_mean,
                                      corrupted['dataset'].normalizer.lambda_mean)
        np.testing.assert_array_equal(factual['dataset'].normalizer.lambda_std,
                                      corrupted['dataset'].normalizer.lambda_std)
        first,_=v.build_loaders(factual,c['train'],42)
        second,_=v.build_loaders(corrupted,c['train'],42)
        x=next(iter(first));y=next(iter(second))
        torch.testing.assert_close(x['trajectory_index'],y['trajectory_index'])
        torch.testing.assert_close(x['end_step'],y['end_step'])
        torch.testing.assert_close(x['actions'],y['actions'])

    def test_interrupted_epoch_checkpoint_resumes_exactly(self):
        c,p=fixture()
        spec=dict(id='synthetic',config=c,model_type='lambda',question='test',seeds=[42],group='anchor')
        save=v.m._atomic_torch_save
        def interrupt_after_first_epoch(payload,path):
            save(payload,path)
            if payload['epoch']==1 and not payload['completed']:
                raise KeyboardInterrupt('simulated kernel interruption after checkpoint')
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(v,'OUTPUT',Path(directory)/'full'):
                full,_=v.train_or_resume(spec,42,p)
            with patch.object(v,'OUTPUT',Path(directory)/'resumed'):
                with patch.object(v.m,'_atomic_torch_save',side_effect=interrupt_after_first_epoch):
                    with self.assertRaises(KeyboardInterrupt):
                        v.train_or_resume(spec,42,p)
                resumed,_=v.train_or_resume(spec,42,p)
            for key,value in full.state_dict().items():
                torch.testing.assert_close(value,resumed.state_dict()[key],rtol=0,atol=0)

    def test_full_evaluation_exports_and_reuses_cache(self):
        c,p=fixture();model=v.build_model(c,p['dataset'],'lambda').eval()
        spec=dict(id='test',model_type='lambda',config=c,group='rolling',seeds=[42],
                  question='test',parent='frozen_v18')
        with tempfile.TemporaryDirectory() as directory,patch.object(v,'OUTPUT',Path(directory)):
            args=(model,p,spec,42,torch.device('cpu'),'development_2020_2021',('2020-01-01','2021-12-31'))
            v.evaluate_and_save(*args)
            tables=v.evidence_tables([spec])
            self.assertFalse(tables['endpoint_bootstrap'].empty)
            self.assertFalse(tables['metrics'].empty)
            self.assertEqual(tables['metrics'].rtg_mode.nunique(),2)
            with patch.object(v,'rollout_grid',side_effect=AssertionError('unexpected reevaluation')):
                v.evaluate_and_save(*args)

    def test_queue_continues_after_failure(self):
        plan=v.experiment_plan()[:2]
        with tempfile.TemporaryDirectory() as directory, patch.object(v,'OUTPUT',Path(directory)):
            with patch.object(v,'prepare_data',side_effect=RuntimeError('synthetic failure')) as prepare:
                status=v.run_experiments(plan)
            self.assertEqual(prepare.call_count,4)
            self.assertTrue((status.training_status=='error').all())


if __name__=='__main__':
    unittest.main()
