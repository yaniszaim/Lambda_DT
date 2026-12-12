"""Fast synthetic tests. Never start a full financial study from these tests."""
from copy import deepcopy
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import lambda_mechanism_v26 as v
import rtg_data_v26 as d
import rtg_evaluation_v26 as e


def fixture():
    dates=pd.DatetimeIndex([x for year in range(2016,2025) for x in pd.bdate_range(f'{year}-01-04',periods=10)])
    n,a=len(dates),6;rng=np.random.default_rng(92)
    mask=np.ones((n,a),np.float32);mask[3:6,0]=0
    states=rng.normal(size=(n,a*3)).astype(np.float32)
    returns=rng.normal(.0003,.012,size=(n,a)).astype(np.float32);returns[:,-1]=.02/252
    b=dict(dates=dates,permnos=[str(i) for i in range(a-1)]+['CASH'],states=states,
        returns=returns,forward_returns=returns,tradable_mask=mask,
        ex_ante_expected_returns=rng.uniform(-.03,.18,(n,a)).astype(np.float32),
        ex_ante_idiosyncratic_variance=rng.uniform(.001,.1,(n,a)).astype(np.float32),
        ex_ante_factor_beta=np.ones((n,a),np.float32),ex_ante_factor_variance=np.full(n,.02,np.float32))
    teachers=[]
    for lam in d.LAMBDAS:
        for j in range(2):
            w=d.fixed_cash(rng.uniform(.01,1,(n,a)).astype(np.float32),mask)
            teachers.append(dict(id=f'{lam}_{j}',strategy_name='controlled',variant={'risk_aversion':lam,'j':j},
                trajectory_lambda=lam,actions=w,rewards=np.sum(w*returns,axis=-1)))
    settings=d.default_settings();settings.update(seeds=[42],epochs=2,batches=2,batch_size=2,
        threads=1,context=3,validation_every=1,validation_samples=20,train_log_samples=10,
        checkpoint_batches=1,bootstrap_resamples=5,extension_epochs=3)
    return b,teachers,settings


def spec(name='test',**overrides):
    opt=v.options();opt.update(context=3);opt.update(overrides)
    return dict(id=name,stage='test',parent='base',resolved_parent='base',overrides=overrides,
                extension=False,question='synthetic',options=opt)


original_config=v.model_config
def tiny_config(s):
    c=original_config(s)
    c['model'].update(hidden_size=16,n_layer=1,n_head=2,asset_hidden_size=8,asset_score_hidden_size=8,dropout=.05)
    return c


class V26Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_manifest_has_all_26_experiments(self):
        p=v.experiment_plan()
        self.assertEqual(len(p),26);self.assertEqual(len({r['id'] for r in p}),26)
        self.assertEqual(v.plan_table().fits.sum(),78)
        self.assertEqual(sum(r['extension'] for r in p),2)
        self.assertEqual(d.configuration()['train']['device'],'cpu')

    def test_no_historical_artifact_dependency(self):
        c=d.configuration()
        self.assertEqual(c['model']['hidden_size'],160)
        self.assertEqual(c['model']['n_layer'],3)
        self.assertFalse(c['trajectories']['lambda_teacher_ensemble']['enabled'])

    def test_episode_boundaries_and_reward_conservation(self):
        b,t,s=fixture();p=d.prepare(b,t,s,v.options());ds=p['dataset']
        self.assertTrue(np.all(ds.ends[:ds.fit_stop]<=ds.fit_stop))
        for teacher in p['teachers']:
            for i in range(len(b['dates'])-1):
                if ds.starts[i]==ds.starts[i+1]:
                    self.assertAlmostEqual(float(teacher['raw_rtg'][i]-teacher['raw_rtg'][i+1]),float(teacher['rewards'][i]),places=6)
        self.assertLess(ds.fit_stop,ds.val_start)
        self.assertTrue(np.all(ds.sample(0,ds.val_start)['attention_mask'][:-1].numpy()==0))

    def test_future_returns_cannot_change_training_labels_or_normalizers(self):
        b,t,s=fixture()
        for mode in ['raw','average','log','excess','percentile','residual','expected','utility']:
            with self.subTest(mode=mode):
                opt=dict(v.options(),rtg=mode)
                p=d.prepare(b,t,s,opt);fit=p['dataset'].fit_stop
                bb=deepcopy(b);tt=deepcopy(t);bb['forward_returns'][fit:]*=2
                for x in tt:x['rewards'][fit:]*=2
                q=d.prepare(bb,tt,s,opt)
                for a,z in zip(p['teachers'],q['teachers']):
                    np.testing.assert_allclose(a['returns_to_go'][:fit],z['returns_to_go'][:fit],atol=1e-6)
                self.assertEqual(p['codec'].mean,q['codec'].mean)
                self.assertEqual(p['codec'].std,q['codec'].std)

    def test_shuffle_training_only_and_episode_coherent(self):
        b,t,s=fixture();p=d.prepare(b,t,s,dict(v.options(),shuffle=True));ds=p['dataset']
        for members in ds.by_lambda.values():
            for a in np.unique(ds.starts[:ds.fit_stop]):
                end=ds.ends[a]
                sources=[ds.trajectories[i]['returns_to_go'][a:end] for i in members]
                for i in members:self.assertTrue(any(np.array_equal(ds.corrupted[i][a:end],x) for x in sources))
        for i,x in enumerate(ds.trajectories):
            np.testing.assert_array_equal(ds.corrupted[i][ds.fit_stop:],x['returns_to_go'][ds.fit_stop:])
        a=ds.sample(0,ds.val_start);z=ds.sample(0,ds.val_start,factual=True)
        torch.testing.assert_close(a['returns_to_go'],z['returns_to_go'])

    @patch.object(v,'model_config',side_effect=tiny_config)
    def test_every_architecture_and_loss_has_finite_gradients(self,_):
        b,t,s=fixture()
        variants=[dict(kind='standard'),dict(kind='mlp'),dict(interface='return_concat'),
                  dict(interface='token',joint_film=True),dict(larger=True)]
        variants += [dict(loss=x) for x in ['imitation','mse','utility','paired','auxiliary']]
        for x in variants:
            with self.subTest(x=x):
                sp=spec(**x);p=d.prepare(b,t,s,sp['options']);ds=p['dataset'];v.calibrate_losses(ds)
                model=v.Policy(sp,ds);batch=ds.batch([(0,4),(1,4)],paired=x.get('loss')=='paired')
                terms=v.loss_terms(model,batch,ds,s);terms['objective'].backward()
                self.assertTrue(all(torch.isfinite(x.grad).all() for x in model.parameters() if x.grad is not None))

    @patch.object(v,'model_config',side_effect=tiny_config)
    def test_no_rtg_invariance_including_joint_modulation(self,_):
        b,t,s=fixture()
        for x in [dict(),dict(joint_film=True,interface='token'),dict(kind='mlp')]:
            sp=spec(rtg_enabled=False,**x);p=d.prepare(b,t,s,sp['options'])
            model=v.Policy(sp,p['dataset']).eval();batch=p['dataset'].batch([(0,4)])
            with torch.no_grad():
                a=model(batch);batch['returns_to_go']+=100;z=model(batch)
            torch.testing.assert_close(a,z,rtol=0,atol=0)

    @patch.object(v,'model_config',side_effect=tiny_config)
    def test_resume_is_exact_and_completed_fits_do_not_train(self,_):
        b,t,s=fixture();sp=spec();p=d.prepare(b,t,s,sp['options'])
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=root/'a';z=root/'z';v.register(s,a);v.register(s,z)
            full=v.fit(sp,42,p,s,a)
            with self.assertRaises(InterruptedError):v.fit(sp,42,p,s,z,interrupt_after=1)
            resumed=v.fit(sp,42,p,s,z)
            for k in full.state_dict():torch.testing.assert_close(full.state_dict()[k],resumed.state_dict()[k],rtol=0,atol=0)
            v.fit(sp,42,p,s,z)
            summary=d.read_json(z/'runs/test/seed_42/summary.json')
            self.assertEqual(summary['new_updates'],0)
            settings=dict(s,epochs=3)
            with self.assertRaisesRegex(ValueError,'Incompatible'):v.fit(sp,42,p,settings,z)

    @patch.object(v,'model_config',side_effect=tiny_config)
    def test_rollouts_all_encodings_and_goal_updates(self,_):
        b,t,s=fixture()
        for mode in ['raw','average','log','excess','percentile','residual','expected','utility']:
            with self.subTest(mode=mode):
                sp=spec(rtg=mode);p=d.prepare(b,t,s,sp['options']);model=v.Policy(sp,p['dataset']).eval()
                sweep=[dict(lambda_value=1.,quantile=q,request_type='within_lambda') for q in [.1,.9]]
                result=e.rollout(model,p,s,sweep)
                if mode!='expected':np.testing.assert_allclose(result['goals'][:,1:],result['goals'][:,:-1]-result['goal_increments'][:,:-1],atol=1e-6)
                else:
                    h=p['codec'].horizons[result['indices']]
                    rates=result['goals']/h
                    np.testing.assert_allclose(rates,rates[:,:1]*np.ones_like(rates),atol=1e-6)
                np.testing.assert_allclose(result['weights'].sum(-1),1,atol=1e-6)
                np.testing.assert_allclose(result['weights'][:,:,-1],.05,atol=1e-6)
                metrics,yearly=e.summarize_rollout(result,sweep,p)
                self.assertTrue(np.isfinite(metrics.annualized_return).all())

    def test_causal_teacher_forecasts_and_common_constraints(self):
        b,t,s=fixture();s['teacher_iterations']=5;s['rebalance']=2
        for family in s['teacher_signals']:
            mu=d.causal_forecasts(b,family,.35,17)
            changed=deepcopy(b);changed['returns'][20:]+=100;changed['ex_ante_expected_returns'][20:]+=20
            zz=d.causal_forecasts(changed,family,.35,17)
            np.testing.assert_array_equal(mu[:20],zz[:20])
            w=d.controlled_actions(b,mu,1.,s,17)
            np.testing.assert_allclose(w.sum(-1),1,atol=1e-6)
            self.assertLess(np.max(np.abs(w*(1-b['tradable_mask']))),1e-7)

    def test_flat_curves_do_not_count_as_control(self):
        frame=pd.DataFrame([dict(study='x',seed=42,period='dev',lambda_value=1.,
            quantile=q,request_type='within_lambda',annualized_return=.05,support_fraction=1.) for q in [.1,.5,.9]])
        row=e.sensitivity_table(frame).iloc[0]
        self.assertTrue(row.flat);self.assertFalse(row.return_effect_above_threshold)
        self.assertEqual(row.adjacent_positive_fraction,0)

    def test_no_lambda_baseline_has_no_conditional_encoder_leak(self):
        b,t,s=fixture()
        for mode in ['percentile','residual']:
            p=d.prepare(b,t,s,dict(v.options(),rtg=mode,kind='standard'))
            codec=p['codec'];steps=np.array([p['dataset'].val_start])
            np.testing.assert_array_equal(codec.encode([.05],steps,.05),codec.encode([.05],steps,20.))

    @patch.object(v,'model_config',side_effect=tiny_config)
    def test_evaluation_resume_and_portfolio_output(self,_):
        b,t,s=fixture();sp=spec();p=d.prepare(b,t,s,sp['options'])
        with tempfile.TemporaryDirectory() as root:
            v.register(s,root);model=v.fit(sp,42,p,s,root)
            a=v.evaluate_policy(model,p,sp,42,s,root)
            z=v.evaluate_policy(model,p,sp,42,s,root)
            np.testing.assert_allclose(a.annualized_return,z.annualized_return)
            path=Path(root)/'runs/test/seed_42/validation_screen/paths.npz'
            with np.load(path,allow_pickle=False) as arrays:
                self.assertEqual(arrays['weights'].shape[-1],len(b['permnos']))
            self.assertFalse((Path(root)/'evaluation_lock.json').exists())

    def test_notebook_code_compiles(self):
        path=Path(__file__).with_name('lambda_dt_rtg_v26.ipynb')
        if not path.exists():self.skipTest('Notebook is being constructed')
        notebook=json.loads(path.read_text())
        for cell in notebook['cells']:
            if cell['cell_type']=='code':ast.parse(''.join(cell['source']))

    @patch.object(v,'model_config',side_effect=tiny_config)
    def test_full_staged_integration_and_continuation(self,_):
        b,t,s=fixture();s.update(epochs=1,batches=1,extension_epochs=2,validation_samples=10,train_log_samples=10)
        with tempfile.TemporaryDirectory() as root, patch.object(d,'load_market',return_value=b), \
                patch.object(d,'teacher_bank',return_value=t):
            v.register(s,root)
            for stage in ['T','R','I','L','B','C']:v.run_stage(stage,s,root)
            status=v.status_table(root)
            self.assertEqual(len(status),26);self.assertTrue(status.completed.all())
            names=v.extend_finalists(s,root)
            self.assertEqual(len(names),3)
            lock=v.lock_evaluation(s,root);self.assertEqual(len(lock),29)
            frame=v.run_development(s,root)
            self.assertTrue((frame.period=='development').any())
            confirmation=v.run_confirmation(s,root)
            self.assertEqual(set(confirmation.fold),{2018,2020})
            with patch.object(v.plt,'show'):
                v.plot_results(root,s)
            self.assertTrue((Path(root)/'summary/evidence_map.csv').exists())
            before=v.status_table(root).set_index('id').updates.to_dict()
            v.run_stage('C',s,root)
            self.assertEqual(v.status_table(root).set_index('id').updates.to_dict(),before)

    def test_every_notebook_code_cell_from_clean_namespace(self):
        import nbformat
        notebook=nbformat.read('lambda_dt_rtg_v26.ipynb',as_version=4)
        nbformat.validate(notebook)
        cells=[cell.source for cell in notebook.cells if cell.cell_type=='code']
        namespace={}
        exec(compile(cells[0],'v26_notebook_cell_1','exec'),namespace)
        b,t,s=fixture();s.update(epochs=1,batches=1,extension_epochs=2,
            validation_samples=10,train_log_samples=10)
        control=v.synthetic_controls
        with tempfile.TemporaryDirectory() as root, patch.object(v,'model_config',side_effect=tiny_config), \
                patch.object(d,'load_market',return_value=b), patch.object(d,'teacher_bank',return_value=t), \
                patch.object(v,'synthetic_controls',side_effect=lambda seeds:control(seeds,steps=5)), \
                patch.object(v,'plot_results',side_effect=lambda root,settings:v.write_evidence_summary(root,v.collect_results(root,settings))):
            namespace.update(SETTINGS=s,OUTPUT_DIR=Path(root),display=lambda *args:None)
            for index,source in enumerate(cells[1:],2):
                exec(compile(source,f'v26_notebook_cell_{index}','exec'),namespace)
            self.assertEqual(len(namespace['portfolio_weights'].columns),len(b['permnos']))
            self.assertTrue((Path(root)/'summary/paired_control_effects.csv').exists())
            self.assertTrue((Path(root)/'evaluation_lock.json').exists())


if __name__=='__main__':unittest.main()
