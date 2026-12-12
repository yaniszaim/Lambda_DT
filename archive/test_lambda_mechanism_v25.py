"""Synthetic integration checks; never train the real research models."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import lambda_mechanism_v25 as v
from test_lambda_mechanism_v23 import fixture


def rich_fixture():
    c,p=fixture()
    c['train']['early_stopping'].update(enabled=False,min_delta=0.)
    c['train']['validation_embargo_steps']=4
    c['train']['validation_max_batches']=8
    c['train']['rtg_dropout_probability']=0.
    c['trajectories']['rtg_resegment_end_dates']=['2020-12-31','2021-12-31']
    b=p['train_bundle']; teachers=[];rng=np.random.default_rng(41)
    for lam in [.05,1.,20.]:
        for variant in range(3):
            t=dict(p['trajectories'][0])
            weights=rng.uniform(.1,1.,b['tradable_mask'].shape)*b['tradable_mask']
            weights=weights/weights.sum(-1,keepdims=True)
            rewards=(weights*b['forward_returns']).sum(-1).astype(np.float32)
            t.update(id=f'{lam}_{variant}',variant={'risk_aversion':lam,'variant':variant},
                trajectory_lambda=lam,lambdas=np.full(len(weights),lam,np.float32),
                actions=weights.astype(np.float32),rewards=rewards,
                returns_to_go=v.m._segmented_returns_to_go(rewards,b['dates'],c['trajectories']['rtg_resegment_end_dates']))
            teachers.append(t)
    p['trajectories']=teachers
    p['dataset']=v.m.MaskedTrajectoryDataset(b['states'],b['forward_returns'],b['tradable_mask'],
        b['dates'],teachers,4,1,normalizer_fit_length=4,
        **{k:b[k] for k in b if k.startswith('ex_ante_')})
    with patch.object(v.m,'prepare_masked_full_universe_data',return_value=p):
        p=v.v23.prepare_data(c)
    return c,p


def synthetic_spec(c,name='A_consensus',stage='A',mode='none',seeds=None,reuse=None):
    config=deepcopy(c);config['study']['run_name']=name
    return dict(id=name,stage=stage,group=stage,intervention=mode,config=config,
        seeds=[42] if seeds is None else seeds,reuse_seeds=[] if reuse is None else reuse,
        corruption_seed=90210,model_type='lambda',parent='',question='synthetic test')


def setup_anchor(root,c,p,periods):
    root=Path(root)
    old=synthetic_spec(c,'A_zero_token_film')
    v.audit.register_protocol([old],root,audit_steps=2)
    v.audit.data_audit(p,c,root)
    model,device=v.audit.fit(old,42,p,root)
    for period,dates in periods.items():v.audit.evaluate(model,p,old,42,device,period,dates,root)
    return old


class ContinuationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_plan_keeps_working_baseline_and_fourteen_fits(self):
        plan=v.experiment_plan()
        self.assertEqual(sum(len(s['seeds'])-len(s['reuse_seeds']) for s in plan),14)
        self.assertEqual(v.effective_config(plan[0]['config']),v.effective_config(v.anchor_spec()['config']))
        for s in plan:
            self.assertEqual(s['seeds'],[42,84,126])
            self.assertEqual(s['config']['train']['device'],'cpu')
            self.assertEqual(s['config']['train']['epochs']*s['config']['train']['max_train_batches'],9600)
            self.assertFalse(s['config']['train']['early_stopping']['enabled'])
            self.assertFalse(s['config']['train']['lambda_control']['enabled'])
        self.assertFalse(plan[3]['config']['model']['condition_on_rtg'])
        self.assertEqual([s['stage'] for s in plan],['A','B','C','C','C'])

    def test_training_only_lambda_shuffle_and_factual_validation(self):
        c,p=rich_fixture();s=synthetic_spec(c,'B','B','lambda')
        q=v.intervene(p,s)
        end=int(v.split_steps(p,c)[0].max())+1
        left=np.stack([t['lambdas'] for t in p['trajectories']])
        right=np.stack([t['lambdas'] for t in q['trajectories']])
        np.testing.assert_array_equal(np.sort(left,axis=0),np.sort(right,axis=0))
        np.testing.assert_array_equal(left[:,end:],right[:,end:])
        self.assertFalse(np.array_equal(left[:,:end],right[:,:end]))
        for a,b in zip(p['trajectories'],q['trajectories']):
            np.testing.assert_array_equal(a['returns_to_go'],b['returns_to_go'])
            np.testing.assert_array_equal(a['actions'],b['actions'])
        with tempfile.TemporaryDirectory() as root:
            v.audit_prepared(p,q,s,root)
            saved=v.read_json(v.experiment_root(s,root)/'intervention_audit.json')
            self.assertTrue(saved['factual_validation'])

    def test_rtg_shuffle_preserves_within_lambda_marginal_not_mean(self):
        c,p=rich_fixture();s=synthetic_spec(c,'C','C','rtg');q=v.intervene(p,s)
        for lam in [.05,1.,20.]:
            a=np.stack([t['returns_to_go'] for t in p['trajectories'] if np.isclose(v.m._teacher_lambda_value(t),lam)])
            b=np.stack([t['returns_to_go'] for t in q['trajectories'] if np.isclose(v.m._teacher_lambda_value(t),lam)])
            np.testing.assert_array_equal(np.sort(a,axis=0),np.sort(b,axis=0))
        self.assertIs(q['dataset'].normalizer,p['dataset'].normalizer)
        self.assertIs(q['sampling_dataset'],p['sampling_dataset'])

    def test_supported_requests_and_no_rtg_invariance(self):
        c,p=rich_fixture();requests=v.supported_scenarios(p)
        self.assertEqual(len(requests),9)
        self.assertTrue(all(s['training_rtg_lower']<=s['target_rtg']<=s['training_rtg_upper'] for s in requests))
        c['model']['condition_on_rtg']=False
        model=v.v23.build_model(c,p['dataset'],'lambda').eval()
        batch=next(iter(torch.utils.data.DataLoader(p['dataset'],batch_size=2)))
        one=v.m._predict(model,batch,True)
        batch['returns_to_go']+=40
        torch.testing.assert_close(one,v.m._predict(model,batch,True),rtol=0,atol=0)

    def test_transfer_formula_is_sufficient(self):
        c,p=rich_fixture();model=v.v23.build_model(c,p['dataset'],'lambda')
        result=v.transfer_diagnostics(model,p,c,samples=2)
        self.assertTrue(np.isfinite(result.select_dtypes(include='number')).all().all())
        self.assertTrue((result.student_risk_gap >= result.teacher_risk_gap-result.risk_error_sum-1e-8).all())
        self.assertTrue((result.risk_error_sum <= result.l2_sufficient_error_bound+1e-8).all())

    def test_study_signature_rejects_scientific_changes(self):
        c,p=rich_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=root/'anchor';a.mkdir()
            old=synthetic_spec(c,'A_zero_token_film')
            v._json(a/'protocol.json',dict(plan=[old]))
            v._json(a/'A_zero_token_film/seed_42/training_summary.json',dict(successful_invocation_seconds=1.))
            s=synthetic_spec(c)
            v.register_study([s],root/'out',a)
            v.register_study([s],root/'out',a)
            s['config']['model']['dropout']+=.01
            with self.assertRaisesRegex(ValueError,'NEW OUTPUT_DIR'):
                v.register_study([s],root/'out',a)

    def test_all_stage_integration_readonly_reuse_reporting_and_resume(self):
        c,p=rich_fixture()
        periods={name:('2020-12-01','2021-12-31') for name in v.PERIODS}
        with tempfile.TemporaryDirectory() as directory, patch.object(v,'PERIODS',periods), \
             patch.object(v.audit,'PERIODS',periods):
            root=Path(directory);anchor=root/'anchor';output=root/'new'
            setup_anchor(anchor,c,p,periods)
            baseline=synthetic_spec(c,seeds=[42,84],reuse=[42])
            corrupt=synthetic_spec(c,'B','B','lambda')
            factual=synthetic_spec(c,'C_factual','C')
            no=synthetic_spec(c,'C_none','C');no['config']['model']['condition_on_rtg']=False
            shuffle=synthetic_spec(c,'C_shuffle','C','rtg')
            plan=[baseline,corrupt,factual,no,shuffle]
            v.register_study(plan,output,anchor)
            before={str(f):v.file_hash(f) for f in anchor.rglob('*') if f.is_file()}
            with patch.object(v.v23,'prepare_data',return_value=p):
                for stage in ['A','B','C']:v.run_stage(stage,plan,output,anchor)
            after={str(f):v.file_hash(f) for f in anchor.rglob('*') if f.is_file()}
            self.assertEqual(before,after)
            status=v.status_table(plan,output,anchor)
            self.assertTrue(status.supplementary.all())
            tables=v.collect_evidence(plan,output,anchor)
            self.assertEqual(len(tables['training']),6)
            self.assertFalse(tables['rtg_direction'].empty)
            boot=v.bootstrap_evidence(plan,output,anchor,resamples=5)
            self.assertEqual(len(boot),6*2*3)
            with patch.object(v.v23,'prepare_data',return_value=p), \
                 patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('unexpected new update')), \
                 patch.object(v.v23,'rollout_grid',side_effect=AssertionError('unexpected new inference')):
                for stage in ['A','B','C']:v.run_stage(stage,plan,output,anchor)
            self.assertEqual(before,{str(f):v.file_hash(f) for f in anchor.rglob('*') if f.is_file()})
            with patch.object(v.audit.plt,'show'):
                v.plot_results(tables,plan,output,anchor)
            # Missing stages produce pending rows, not a fictitious success.
            missing=synthetic_spec(c,'pending','C')
            self.assertEqual(v.status_table([missing],output,anchor).iloc[0].status,'not run')
            # A different data fingerprint cannot reuse the pilot.
            audit_path=v.experiment_root(baseline,output)/'data_audit.json'
            data=v.read_json(audit_path);data['signature']='changed';v._json(audit_path,data)
            with self.assertRaisesRegex(ValueError,'fingerprint'):
                v.verify_anchor(baseline,p,output,anchor)

    def test_notebook_parses_defaults_and_seven_goal_scope(self):
        import nbformat
        notebook=nbformat.read('lambda_dt_mechanism_v25.ipynb',as_version=4)
        nbformat.validate(notebook)
        for i,cell in enumerate(notebook.cells):
            if cell.cell_type=='code':ast.parse(cell.source,filename=f'cell {i+1}')
        settings=next(c.source for c in notebook.cells if c.cell_type=='code')
        self.assertIn('RUN_A = True',settings)
        self.assertIn('RUN_B = False',settings)
        self.assertIn('RUN_C = False',settings)
        self.assertEqual(len(v.goals_table()),7)

    def test_every_notebook_code_cell_runs_on_synthetic_data(self):
        import nbformat
        c,p=rich_fixture()
        periods={name:('2020-12-01','2021-12-31') for name in v.PERIODS}
        with tempfile.TemporaryDirectory() as directory, patch.object(v,'PERIODS',periods), \
             patch.object(v.audit,'PERIODS',periods), patch.object(v.audit.plt,'show'):
            torch.set_num_threads(4)  # Match the notebook's explicit setting.
            try:
                root=Path(directory);anchor=root/'anchor';output=root/'notebook'
                setup_anchor(anchor,c,p,periods)
                plan=[synthetic_spec(c,seeds=[42,84],reuse=[42]),
                    synthetic_spec(c,'B_shuffled_lambda','B','lambda'),
                    synthetic_spec(c,'C_factual_rtg','C'),
                    synthetic_spec(c,'C_no_rtg','C'),
                    synthetic_spec(c,'C_shuffled_rtg','C','rtg')]
                plan[3]['config']['model']['condition_on_rtg']=False
                notebook=nbformat.read('lambda_dt_mechanism_v25.ipynb',as_version=4)
                with patch.object(v,'experiment_plan',return_value=plan), \
                     patch.object(v.v23,'prepare_data',return_value=p), \
                     patch('IPython.display.display'):
                    namespace={}
                    for i,cell in enumerate(notebook.cells):
                        if cell.cell_type!='code':continue
                        source=cell.source.replace("Path('data/outputs/lambda_mechanism_v25')",f'Path({str(output)!r})')
                        source=source.replace("Path('data/outputs/lambda_training_audit_v24_cpu_pilot')",f'Path({str(anchor)!r})')
                        source=source.replace('RUN_B = False','RUN_B = True').replace('RUN_C = False','RUN_C = True')
                        source=source.replace('BOOTSTRAP_RESAMPLES = 500','BOOTSTRAP_RESAMPLES = 5')
                        exec(compile(source,f'notebook cell {i+1}','exec'),namespace)
                self.assertTrue(namespace['status'].supplementary.all())
                self.assertFalse(namespace['evidence']['paired_validation'].empty)
            finally:
                torch.set_num_threads(1)

    def test_interrupted_stage_resumes_same_weights(self):
        c,p=rich_fixture()
        periods={name:('2020-12-01','2021-12-31') for name in v.PERIODS}
        with tempfile.TemporaryDirectory() as directory, patch.object(v,'PERIODS',periods), \
             patch.object(v.audit,'PERIODS',periods), patch.object(v.v23,'prepare_data',return_value=p):
            root=Path(directory);anchor=root/'anchor'
            setup_anchor(anchor,c,p,periods)
            spec=synthetic_spec(c,seeds=[42,84],reuse=[42]);plan=[spec]
            first=root/'full';second=root/'restart'
            v.register_study(plan,first,anchor);v.register_study(plan,second,anchor)
            v.run_stage('A',plan,first,anchor)
            save=v.m._atomic_torch_save
            def interrupt(payload,path):
                save(payload,path)
                if payload.get('epoch')==1 and not payload.get('completed'):
                    raise KeyboardInterrupt('simulated laptop restart')
            with patch.object(v.m,'_atomic_torch_save',side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):v.run_stage('A',plan,second,anchor)
            v.run_stage('A',plan,second,anchor)
            a=v.load_selected(spec,84,p,first,anchor)
            b=v.load_selected(spec,84,p,second,anchor)
            for key,value in a.state_dict().items():
                torch.testing.assert_close(value,b.state_dict()[key],rtol=0,atol=0)


if __name__=='__main__':
    unittest.main()
