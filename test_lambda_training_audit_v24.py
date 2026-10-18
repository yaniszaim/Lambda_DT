"""Synthetic tests only: no WRDS download or research-model training."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import ast
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import lambda_training_audit_v24 as v
from test_lambda_mechanism_v23 import fixture


def setup_fixture(root):
    c, p = fixture()
    c['train']['early_stopping'].update(enabled=False, min_delta=0.)
    spec = dict(id='synthetic', config=c, seeds=[42], model_type='lambda',
                group='training_audit', parent='', question='synthetic check')
    v.register_protocol([spec], root, audit_steps=2)
    v.data_audit(p,c,root)
    return spec,p


class AuditChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_bounded_matched_three_seed_plan(self):
        plan=v.experiment_plan()
        self.assertEqual(len(plan),4)
        self.assertEqual(sum(len(s['seeds']) for s in plan),12)
        for s in plan:
            self.assertEqual(s['seeds'],[42,84,126])
            self.assertEqual(s['config']['model']['hidden_size'],160)
            self.assertTrue(s['config']['model']['condition_on_rtg'])
            self.assertFalse(s['config']['train']['early_stopping']['enabled'])
            self.assertEqual(s['config']['train']['epochs']*s['config']['train']['max_train_batches'],9600)

    def test_protocol_and_data_changes_refuse_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            spec,p=setup_fixture(directory)
            changed=deepcopy(spec);changed['config']['model']['hidden_size']+=8
            with self.assertRaises(ValueError):
                v.register_protocol([changed],directory,audit_steps=2)
            p['full_bundle']['states'][0,0]+=1.
            with self.assertRaises(ValueError):
                v.data_audit(p,spec['config'],directory)

    def test_cpu_backward_repeat_and_loss_identity(self):
        c,p=fixture()
        batch=next(iter(torch.utils.data.DataLoader(p['dataset'],batch_size=2)))
        model=v.v23.build_model(c,p['dataset'],'lambda')
        state=v.cpu_state(model)
        one,_,pred,g=v.one_backward(c,p['dataset'],state,batch,'cpu')
        two,_,pred2,g2=v.one_backward(c,p['dataset'],state,batch,'cpu')
        self.assertTrue(one['finite'])
        self.assertEqual(one['loss'],two['loss'])
        torch.testing.assert_close(pred,pred2,rtol=0,atol=0)
        torch.testing.assert_close(g,g2,rtol=0,atol=0)
        _,components=v.loss_components(model,batch,c)
        torch.testing.assert_close(components['loss'],.05*components['surrogate_loss']+
                                   .65*components['active_share_loss']+.20*components['distribution_loss'])

    def test_numerical_audit_has_real_updates_and_reuses(self):
        with tempfile.TemporaryDirectory() as directory:
            spec,p=setup_fixture(directory)
            report=v.run_numerical_audit([spec],p,directory,steps=2)
            self.assertEqual(len(report),4)
            self.assertTrue((report.cpu_gradient_relative_error==0).all())
            self.assertTrue((report.native_wrapper_prediction_error==0).all())
            self.assertTrue((report.native_wrapper_gradient_relative_error==0).all())
            trace=pd.read_csv(Path(directory)/'audit/matched_updates.csv')
            self.assertTrue((trace.update_norm>0).all())
            with patch.object(v,'matched_updates',side_effect=AssertionError('unexpected updates')):
                v.run_numerical_audit([spec],p,directory,steps=2)

    def test_observation_preserves_training_weights_and_rng(self):
        c,p=fixture()
        c['model']['dropout']=.08
        def run(directory,observe):
            v.set_seed(42)
            model=v.v23.build_model(c,p['dataset'],'lambda')
            train,val=v.v23.build_loaders(p,c['train'],42)
            tc=deepcopy(c['train'])
            tc['checkpoint']=dict(enabled=True,resume=True,every_epochs=1,
                                  path=str(directory/'checkpoint.pt'),signature='test')
            observer=v.TrainingObserver(directory,p,c,train,'cpu') if observe else None
            model,h=v.m.train_masked_model(model,train,val,tc,torch.device('cpu'),True,
                normalizer=p['dataset'].normalizer,training_observer=observer)
            return v.cpu_state(model),torch.get_rng_state(),h
        with tempfile.TemporaryDirectory() as directory:
            one,rng1,h1=run(Path(directory)/'plain',False)
            two,rng2,h2=run(Path(directory)/'observed',True)
        for key in one:
            torch.testing.assert_close(one[key],two[key],rtol=0,atol=0)
        torch.testing.assert_close(rng1,rng2,rtol=0,atol=0)
        self.assertEqual(h1[-1]['train_loss'],h2[-1]['train_loss'])

    def test_completed_fit_reuses_without_optimizer_step(self):
        with tempfile.TemporaryDirectory() as directory:
            spec,p=setup_fixture(directory)
            v.fit(spec,42,p,directory)
            with patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('retrained')):
                v.fit(spec,42,p,directory)
            summary=json.loads((Path(directory)/'synthetic/seed_42/training_summary.json').read_text())
            self.assertEqual(summary['new_updates_this_invocation'],0)

    def test_interruption_resume_matches_uninterrupted_with_diagnostics(self):
        save=v.m._atomic_torch_save
        def interrupt(payload,path):
            save(payload,path)
            if payload.get('epoch')==1 and not payload.get('completed'):
                raise KeyboardInterrupt('simulated restart')
        with tempfile.TemporaryDirectory() as directory:
            a=Path(directory)/'a';b=Path(directory)/'b'
            spec,p=setup_fixture(a)
            v.register_protocol([spec],b,audit_steps=2);v.data_audit(p,spec['config'],b)
            full,_=v.fit(spec,42,p,a)
            with patch.object(v.m,'_atomic_torch_save',side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    v.fit(spec,42,p,b)
            resumed,_=v.fit(spec,42,p,b)
            for key,value in full.state_dict().items():
                torch.testing.assert_close(value,resumed.state_dict()[key],rtol=0,atol=0)
            log=pd.read_csv(b/'synthetic/seed_42/parameter_updates.csv')
            self.assertFalse(log.duplicated(['updates','parameter']).any())

    def test_mps_rng_is_captured_and_restored(self):
        c,p=fixture();train,_=v.v23.build_loaders(p,c['train'],42)
        token=torch.tensor([1,2,3],dtype=torch.uint8)
        with patch.object(torch.backends.mps,'is_available',return_value=True), \
             patch.object(torch.mps,'get_rng_state',return_value=token), \
             patch.object(torch.mps,'set_rng_state') as restore:
            state=v.m._capture_rng_state(train)
            self.assertTrue(torch.equal(state['mps'],token))
            v.m._restore_rng_state(state,train)
            self.assertTrue(torch.equal(restore.call_args.args[0],token))

    def test_evaluation_caches_and_exports_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            spec,p=setup_fixture(directory)
            model=v.v23.build_model(spec['config'],p['dataset'],'lambda')
            args=(model,p,spec,42,torch.device('cpu'),'validation_2021',('2020-12-01','2021-12-31'),directory)
            f=v.evaluate(*args)
            self.assertEqual(len(f),27)
            with patch.object(v.v23,'rollout_grid',side_effect=AssertionError('unexpected inference')):
                v.evaluate(*args)
            with np.load(Path(directory)/'synthetic/seed_42/validation_2021/rollouts.npz') as archive:
                np.testing.assert_allclose(archive['weights'].sum(-1),1.,atol=1e-6)
            tables=v.evidence_tables([spec],directory)
            self.assertEqual(len(tables['endpoints']),2)
            self.assertTrue(tables['rtg_supported'].supported_return_delta.isna().all())

    def test_development_never_trains_missing_model(self):
        with tempfile.TemporaryDirectory() as directory:
            spec,p=setup_fixture(directory)
            with patch.object(v,'fit',side_effect=AssertionError('unexpected fit')):
                status=v.run_development([spec],p,directory)
            self.assertFalse(status.development_2022_2024.any())
            self.assertTrue((Path(directory)/'synthetic/seed_42/development_error.json').exists())

    def test_queue_records_failure_and_continues(self):
        with tempfile.TemporaryDirectory() as directory:
            spec,p=setup_fixture(directory)
            spec['seeds']=[42,84]
            with patch.object(v,'fit',side_effect=RuntimeError('simulated fit failure')) as fit:
                status=v.run_training([spec],p,directory)
            self.assertEqual(fit.call_count,2)
            self.assertTrue((status.status=='error').all())

    def test_numerical_guard_is_not_a_performance_gate(self):
        healthy=pd.DataFrame([dict(finite=True,cpu_prediction_max_error=0.,cpu_gradient_relative_error=0.,
                                   loss=100.,gradient_norm=10000.,study='bad_learner',device='cpu')])
        v.require_numerical_integrity(healthy,pd.DataFrame())
        mismatch=healthy.copy();mismatch['cpu_gradient_relative_error']=50.
        with self.assertRaisesRegex(RuntimeError,'Numerical preflight'):
            v.require_numerical_integrity(mismatch,pd.DataFrame())

    def test_notebook_is_valid_and_every_code_cell_parses(self):
        import nbformat
        notebook=nbformat.read('lambda_dt_training_audit_v24.ipynb',as_version=4)
        nbformat.validate(notebook)
        for i,cell in enumerate(notebook.cells):
            if cell.cell_type=='code':
                ast.parse(cell.source,filename=f'cell {i+1}')


if __name__=='__main__':
    unittest.main()
