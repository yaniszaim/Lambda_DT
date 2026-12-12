"""CPU positive-control continuation: replication, lambda labels, and RTG support.

Reuse the audited trainer without changing historical code or checkpoints. Each
experiment has its own immutable manifest; execution switches are not scientific
settings. Label interventions affect training only, never factual validation.
"""
from __future__ import annotations

from copy import copy, deepcopy
import gc
import hashlib
import json
from pathlib import Path
import time
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

import lambda_training_audit_v24 as audit

v23, m = audit.v23, audit.m
OUTPUT = Path('data/outputs/lambda_mechanism_v25')
ANCHOR = Path('data/outputs/lambda_training_audit_v24_cpu_pilot')
SEEDS = [42, 84, 126]
PERIODS = dict(audit.PERIODS)
_json, _csv, _hash = v23._json, v23._csv, v23._hash
SOURCE_FILES = sorted(set(audit.SOURCE_FILES + [
    'lambda_mechanism_v25.py', 'experiment_config.py', 'experiment_runner.py',
    'features.py', 'strategies.py', 'dataset.py', 'decision_transformer.py',
    'lambda_decision_transformer.py', 'heldout_frontier_v18.py',
    'lambda_mechanism_v17.py', 'lambda_mechanism_v16.py',
    'frontier_transfer_v15.py', 'frontier_publication_v14.py',
    'frontier_recovery_v13.py', 'frontier_recovery_v12.py',
]))


def read_json(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def anchor_spec(anchor=ANCHOR):
    specs = read_json(Path(anchor) / 'protocol.json')['plan']
    if len(specs) != 1 or specs[0]['id'] != 'A_zero_token_film':
        raise ValueError('Expected the completed, one-configuration V24 CPU pilot.')
    return specs[0]


def effective_config(config):
    c = deepcopy(config)
    c.pop('seed', None)
    c['study'].pop('run_name', None)
    c['study'].pop('output_dir', None)
    return c


def experiment_plan(anchor=ANCHOR):
    """Five configurations, 15 seed records, 14 NEW fits. No capacity search."""
    base = deepcopy(anchor_spec(anchor)['config'])
    if base['train']['device'] != 'cpu':
        raise ValueError('This continuation requires the CPU positive control.')
    variants = deepcopy(base)
    variants['trajectories'].update(lambda_teacher_ensemble={'enabled': False},
        teacher_disk_cache_dir='data/processed/v21_variant_teacher_cache',
        fixed_cash_weight_relabel=0.05)
    definitions = [
        ('A_consensus', 'A', 'none', base, '',
         'Does the successful CPU lambda response reproduce on two additional seeds?'),
        ('B_shuffled_lambda', 'B', 'lambda', base, 'A_consensus',
         'Does breaking the training teacher/lambda association remove useful risk control?'),
        ('C_factual_rtg', 'C', 'none', variants, 'A_consensus',
         'Do separate causal teacher variants create usable within-state, within-lambda RTG support?'),
        ('C_no_rtg', 'C', 'none', variants, 'C_factual_rtg',
         'Does factual RTG improve learning/control relative to the same model ignoring RTG?'),
        ('C_shuffled_rtg', 'C', 'rtg', variants, 'C_factual_rtg',
         'Does RTG meaning matter, holding its datewise, within-lambda marginal distribution fixed?'),
    ]
    plan = []
    for name, stage, intervention, source, parent, question in definitions:
        c = deepcopy(source)
        c['study'].update(run_name=name, output_dir=str(OUTPUT))
        if name == 'C_no_rtg':
            c['model']['condition_on_rtg'] = False
        plan.append(dict(id=name, stage=stage, group=stage, intervention=intervention,
            config=c, seeds=SEEDS.copy(), reuse_seeds=[42] if stage == 'A' else [],
            corruption_seed=90210, model_type='lambda', parent=parent, question=question))
    return plan


def plan_table(plan, anchor=ANCHOR):
    old = Path(anchor)/anchor_spec(anchor)['id']/'seed_42'/'training_summary.json'
    reference_hours = read_json(old)['successful_invocation_seconds']/3600
    rows = []
    for s in plan:
        c = s['config']; fits = len(s['seeds'])-len(s['reuse_seeds'])
        updates = c['train']['epochs']*c['train']['max_train_batches']
        rows.append(dict(stage=s['stage'], study=s['id'], new_fits=fits,
            reused_fits=len(s['reuse_seeds']), epochs=c['train']['epochs'],
            updates_per_fit=updates, new_updates=fits*updates,
            rough_training_hours=fits*reference_hours,
            rtg_enabled=c['model']['condition_on_rtg'], question=s['question']))
    return pd.DataFrame(rows)


def register_study(plan, output=OUTPUT, anchor=ANCHOR):
    """Flags can change between sessions; science/code/data cannot change silently."""
    output, anchor = Path(output), Path(anchor)
    env = audit.environment()
    payload = dict(schema=1, plan=plan, periods=PERIODS,
        sources={f: file_hash(f) for f in SOURCE_FILES},
        runtime={k: env[k] for k in ['python','torch','numpy','pandas','threads','machine','numerics','packages']},
        anchor=str(anchor.resolve()), anchor_protocol=file_hash(anchor/'protocol.json'),
        label_interventions='training only; factual normalization, sampling and validation',
        selection='full budget; minimum 2021 selection score, not development return',
        development='2022-2024 repeatedly inspected; not an untouched final test')
    signature = _hash(payload)
    path = output/'study.json'
    if path.exists() and read_json(path)['signature'] != signature:
        raise ValueError(f'Code/config/runtime changed. Use a NEW OUTPUT_DIR, not {output}.')
    if any(s['config']['train']['device'] != 'cpu' for s in plan):
        raise ValueError('Do not silently switch the verified CPU study to auto/MPS.')
    _json(path, dict(signature=signature, **payload))
    _json(output/'environment.json', env)
    table = plan_table(plan, anchor)
    _csv(output/'plan.csv', table)
    print(f"{table.new_fits.sum()} new fits, {table.new_updates.sum():,} updates if ALL stages enabled.")
    print(f"Pilot-based training estimate: {table.rough_training_hours.sum():.1f} hours plus data/evaluation; not a guarantee.")
    return table


def experiment_root(spec, output=OUTPUT):
    return Path(output)/'experiments'/spec['id']


def record_directory(spec, seed, output=OUTPUT, anchor=ANCHOR):
    if seed in spec['reuse_seeds']:
        return Path(anchor)/anchor_spec(anchor)['id']/f'seed_{seed}'
    return experiment_root(spec, output)/spec['id']/f'seed_{seed}'


def analysis_directory(spec, seed, output=OUTPUT):
    return Path(output)/'analysis'/spec['id']/f'seed_{seed}'


def split_steps(prepared, config):
    train, val = v23.build_loaders(prepared, config['train'], 42)
    d = prepared['dataset']
    ends = np.array([d.samples[i][1] for i in train.dataset.indices])
    val_ends = np.array([d.samples[i][1] for i in val.dataset.indices])
    return ends, val_ends


def intervene(factual, spec):
    """Share large immutable arrays; copy only labels and the dataset wrapper."""
    mode = spec['intervention']
    p = dict(factual)
    p['sampling_dataset'] = factual.get('sampling_dataset', factual['dataset'])
    if mode == 'none':
        return p
    key = 'lambdas' if mode == 'lambda' else 'returns_to_go'
    ends, val_ends = split_steps(factual, spec['config'])
    cutoff = int(ends.max()) + 1
    if cutoff > int(val_ends.min()) - factual['dataset'].context_length + 1:
        raise ValueError('Training intervention would overlap a validation context window.')
    teachers = [dict(t) for t in factual['trajectories']]
    training_labels = [dict(t, **{key: np.array(t[key][:cutoff], copy=True)}) for t in teachers]
    v23.shuffle_at_each_date(training_labels, key, spec['corruption_seed'], within_lambda=mode=='rtg')
    for t, corrupted in zip(teachers, training_labels):
        t[key] = np.array(t[key], copy=True)
        t[key][:cutoff] = corrupted[key]
    d = copy(factual['dataset'])
    d.trajectories = teachers
    p.update(dataset=d, trajectories=teachers)
    return p


def audit_prepared(factual, prepared, spec, output=OUTPUT):
    """Real-data integrity, teacher support, and intervention invariants."""
    root = experiment_root(spec, output)
    audit.data_audit(prepared, spec['config'], root)
    d = factual['dataset']; b = factual['train_bundle']
    ends, val_ends = split_steps(factual, spec['config'])
    cutoff = int(ends.max()) + 1
    val_start = int(val_ends.min()) - d.context_length + 1
    if d.normalizer_fit_length > val_start or ends.max() >= val_start:
        raise ValueError('Train/validation contexts or normalization overlap.')
    # Caches may use float16 actions; allow their measured quantization error.
    rows = []
    mask = b['tradable_mask']
    for original, changed in zip(factual['trajectories'], prepared['trajectories']):
        w = np.asarray(original['actions'], dtype=np.float32)
        if not np.isfinite(w).all() or w.min() < -1e-7:
            raise ValueError('Nonfinite or negative teacher action.')
        sum_error = float(np.abs(w.sum(-1)-1).max())
        mask_error = float(np.abs(w*(1-mask)).max())
        if sum_error > .002 or mask_error > 1e-6:
            raise ValueError('Teacher violates simplex/tradability constraints.')
        for key in ['actions', 'rewards']:
            np.testing.assert_array_equal(original[key], changed[key])
        for key in ['lambdas', 'returns_to_go']:
            np.testing.assert_array_equal(original[key][cutoff:], changed[key][cutoff:])
        reward_error = float(np.abs(np.sum(w*b['forward_returns'], axis=1)-original['rewards']).max())
        if not np.isfinite(reward_error) or reward_error > .002:
            raise ValueError('Teacher rewards do not agree with saved actions/forward returns.')
        rows.append(dict(trajectory=original['id'], lambda_value=m._teacher_lambda_value(original),
            sum_error=sum_error, mask_error=mask_error, reward_reconstruction_error=reward_error,
            mean_cash=float(w[:,-1].mean()), max_weight=float(w[:,:-1].max()),
            mean_effective_assets=float((1/np.maximum((w*w).sum(-1),1e-12)).mean())))
    for key in vars(d.normalizer):
        np.testing.assert_array_equal(getattr(d.normalizer,key), getattr(prepared['dataset'].normalizer,key))
    # Compare sampler draws without changing a fit's RNG stream (fits reseed).
    left, lv = v23.build_loaders(factual, spec['config']['train'], 42)
    right, rv = v23.build_loaders(prepared, spec['config']['train'], 42)
    x, y = next(iter(left)), next(iter(right))
    for key in ['trajectory_index','end_step','actions','states']:
        torch.testing.assert_close(x[key], y[key], rtol=0, atol=0)
    for x, y in zip(lv, rv):
        for key in ['actions','returns_to_go','lambdas']:
            torch.testing.assert_close(x[key], y[key], rtol=0, atol=0)
    _csv(root/'teacher_integrity.csv', pd.DataFrame(rows))
    _csv(root/'rtg_support.csv', factual['rtg_support'])
    quality = []
    for name in ['train_bundle','full_bundle']:
        bundle = factual[name]
        for field in ['states','forward_returns','tradable_mask']:
            if not np.isfinite(bundle[field]).all():
                raise ValueError(f'Nonfinite {name}/{field}; investigate rather than train.')
        active = bundle['tradable_mask'][:,:-1].astype(bool)
        returns = bundle['forward_returns'][:,:-1]
        quality.append(dict(bundle=name, dates=len(bundle['dates']),
            tradable_assets_min=int(active.sum(-1).min()), tradable_assets_max=int(active.sum(-1).max()),
            active_zero_forward_return_fraction=float((returns[active]==0).mean()),
            active_return_abs_above_half_fraction=float((np.abs(returns[active])>.5).mean())))
    _csv(root/'processed_data_checks.csv', pd.DataFrame(quality))
    _json(root/'intervention_audit.json', dict(mode=spec['intervention'], cutoff=cutoff,
        last_training_endpoint=str(d.dates[cutoff-1]), first_validation_context=str(d.dates[val_start]),
        factual_validation=True, matched_sampler_first_batch=True,
        unchanged_actions_and_rewards=True, unchanged_normalizer=True,
        limitations=['Processed checks do not certify delisting/total-return extraction.',
            '45 variants are not 45 independent market histories.',
            'RTG range support is marginal, not full conditional state/history support.',
            'Cash is a fixed 5% synthetic sleeve, not a learned exposure control.']))
    return pd.DataFrame(rows)


def benchmark_diagnostics(factual, output=OUTPUT):
    """Cheap causal comparators, with the same masks and constant cash exposure."""
    path=Path(output)/'summary'/'benchmarks.csv'
    b=factual['full_bundle'];dates=pd.DatetimeIndex(b['dates'])
    signature=_hash([read_json(Path(output)/'study.json')['signature'],
        audit.tensor_hash({k:b[k] for k in ['returns','forward_returns','tradable_mask']})])
    marker=path.with_suffix('.json')
    if marker.exists():
        if read_json(marker)['signature'] != signature:
            raise ValueError('Benchmark data/settings changed; use a new output directory.')
        return pd.read_csv(path)
    rolling=m._rolling_arrays(b,[126]);rows=[]
    for name,variant in [('equal_weight',{}),('risk_parity',{'window':126,'power':1.}),
                         ('momentum',{'lookback':126,'top_k':100})]:
        w=m._weights_for_strategy(name,variant,b,rolling)
        w[:,-1]=0
        fallback=b['tradable_mask'].copy();fallback[:,-1]=0
        fallback/=np.maximum(fallback.sum(-1,keepdims=True),1)
        total=w.sum(-1,keepdims=True)
        w=.95*np.where(total>1e-12,w/np.maximum(total,1e-12),fallback);w[:,-1]=.05
        for period,(start,end) in PERIODS.items():
            idx=np.flatnonzero((dates>=start)&(dates<=end))
            series=pd.Series(np.sum(w[idx]*b['forward_returns'][idx],axis=1),index=dates[idx])
            weights=pd.DataFrame(w[idx],index=dates[idx],columns=b['permnos'])
            rows.append(dict(benchmark='inverse_volatility' if name=='risk_parity' else name,period=period,
                **v23.compute_performance_metrics(series),**v23.compute_policy_diagnostics(weights)))
    frame=pd.DataFrame(rows);_csv(path,frame);_json(marker,dict(signature=signature))
    return frame


def verify_anchor(spec, prepared, output=OUTPUT, anchor=ANCHOR):
    """Read-only legacy reuse, with identity checks and explicit provenance."""
    old = anchor_spec(anchor); root = Path(anchor)
    if effective_config(spec['config']) != effective_config(old['config']):
        raise ValueError('Stage A must retain the CPU pilot config; do not mix changed fits with seed 42.')
    protocol = read_json(root/'protocol.json')
    changed = [f for f, digest in protocol['sources'].items() if file_hash(f) != digest]
    if changed:
        raise ValueError(f'Anchor source changed: {changed}. Keep the old baseline read-only; investigate compatibility.')
    env = audit.environment()
    mismatch = [k for k in ['torch','python','numpy','threads','machine','numerics'] if env[k] != protocol[k]]
    if mismatch:
        raise ValueError(f'CPU pilot environment differs ({mismatch}); do not call this an exact continuation.')
    actual = read_json(experiment_root(spec,output)/'data_audit.json')['signature']
    if actual != read_json(root/'data_audit.json')['signature']:
        raise ValueError('CPU pilot data fingerprint differs. Refusing baseline reuse.')
    directory = record_directory(spec,42,output,anchor)
    saved = m._load_training_checkpoint(directory/'training_checkpoint.pt', torch.device('cpu'))
    if not saved['completed'] or saved['signature'] != audit.run_signature(old,42,root):
        raise ValueError('CPU pilot checkpoint is incomplete or incompatible.')
    expected = spec['config']['train']['epochs']*spec['config']['train']['max_train_batches']
    if int(saved['history'][-1]['optimizer_updates']) != expected:
        raise ValueError('CPU pilot did not complete the matching update budget.')
    del saved
    hashes = {str(path.relative_to(root)):file_hash(path) for path in [
        directory/'training_checkpoint.pt', directory/'training_history.csv',
        directory/'training_summary.json']}
    for period, dates in PERIODS.items():
        sweep = audit.scenarios(prepared)
        marker = directory/period/'complete.json'
        expected_signature = _hash([audit.run_signature(old,42,root),period,dates,sweep])
        if not marker.exists() or read_json(marker)['signature'] != expected_signature:
            raise ValueError(f'Missing/incompatible completed anchor evaluation: {period}')
        for name in ['metrics.csv','yearly_metrics.csv','rollouts.npz','complete.json']:
            path = directory/period/name
            hashes[str(path.relative_to(root))] = file_hash(path)
    path = Path(output)/'anchor_provenance.json'
    value = dict(source=str(root.resolve()), source_study=old['id'], source_seed=42,
        data_signature=actual, files=hashes, new_training_updates=0)
    if path.exists() and read_json(path) != value:
        raise ValueError('The read-only baseline changed since this study began.')
    _json(path,value)
    print('Verified CPU seed 42: read-only reuse, zero training updates.',flush=True)
    return value


def supported_scenarios(prepared):
    """Three train-derived requests per lambda, inside its own central marginal range."""
    rows = []
    for lam in [.05,1.,20.]:
        support = prepared['rtg_support']
        s = support[np.isclose(support.lambda_value,lam)].iloc[0]
        low, high = float(s.annual_start_q05), float(s.annual_start_q95)
        for rank, target in zip(['low','mid','high'],np.linspace(low,high,3)):
            rows.append(dict(lambda_value=lam,target_rtg=float(target),rtg_mode='annual_reset',
                role='supported_rtg',rank=rank,training_rtg_lower=low,training_rtg_upper=high,
                request_in_training_range=True))
    return rows


def factor_risk(weights, bundle, step):
    w = np.asarray(weights,dtype=float)
    return float(np.sum(w*w*bundle['ex_ante_idiosyncratic_variance'][step]) +
        np.asarray(bundle['ex_ante_factor_variance'][step]).item() *
        float(w@bundle['ex_ante_factor_beta'][step])**2)


@torch.no_grad()
def transfer_diagnostics(model, factual, config, samples=12):
    """Observed teacher margins and a conservative, sufficient approximation bound."""
    d = factual['dataset']; bundle = factual['train_bundle']
    candidates = np.flatnonzero(pd.DatetimeIndex(d.dates).year == config['train']['validation_years'][0])
    steps = np.unique(candidates[np.linspace(0,len(candidates)-1,samples,dtype=int)])
    lookup = {(ti,step):i for i,(ti,step) in enumerate(d.samples)}
    teachers = factual['trajectories']; rows=[]; model.eval()
    # Nearest sampled endpoints, same date for every teacher.
    available = sorted(step for ti,step in lookup if ti==0 and step in candidates)
    steps = sorted({min(available,key=lambda v:abs(v-step)) for step in steps})
    for step in steps:
        predictions = {}; targets = {}
        for ti,t in enumerate(teachers):
            lam=m._teacher_lambda_value(t)
            if not (np.isclose(lam,.05) or np.isclose(lam,20.)):
                continue
            batch=next(iter(DataLoader(Subset(d,[lookup[(ti,step)]]),batch_size=1)))
            w=m._predict(model,batch,True)[0,-1].numpy()
            predictions.setdefault(round(lam,6),[]).append(w)
            targets.setdefault(round(lam,6),[]).append(t['actions'][step].astype(float))
        wl,wh=[np.mean(predictions[k],axis=0) for k in [.05,20.]]
        tl,th=[np.mean(targets[k],axis=0) for k in [.05,20.]]
        idio=bundle['ex_ante_idiosyncratic_variance'][step]
        beta=bundle['ex_ante_factor_beta'][step]
        fv=float(np.asarray(bundle['ex_ante_factor_variance'][step]).item())
        norm_bound=float(np.max(idio)+max(fv,0)*np.dot(beta,beta))
        gap=factor_risk(tl,bundle,step)-factor_risk(th,bundle,step)
        error_low=abs(factor_risk(wl,bundle,step)-factor_risk(tl,bundle,step))
        error_high=abs(factor_risk(wh,bundle,step)-factor_risk(th,bundle,step))
        bound=2*norm_bound*(np.linalg.norm(wl-tl)+np.linalg.norm(wh-th))
        rows.append(dict(date=str(d.dates[step].date()),teacher_risk_gap=gap,
            student_risk_gap=factor_risk(wl,bundle,step)-factor_risk(wh,bundle,step),
            endpoint_action_l1=float(np.abs(wl-wh).sum()),risk_error_sum=error_low+error_high,
            spectral_bound=norm_bound,l2_sufficient_error_bound=float(bound),
            empirical_error_certificate=bool(gap>error_low+error_high),
            conservative_bound_certificate=bool(gap>bound)))
    return pd.DataFrame(rows)


@torch.no_grad()
def supplementary_evaluation(model, factual, spec, seed, output=OUTPUT, anchor=ANCHOR):
    """Additional inference only; never updates weights or selects requests on returns."""
    directory=analysis_directory(spec,seed,output)
    source=record_directory(spec,seed,output,anchor)
    signature=_hash([read_json(Path(output)/'study.json')['signature'],
        spec['id'],seed,file_hash(source/'training_checkpoint.pt'),supported_scenarios(factual)])
    marker=directory/'complete.json'
    if marker.exists():
        if read_json(marker)['signature'] != signature:
            raise ValueError(f'Incompatible supplementary evaluation: {directory}')
        return
    model.eval()
    start=time.perf_counter()
    probe=v23.fixed_state_probe(model,factual,spec['config'],'lambda',torch.device('cpu'),samples=12)
    _csv(directory/'fixed_state_probe.csv',probe.drop(columns='weights'))
    _json(directory/'fixed_state_weights.json',probe.to_dict('records'))
    sensitivities=[]
    for axis,other,ordered in [('lambda','target_rtg','lambda_value'),('rtg','lambda_value','target_rtg')]:
        for (date,held),block in probe.groupby(['date',other]):
            block=block.sort_values(ordered);low,high=block.iloc[0],block.iloc[-1]
            sensitivities.append(dict(axis=axis,date=date,held_constant=held,
                action_l1=float(np.abs(np.asarray(high.weights)-np.asarray(low.weights)).sum()),
                forecast_return_delta=high.forecast_return-low.forecast_return,
                forecast_variance_delta=high.forecast_variance-low.forecast_variance))
    _csv(directory/'conditioning_sensitivity.csv',pd.DataFrame(sensitivities))
    _csv(directory/'teacher_student_transfer.csv',transfer_diagnostics(model,factual,spec['config']))
    train,val=v23.build_loaders(factual,spec['config']['train'],seed)
    factual_loss=m.evaluate_loss(model,val,spec['config']['train'],torch.device('cpu'),True,
        normalizer=factual['dataset'].normalizer,max_batches=spec['config']['train']['validation_max_batches'])
    _json(directory/'factual_validation_loss.json',factual_loss)
    requests=supported_scenarios(factual)
    for period,dates in PERIODS.items():
        idx,w,r,g=v23.rollout_grid(model,factual['full_bundle'],factual['dataset'].normalizer,
            spec['config'],'lambda',torch.device('cpu'),dates,requests)
        rows=[]
        for i,request in enumerate(requests):
            series=pd.Series(r[i],index=idx)
            rows.append(dict(study=spec['id'],seed=seed,period=period,**request,
                **v23.compute_performance_metrics(series)))
        _csv(directory/period/'supported_rtg.csv',pd.DataFrame(rows))
        # Unlike the primary 27-path export, only nine supplemental paths are stored.
        path=directory/period/'supported_rollouts.npz'
        with path.with_suffix('.tmp').open('wb') as stream:
            np.savez_compressed(stream,weights=w,returns=r,rtgs=g,
                dates=idx.to_numpy(dtype='datetime64[D]').astype(str),
                assets=np.asarray(factual['full_bundle']['permnos']).astype(str),
                scenarios=np.array([json.dumps(s) for s in requests]))
        path.with_suffix('.tmp').replace(path)
    _json(marker,dict(signature=signature,seconds=time.perf_counter()-start))


def load_selected(spec,seed,prepared,output=OUTPUT,anchor=ANCHOR):
    source=record_directory(spec,seed,output,anchor)
    saved=m._load_training_checkpoint(source/'training_checkpoint.pt',torch.device('cpu'))
    if not saved['completed']:
        raise ValueError(f'Fit is incomplete: {source}')
    if seed not in spec['reuse_seeds'] and saved['signature'] != audit.run_signature(spec,seed,experiment_root(spec,output)):
        raise ValueError(f'Checkpoint signature mismatch: {source}')
    model=v23.build_model(spec['config'],prepared['dataset'],'lambda')
    model.load_state_dict(saved['best_state']);model.eval()
    return model


def run_stage(stage,plan,output=OUTPUT,anchor=ANCHOR):
    """Run all enabled fits regardless of performance. Failures remain visible."""
    specs=[s for s in plan if s['stage']==stage]
    if not specs:
        raise ValueError(f'Unknown stage: {stage}')
    if not (Path(output)/'study.json').exists():
        raise ValueError('Run setup/register_study first after restarting the kernel.')
    registered=read_json(Path(output)/'study.json')
    if _hash(plan) != _hash(registered['plan']) or any(
        file_hash(path) != digest for path,digest in registered['sources'].items()):
        raise ValueError('Plan/source changed after setup; restart and use a new output directory.')
    env=audit.environment()
    if any(env[k] != value for k,value in registered['runtime'].items()):
        raise ValueError('Runtime changed after setup; restart with the registered environment.')
    # Configuring no RTG changes the model, not factual data construction.
    factual=v23.prepare_data(specs[0]['config'])
    errors=[]
    try:
        for spec in specs:
            root=experiment_root(spec,output)
            audit.register_protocol([spec],root,audit_steps=2)
            if spec['reuse_seeds']:
                new=[s for s in spec['seeds'] if s not in spec['reuse_seeds']]
                print(f'The configuration above includes a read-only reference: only seeds {new} will train.',flush=True)
            prepared=intervene(factual,spec)
            audit_prepared(factual,prepared,spec,output)
            if spec['reuse_seeds']:
                verify_anchor(spec,prepared,output,anchor)
            benchmark_diagnostics(factual,output)
            numerical=audit.run_numerical_audit([spec],prepared,root,steps=2)
            audit.require_numerical_integrity(numerical,pd.DataFrame())
            # Complete ALL training and validation before development inference.
            for seed in spec['seeds']:
                if seed in spec['reuse_seeds']:
                    continue
                directory=record_directory(spec,seed,output,anchor)
                model=None
                try:
                    _json(directory/'status.json',dict(status='training'))
                    model,device=audit.fit(spec,seed,prepared,root)
                    audit.evaluate(model,prepared,spec,seed,device,'validation_2021',PERIODS['validation_2021'],root)
                    _json(directory/'status.json',dict(status='validated'))
                except Exception as error:
                    errors.append(f'{spec["id"]}/{seed}: {error}')
                    _json(directory/'status.json',dict(status='error',error=str(error),traceback=traceback.format_exc()))
                    print(errors[-1],flush=True)
                finally:
                    del model;gc.collect()
            for seed in spec['seeds']:
                model=None
                directory=analysis_directory(spec,seed,output)
                try:
                    source=record_directory(spec,seed,output,anchor)
                    if not (source/'validation_2021'/'complete.json').exists():
                        raise ValueError('Validation evaluation is incomplete; no development inference yet.')
                    model=load_selected(spec,seed,prepared,output,anchor)
                    if seed not in spec['reuse_seeds']:
                        audit.evaluate(model,prepared,spec,seed,torch.device('cpu'),
                            'development_2022_2024',PERIODS['development_2022_2024'],root)
                    supplementary_evaluation(model,factual,spec,seed,output,anchor)
                    (directory/'error.json').unlink(missing_ok=True)
                    if seed not in spec['reuse_seeds']:
                        _json(source/'status.json',dict(status='complete'))
                except Exception as error:
                    errors.append(f'{spec["id"]}/{seed} evaluation: {error}')
                    _json(directory/'error.json',dict(error=str(error),traceback=traceback.format_exc()))
                    print(errors[-1],flush=True)
                finally:
                    del model;gc.collect()
            del prepared
    finally:
        del factual;gc.collect()
    status=status_table(plan,output,anchor)
    if errors:
        raise RuntimeError(f'Stage {stage} has incomplete work. Progress is saved; restart and rerun after fixing:\n'+'\n'.join(errors))
    return status


def status_table(plan,output=OUTPUT,anchor=ANCHOR):
    rows=[]
    for spec in plan:
        for seed in spec['seeds']:
            d=record_directory(spec,seed,output,anchor)
            summary=read_json(d/'training_summary.json') if (d/'training_summary.json').exists() else {}
            error=analysis_directory(spec,seed,output)/'error.json'
            state=read_json(d/'status.json') if (d/'status.json').exists() else {}
            rows.append(dict(stage=spec['stage'],study=spec['id'],seed=seed,
                origin='read-only CPU pilot' if seed in spec['reuse_seeds'] else 'new fit',
                status='read-only complete' if seed in spec['reuse_seeds'] else state.get('status','not run'),
                updates=summary.get('updates',0),selected_epoch=summary.get('selected_epoch',np.nan),
                validation=(d/'validation_2021'/'complete.json').exists(),
                development=(d/'development_2022_2024'/'complete.json').exists(),
                supplementary=(analysis_directory(spec,seed,output)/'complete.json').exists(),
                error=read_json(error)['error'] if error.exists() else state.get('error','')))
    frame=pd.DataFrame(rows);_csv(Path(output)/'status.csv',frame)
    return frame


def collect_evidence(plan,output=OUTPUT,anchor=ANCHOR):
    """Never hide absent seeds; no winner is chosen using development outcomes."""
    metrics=[];summaries=[];supported=[];yearly=[];transfer=[];validation=[];sensitivity=[]
    for spec in plan:
        for seed in spec['seeds']:
            d=record_directory(spec,seed,output,anchor)
            if (d/'training_summary.json').exists():
                summaries.append(dict(read_json(d/'training_summary.json'),study=spec['id'],
                    reused_reference=seed in spec['reuse_seeds']))
            for period in PERIODS:
                if (d/period/'complete.json').exists():
                    metrics.append(pd.read_csv(d/period/'metrics.csv').assign(study=spec['id']))
                    yearly.append(pd.read_csv(d/period/'yearly_metrics.csv').assign(study=spec['id']))
                a=analysis_directory(spec,seed,output)
                if (a/'complete.json').exists():
                    supported.append(pd.read_csv(a/period/'supported_rtg.csv'))
            if (analysis_directory(spec,seed,output)/'complete.json').exists():
                a=analysis_directory(spec,seed,output)
                transfer.append(pd.read_csv(a/'teacher_student_transfer.csv').assign(study=spec['id'],seed=seed))
                sensitivity.append(pd.read_csv(a/'conditioning_sensitivity.csv').assign(study=spec['id'],seed=seed))
                validation.append(dict(read_json(a/'factual_validation_loss.json'),study=spec['id'],seed=seed))
    frames=dict(metrics=pd.concat(metrics,ignore_index=True) if metrics else pd.DataFrame(),
        training=pd.DataFrame(summaries),yearly=pd.concat(yearly,ignore_index=True) if yearly else pd.DataFrame(),
        supported_rtg=pd.concat(supported,ignore_index=True) if supported else pd.DataFrame(),
        transfer=pd.concat(transfer,ignore_index=True) if transfer else pd.DataFrame(),
        conditioning=pd.concat(sensitivity,ignore_index=True) if sensitivity else pd.DataFrame(),
        factual_validation=pd.DataFrame(validation))
    f=frames['metrics'];endpoints=[];slopes=[]
    if not f.empty:
        for (study,seed,period,mode),b in f[f.role=='lambda_frontier'].groupby(['study','seed','period','rtg_mode']):
            b=b.sort_values('lambda_value');lo,hi=b.iloc[0],b.iloc[-1]
            endpoints.append(dict(study=study,seed=seed,period=period,rtg_mode=mode,
                low_return=lo.annualized_return,high_return=hi.annualized_return,
                return_delta=hi.annualized_return-lo.annualized_return,
                volatility_delta=hi.annualized_volatility-lo.annualized_volatility,
                drawdown_delta=hi.max_drawdown-lo.max_drawdown,
                risk_order_fraction=float((np.diff(b.annualized_volatility)<=1e-10).mean())))
            for column in ['annualized_return','annualized_volatility','max_drawdown']:
                for j,slope in enumerate(np.diff(b[column])/np.diff(np.log10(b.lambda_value))):
                    slopes.append(dict(study=study,seed=seed,period=period,rtg_mode=mode,metric=column,
                        lambda_left=b.iloc[j].lambda_value,lambda_right=b.iloc[j+1].lambda_value,
                        change_per_log10_lambda=slope))
    frames['endpoints']=pd.DataFrame(endpoints);frames['lambda_sensitivity']=pd.DataFrame(slopes)
    paired=[]
    for child,parent in [('B_shuffled_lambda','A_consensus'),('C_no_rtg','C_factual_rtg'),('C_shuffled_rtg','C_factual_rtg')]:
        e=frames['endpoints']
        if e.empty:continue
        merged=e[e.study==child].merge(e[e.study==parent],on=['seed','period','rtg_mode'],suffixes=('_child','_parent'))
        for _,r in merged.iterrows():
            paired.append(dict(child=child,parent=parent,seed=r.seed,period=r.period,rtg_mode=r.rtg_mode,
                change_in_volatility_gap=r.volatility_delta_child-r.volatility_delta_parent,
                change_in_return_gap=r.return_delta_child-r.return_delta_parent,
                change_in_risk_order=r.risk_order_fraction_child-r.risk_order_fraction_parent))
    frames['paired_contrasts']=pd.DataFrame(paired)
    loss_pairs=[];loss=frames['factual_validation']
    if not loss.empty:
        for child,parent in [('B_shuffled_lambda','A_consensus'),('C_no_rtg','C_factual_rtg'),('C_shuffled_rtg','C_factual_rtg')]:
            pairs=loss[loss.study==child].merge(loss[loss.study==parent],on='seed',suffixes=('_child','_parent'))
            for _,r in pairs.iterrows():
                loss_pairs.append(dict(child=child,parent=parent,seed=r.seed,
                    factual_validation_loss_child_minus_parent=r.loss_child-r.loss_parent,
                    active_share_child_minus_parent=r.active_share_loss_child-r.active_share_loss_parent))
    frames['paired_validation']=pd.DataFrame(loss_pairs)
    scores=[];s=frames['supported_rtg']
    if not s.empty:
        for (study,seed,period,lam),b in s.groupby(['study','seed','period','lambda_value']):
            b=b.sort_values('target_rtg')
            width=float(b.target_rtg.max()-b.target_rtg.min())
            scores.append(dict(study=study,seed=seed,period=period,lambda_value=lam,request_width=width,
                realized_return_delta=float(b.annualized_return.iloc[-1]-b.annualized_return.iloc[0]) if width>1e-10 else np.nan,
                return_order_fraction=float((np.diff(b.annualized_return)>=-1e-10).mean()) if width>1e-10 else np.nan))
    frames['rtg_direction']=pd.DataFrame(scores)
    for name,frame in frames.items():_csv(Path(output)/'summary'/f'{name}.csv',frame)
    return frames


def bootstrap_evidence(plan,output=OUTPUT,anchor=ANCHOR,resamples=500):
    """Conditional paired time-block intervals, not three-seed significance tests."""
    from frontier_recovery import paired_endpoint_block_bootstrap
    rows=[]
    for spec in plan:
        for seed in spec['seeds']:
            directory=record_directory(spec,seed,output,anchor)/'development_2022_2024'
            if not (directory/'complete.json').exists():continue
            destination=analysis_directory(spec,seed,output)/'endpoint_bootstrap.csv'
            if destination.exists():
                saved=pd.read_csv(destination)
                if (saved.resamples==resamples).all():rows.append(saved);continue
            with np.load(directory/'rollouts.npz') as a:
                requests=[json.loads(x) for x in a['scenarios']];results=[]
                for i,s in enumerate(requests):
                    if s['role']=='lambda_frontier' and s['rtg_mode']=='legacy_carry':
                        results.append(dict(family='lambda_dt',lambda_value=s['lambda_value'],
                            daily_returns=pd.Series(a['returns'][i],index=pd.to_datetime(a['dates']))))
                parts=[]
                for block in [21,63]:
                    part=paired_endpoint_block_bootstrap({'results_by_seed':{seed:results}},
                        resamples=resamples,block_length=block,seed=2026)
                    parts.append(part.assign(study=spec['id'],seed=seed,block_size=block,resamples=resamples))
                frame=pd.concat(parts,ignore_index=True)
            _csv(destination,frame);rows.append(frame)
    result=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
    _csv(Path(output)/'summary'/'endpoint_bootstrap.csv',result)
    return result


def plot_results(frames,plan,output=OUTPUT,anchor=ANCHOR):
    """Per-seed curves are primary; mean +/- SD is descriptive, never a CI."""
    f=frames['metrics']
    for stage in ['A','B','C']:
        names=([s['id'] for s in plan if s['stage']==stage] + (['A_consensus'] if stage=='B' else []))
        for period in PERIODS:
            b=f[(f.study.isin(names))&(f.period==period)&(f.role=='lambda_frontier')&(f.rtg_mode=='legacy_carry')] if not f.empty else f
            if b.empty:continue
            fig,axes=plt.subplots(1,4,figsize=(19,4),layout='constrained')
            for name,g in b.groupby('study'):
                for ax,col in zip(axes,['annualized_return','annualized_volatility','max_drawdown','avg_effective_assets']):
                    stats=g.groupby('lambda_value')[col].agg(['mean','std'])
                    line,=ax.plot(stats.index,stats['mean'],'o-',label=f'{name} (n={g.seed.nunique()})',ms=3)
                    ax.fill_between(stats.index,stats['mean']-stats['std'].fillna(0),stats['mean']+stats['std'].fillna(0),alpha=.10,color=line.get_color())
                    for _,one in g.groupby('seed'):
                        one=one.sort_values('lambda_value');ax.plot(one.lambda_value,one[col],color=line.get_color(),alpha=.3,lw=.7)
            for ax,title in zip(axes,['CAGR','Volatility','Max drawdown','Effective assets']):
                ax.set(title=title,xlabel='lambda',xscale='log');ax.grid(alpha=.2)
            axes[0].legend(fontsize=6);fig.suptitle(f'Stage {stage} / {period}: mean +/- seed SD; thin individual seeds')
            audit.save_figure(fig,f'{stage}_{period}_four_panel',output);plt.show();plt.close(fig)
            fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
            for (name,seed),one in b.groupby(['study','seed']):
                one=one.sort_values('lambda_value');ax.plot(one.annualized_volatility,one.annualized_return,'o-',ms=3,label=f'{name}/{seed}')
            ax.set(xlabel='Annualized volatility',ylabel='CAGR',title=f'{stage} / {period}: response paths, not guaranteed efficient frontiers')
            ax.legend(fontsize=6);ax.grid(alpha=.2);audit.save_figure(fig,f'{stage}_{period}_risk_return',output);plt.show();plt.close(fig)
    for spec in plan:
        fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained');found=False
        for seed in spec['seeds']:
            path=record_directory(spec,seed,output,anchor)/'training_history.csv'
            if not path.exists():continue
            h=pd.read_csv(path);found=True
            for ax,col in zip(axes,['train_fixed_loss','val_fixed_loss','val_selection_score']):
                b=h.dropna(subset=[col]);ax.plot(b.epoch,b[col],label=str(seed))
        if found:
            for ax,title in zip(axes,['Fixed training objective','Factual validation objective','Validation selection score']):
                ax.set(title=title,xlabel='epoch');ax.grid(alpha=.2);ax.legend(title='seed')
            fig.suptitle(spec['id']);audit.save_figure(fig,f'loss_{spec["id"]}',output);plt.show()
        plt.close(fig)
    s=frames['supported_rtg']
    if not s.empty:
        for period,g in s.groupby('period'):
            fig,axes=plt.subplots(1,3,figsize=(16,4),layout='constrained')
            for ax,(lam,b) in zip(axes,g.groupby('lambda_value')):
                for (name,seed),one in b.groupby(['study','seed']):
                    one=one.sort_values('target_rtg');ax.plot(one.target_rtg,one.annualized_return,'o-',ms=3,label=f'{name}/{seed}')
                ax.set(title=f'lambda={lam:g}',xlabel='Train-derived requested arithmetic RTG',ylabel='Realized CAGR');ax.grid(alpha=.2)
            axes[0].legend(fontsize=5);fig.suptitle(f'{period}: within marginal training ranges, not guaranteed conditional support')
            audit.save_figure(fig,f'supported_rtg_{period}',output);plt.show();plt.close(fig)


def goals_table():
    return pd.DataFrame([
        (1,'Numerical reliability','A: exact CPU baseline, 3 seeds, update/clipping logs, epoch resume.',
         'MPS root cause unresolved; CPU continuation does not repair the accelerator.'),
        (2,'Architecture/capacity','Hold the successful 1.47M-parameter architecture fixed.',
         'Later compare token-only/joint RTG-lambda and conditional MLP on 3 seeds; bounded capacity search after replication.'),
        (3,'Learning/objective','150 x 64 updates; fixed loss and factual validation; minimum selection checkpoint.',
         'No claim that imitation minimizes portfolio risk; isolate imitation vs scaled utility later.'),
        (4,'Data/teachers','C: 45 separate causal variants vs 5 consensus teachers; audit support, masks, rewards.',
         'Total-return/delisting audit, costs, broader dates/universe and independent histories remain.'),
        (5,'RTG','C: factual/no/within-lambda-shuffled RTG x 3 seeds; supported request sweeps.',
         'Sensitivity alone is not benefit; require consistent useful control and favorable matched comparisons.'),
        (6,'Lambda mechanism','B: training-only shuffled lambda; no ordering regularizer; paired seed contrasts, sensitivity.',
         'Shuffle failure can also reflect temporal incoherence; it does not prove unique DT necessity.'),
        (7,'Theory/publication','Teacher optimality inequalities, student risk-error bounds, empirical certificates.',
         'No proof of realized-return monotonicity; need simpler baselines, additional periods and novelty comparison.'),
    ],columns=['goal','topic','action_now','unresolved_next'])
