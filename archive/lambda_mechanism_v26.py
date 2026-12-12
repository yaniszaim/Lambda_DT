"""Comprehensive, staged RTG study. Nothing runs on import.

All model choices use factual validation only. Development prices are evaluated
only after the selection ledger is written. V18--V25 artifacts are read-only.
"""
from __future__ import annotations

from copy import deepcopy
import gc
import hashlib
import json
import platform
from pathlib import Path
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import masked_full_universe as m
import lambda_mechanism_v23 as models
import rtg_data_v26 as data
import rtg_evaluation_v26 as evaluation
from metrics import compute_performance_metrics, compute_policy_diagnostics
from utils import set_seed

OUTPUT = Path('data/outputs/lambda_rtg_v26')
SEEDS = [42, 84, 126]
SOURCE_FILES = ['lambda_mechanism_v26.py', 'rtg_data_v26.py', 'rtg_evaluation_v26.py', 'v26_base_config.json',
                'masked_full_universe.py', 'lambda_mechanism_v23.py',
                'metrics.py', 'utils.py']
BASE_LOSS = dict(surrogate=.05, active_share=.65, distribution=.20,
                 entropy=0., label_smoothing=0., huber_beta=.01)


def options():
    return dict(teachers='controlled', rtg='raw', horizon='annual', shuffle=False,
        rtg_enabled=True, kind='lambda', interface='token_film', joint_film=False,
        rtg_scale=1., rtg_dropout=.25, loss='imitation', context=30, larger=False,
        corruption_seed=90210)


def experiment_plan():
    """26 main configurations. Parent aliases are resolved from validation ledgers."""
    rows = []
    def add(name, stage, parent, question, extension=False, **overrides):
        rows.append(dict(id=name, stage=stage, parent=parent, overrides=overrides,
                         extension=extension, question=question))
    add('T1_legacy_horizon', 'T', 'base', 'Do current separate teachers support RTG with an explicit horizon?', teachers='legacy')
    add('T2_controlled_teachers', 'T', 'base', 'Does causal within-state/within-lambda behavior diversity help?')
    add('T3_controlled_no_rtg', 'T', 'base', 'Matched teacher-data control without RTG.', rtg_enabled=False)
    add('T4_controlled_shuffled', 'T', 'base', 'Does correct episode-wise RTG assignment matter?', shuffle=True)
    for name, mode, question in [
        ('R1_average', 'average', 'Does a reversible horizon normalization help?'),
        ('R2_log', 'log', 'Does compounded-wealth reward conditioning help?'),
        ('R3_excess', 'excess', 'Does removing the common market return help?'),
        ('R4_percentile', 'percentile', 'Does train-fitted relative ambition help?'),
        ('R5_residual', 'residual', 'Does removing cross-fitted predictable RTG help?'),
    ]:
        add(name, 'R', 'T2_controlled_teachers', question, rtg=mode)
    add('R6_63_sessions', 'R', 'T2_controlled_teachers', 'Is the annual reward horizon too noisy?', horizon=63)
    add('R7_expected_extension', 'R', 'T2_controlled_teachers',
        'Can a cross-fitted expected-return command work where realized RTG fails?', True, rtg='expected')
    add('R8_utility_extension', 'R', 'T2_controlled_teachers',
        'Does utility conditioning work? This mixes the proposed two axes.', True, rtg='utility')
    add('I1_joint_token', 'I', '@representation', 'Does joint RTG/lambda token encoding help?', interface='return_concat')
    add('I2_joint_modulation', 'I', '@representation', 'Does symmetric RTG/lambda modulation help?', interface='token', joint_film=True)
    add('I3_no_rtg_dropout', 'I', '@representation', 'Is RTG dropout suppressing information?', rtg_dropout=0.)
    add('I4_double_rtg_scale', 'I', '@representation', 'Does RTG numerical scale affect learning?', rtg_scale=2.)
    add('L1_action_mse', 'L', '@interface', 'Is the action-distribution loss unsuitable?', loss='mse')
    add('L2_utility_loss', 'L', '@interface', 'Does portfolio utility alignment help or displace RTG?', loss='utility')
    add('L3_paired_actions', 'L', '@interface', 'Can supervised action differences improve RTG conditioning?', loss='paired')
    add('L4_auxiliary_return', 'L', '@interface', 'Does return prediction without RTG improve useful representations?', loss='auxiliary')
    add('B1_standard_dt', 'B', '@objective', 'What does lambda add beyond return conditioning?', kind='standard')
    add('B2_conditional_mlp', 'B', '@objective', 'Is temporal attention necessary?', kind='mlp')
    add('B3_context_one', 'B', '@objective', 'Does temporal history help?', context=1)
    add('B4_larger_dt', 'B', '@objective', 'Does greater model capacity improve generalization?', larger=True)
    add('C1_final_no_rtg', 'C', '@final', 'Final matched no-RTG control.', rtg_enabled=False)
    add('C2_final_shuffled', 'C', '@final', 'Final matched coherent-shuffle control.', shuffle=True)
    return rows


def plan_table(settings=None):
    settings = settings or data.default_settings()
    frame = pd.DataFrame(experiment_plan())
    frame['seeds'] = ','.join(map(str, settings['seeds']))
    frame['fits'] = len(settings['seeds'])
    frame['updates_per_fit'] = settings['epochs']*settings['batches']
    return frame[['id','stage','parent','fits','updates_per_fit','extension','question']]


def register(settings, root=OUTPUT):
    root = Path(root)
    torch.set_num_threads(settings['threads'])
    torch.backends.mha.set_fastpath_enabled(False)
    payload = dict(schema=1, settings=settings, plan=experiment_plan(),
        source={f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in SOURCE_FILES},
        runtime=dict(torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__,
                     python=platform.python_version(), machine=platform.machine(),
                     threads=torch.get_num_threads(), device='cpu', mha_fastpath=False),
        selection='Mean factual fixed-action validation score across all seeds; no development selection.',
        limitation='2022-2024 has been inspected before; it is not an untouched final test.')
    signature = data.digest(payload); path = root/'protocol.json'
    if path.exists() and data.read_json(path)['signature'] != signature:
        raise ValueError(f'Code/settings/runtime changed. Use a NEW output directory, not {root}.')
    data.write_json(path, dict(signature=signature, **payload))
    table = plan_table(settings); save_csv(root/'plan.csv', table)
    print(f'{table.fits.sum()} main fits; {settings["epochs"]} epochs x {settings["batches"]} batches each; CPU.')
    print('Plus 12 rolling-fold fits at three seeds, and optional finalist continuations, not a Cartesian grid.')
    print('Completed identical fits are reused. Incomplete fits resume; failed fits are NOT silently skipped.')
    return table


def save_csv(path, frame):
    models._csv(Path(path), frame)


def resolved_path(root, name):
    return Path(root)/'resolved'/f'{name}.json'


def resolve(template, root):
    parent = template['parent']
    if parent.startswith('@'):
        parent = data.read_json(Path(root)/'decisions'/f'{parent[1:]}.json')['selected']
    opt = options() if parent == 'base' else deepcopy(data.read_json(resolved_path(root, parent))['options'])
    if parent == 'base': opt['context'] = data.read_json(Path(root)/'protocol.json')['settings']['context']
    opt.update(template['overrides'])
    spec = dict(template, resolved_parent=parent, options=opt)
    path = resolved_path(root, spec['id'])
    if path.exists() and data.read_json(path) != spec:
        raise ValueError(f'An already resolved experiment changed: {spec["id"]}')
    data.write_json(path, spec)
    return spec


def model_config(spec):
    c = data.configuration(); opt = spec['options']
    c['model'].update(context_length=opt['context'], condition_on_rtg=opt['rtg_enabled'],
        lambda_conditioning=opt['interface'], rtg_input_scale=opt['rtg_scale'],
        v23_mlp=opt['kind']=='mlp', condition_on_previous_action=False)
    if opt['larger']: c['model'].update(hidden_size=256, n_layer=4)
    return c


class JointModulatedDT(models.ScaledLambdaDT):
    def __init__(self, state_dim, action_dim, config):
        super().__init__(state_dim, action_dim, config, conditioning='token')
        self.joint_modulation = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 2*self.hidden_size))
        nn.init.zeros_(self.joint_modulation[-1].weight); nn.init.zeros_(self.joint_modulation[-1].bias)

    def forward(self, *args, **kwargs):
        self.joint_values = torch.cat([self._conditioned_returns(kwargs['returns_to_go']), kwargs['lambdas']], -1)
        try: return super().forward(*args, **kwargs)
        finally: self.joint_values = None

    def _score_assets(self, assets, context, previous, mask):
        gain, bias = self.joint_modulation(self.joint_values).chunk(2, dim=-1)
        return super()._score_assets(assets, context*(1+gain)+bias, previous, mask)


class Policy(nn.Module):
    def __init__(self, spec, dataset):
        super().__init__(); self.spec = spec
        c = model_config(spec); opt = spec['options']
        kind = 'standard' if opt['kind'] == 'standard' else 'lambda'
        self.use_lambda = kind == 'lambda'
        if opt['joint_film'] and opt['kind'] != 'mlp':
            if kind == 'standard':
                # A standard DT has no lambda route, including modulation.
                c['model']['lambda_conditioning'] = 'token'
                self.core = models.build_model(c, dataset, kind)
            else:
                self.core = JointModulatedDT(dataset.state_dim, dataset.action_dim, c['model'])
                self.core.rtg_input_scale = opt['rtg_scale']
        else: self.core = models.build_model(c, dataset, kind)
        self.auxiliary_head = None
        if opt['loss'] == 'auxiliary':
            self.auxiliary_head = nn.Sequential(nn.Linear(2*self.core.asset_hidden_size, 64),
                                               nn.GELU(), nn.Linear(64, 1))

    def forward(self, batch):
        return m._predict(self.core, batch, self.use_lambda)

    def predict_return_without_rtg(self, batch):
        zero = torch.zeros_like(batch['actions'])
        assets = self.core._asset_embeddings(batch['states'], zero, batch['action_mask'])
        mask = batch['action_mask'].unsqueeze(-1)
        pooled = (assets*mask).sum(-2)/mask.sum(-2).clamp_min(1)
        chosen = (assets*batch['actions'].unsqueeze(-1)).sum(-2)
        return self.auxiliary_head(torch.cat([pooled, chosen], -1))


def fixed_components(prediction, batch):
    return m.masked_action_loss_components(prediction, batch['actions'],
        batch['attention_mask'], batch['action_mask'], BASE_LOSS)


def loss_terms(policy, batch, dataset, settings):
    prediction = policy(batch); c = fixed_components(prediction, batch)
    valid = batch['attention_mask'].bool(); opt = policy.spec['options']
    objective = c['loss']; extra = objective.new_zeros(())
    if opt['loss'] == 'mse':
        # Rescale per-asset MSE with a TRAIN-only calibration below, not test loss.
        objective = c['mse_loss']*dataset.loss_scales['mse']
    elif opt['loss'] == 'utility':
        q = (prediction*batch['ex_ante_expected_returns']).sum(-1)
        risk = (prediction.square()*batch['ex_ante_idiosyncratic_variance']).sum(-1)
        factor = batch['ex_ante_factor_variance'].squeeze(-1)
        risk = risk + factor*(prediction*batch['ex_ante_factor_beta']).sum(-1).square()
        utility = q-6*batch['raw_lambdas'].squeeze(-1)*risk
        extra = -utility[valid].mean()/dataset.utility_scale
        objective = objective + settings['utility_weight']*extra
    elif opt['loss'] == 'paired':
        paired = dict(batch, returns_to_go=batch['pair_rtg'], model_returns_to_go=batch['pair_rtg'])
        other = policy(paired)
        delta = prediction-other-(batch['actions']-batch['pair_actions'])
        extra = (delta.abs()*batch['action_mask']).sum(-1)[valid].mean()/2
        objective = objective + settings['paired_weight']*extra
    elif opt['loss'] == 'auxiliary':
        guess = policy.predict_return_without_rtg(batch)
        extra = F.smooth_l1_loss(guess[valid], batch['auxiliary_target'][valid])
        objective = objective + settings['auxiliary_weight']*extra
    result = dict(objective=objective, fixed_loss=c['loss'], active_share=c['active_share_loss'],
                  js=c['distribution_loss'], extra=extra,
                  selection=.2*c['active_share_loss']+.1*c['distribution_loss'])
    if not all(bool(torch.isfinite(v)) for v in result.values()):
        raise FloatingPointError('Nonfinite loss; the run stopped rather than hiding a failed fit.')
    return result


def calibrate_losses(dataset):
    b = dataset.batch(dataset.evaluation_pairs(False, 120), factual=True)
    w = b['action_mask']/b['action_mask'].sum(-1, keepdim=True).clamp_min(1)
    c = fixed_components(w, b)
    dataset.loss_scales = dict(mse=float(c['loss']/c['mse_loss'].clamp_min(1e-8)))


@torch.no_grad()
def evaluate_loss(policy, dataset, settings, validation=True):
    policy.eval(); rows = []
    pairs = dataset.evaluation_pairs(validation, settings['validation_samples'] if validation else settings['train_log_samples'])
    for start in range(0, len(pairs), 16):
        batch = dataset.batch(pairs[start:start+16], factual=True, paired=policy.spec['options']['loss']=='paired')
        terms = loss_terms(policy, batch, dataset, settings)
        rows.append((int(batch['attention_mask'].sum()), {k: float(v) for k,v in terms.items()}))
    return {k: sum(n*r[k] for n,r in rows)/sum(n for n,_ in rows) for k in rows[0][1]}


def rng_state():
    return dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())


def restore_rng(state):
    torch.set_rng_state(state['torch']); np.random.set_state(state['numpy']); random.setstate(state['python'])


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}


def fit(spec, seed, prepared, settings, root=OUTPUT, interrupt_after=None):
    """Exact mid-epoch restart; no on-the-fly development evaluation or early stop."""
    root = Path(root); d = prepared['dataset']; calibrate_losses(d)
    directory = root/'runs'/spec['id']/f'seed_{seed}'; directory.mkdir(parents=True, exist_ok=True)
    signature = data.digest([data.read_json(root/'protocol.json')['signature'], spec, seed,
                             prepared['signature'], settings, d.loss_scales])
    path = directory/'checkpoint.pt'; set_seed(seed)
    policy = Policy(spec, d)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4, weight_decay=2e-4, eps=1e-6)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=4, min_lr=1e-6)
    history = []; update = 0; best_score = float('inf'); best_state = None; selected_epoch = 0
    total = settings['epochs']*settings['batches']; elapsed = 0.; reused = False
    if path.exists():
        state = m._load_training_checkpoint(path, torch.device('cpu'))
        if state['signature'] != signature: raise ValueError(f'Incompatible checkpoint {path}')
    elif spec.get('continuation'):
        state = m._load_training_checkpoint(root/'runs'/spec['continuation']/f'seed_{seed}'/'checkpoint.pt', torch.device('cpu'))
        if not state['completed']: raise ValueError('Continuation requires a completed parent.')
        if state['update'] >= total: raise ValueError('Continuation must increase the update budget.')
    else: state = None
    if state is not None:
        policy.load_state_dict(state['last_state']); optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler']); restore_rng(state['rng'])
        history = state['history']; update = state['update']; best_score = state['best_score']
        best_state = state['best_state']; selected_epoch = state['selected_epoch']; elapsed = state['seconds']
        reused = update == total
    before = update; started = time.perf_counter()
    print(f'{spec["id"]} seed {seed}: {"REUSE completed" if reused else "TRAIN/RESUME"} {update:,}/{total:,} updates', flush=True)

    def checkpoint(completed=False):
        m._atomic_torch_save(dict(signature=signature, last_state=cpu_state(policy), best_state=best_state,
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=rng_state(),
            history=history, update=update, best_score=best_score, selected_epoch=selected_epoch,
            seconds=elapsed+time.perf_counter()-started, completed=completed), path)
        save_csv(directory/'history.csv', pd.DataFrame(history))

    def observe(epoch, norm=0.):
        nonlocal best_state, best_score, selected_epoch
        state = rng_state()
        try:
            train = evaluate_loss(policy, d, settings, False)
            val = evaluate_loss(policy, d, settings, True)
        finally: restore_rng(state)
        if val['selection'] < best_score:
            best_score = val['selection']; best_state = cpu_state(policy); selected_epoch = epoch
        history.append(dict(epoch=epoch, updates=update, learning_rate=optimizer.param_groups[0]['lr'],
            grad_norm=norm, **{'train_'+k:v for k,v in train.items()}, **{'val_'+k:v for k,v in val.items()}))
        if epoch: scheduler.step(val['selection'])
        print(f'  epoch {epoch:3d}: fixed train={train["fixed_loss"]:.5f}, val={val["fixed_loss"]:.5f}, selected={selected_epoch}', flush=True)

    try:
        if not history: observe(0); checkpoint()
        while update < total:
            policy.train()
            batch = d.batch(d.training_pairs(seed, update, settings['batch_size']), paired=spec['options']['loss']=='paired')
            # Consume the same augmentation draws in matched no-RTG controls.
            batch['states'] = batch['states'] + .001*torch.randn_like(batch['states'])*batch['attention_mask'].unsqueeze(-1)
            drop = torch.rand((settings['batch_size'],1,1)) < spec['options']['rtg_dropout']
            batch['model_returns_to_go'] = torch.where(drop, torch.zeros_like(batch['returns_to_go']), batch['returns_to_go'])
            if 'pair_rtg' in batch: batch['pair_rtg'] = torch.where(drop, torch.zeros_like(batch['pair_rtg']), batch['pair_rtg'])
            optimizer.zero_grad(set_to_none=True)
            terms = loss_terms(policy, batch, d, settings); terms['objective'].backward()
            norm = float(nn.utils.clip_grad_norm_(policy.parameters(), .5, error_if_nonfinite=True))
            optimizer.step(); update += 1
            if update % settings['batches'] == 0:
                epoch = update//settings['batches']
                if epoch % settings['validation_every'] == 0 or update == total: observe(epoch, norm)
            if update % settings['checkpoint_batches'] == 0 or update == total: checkpoint(update == total)
            if interrupt_after is not None and update >= interrupt_after:
                checkpoint(); raise InterruptedError('Synthetic interruption test')
    except KeyboardInterrupt:
        # Only the last fully committed optimizer update is safe to resume.
        print(f'Interrupted. Resume from the last atomic checkpoint: {path}', flush=True)
        raise
    if not reused: checkpoint(True)
    policy.load_state_dict(best_state); policy.eval()
    data.write_json(directory/'summary.json', dict(id=spec['id'], seed=seed, updates=update,
        new_updates=update-before, completed=True, selected_epoch=selected_epoch,
        best_selection=best_score, seconds=elapsed+time.perf_counter()-started,
        parameters=sum(p.numel() for p in policy.parameters()), reused=reused,
        selected_state_hash=state_hash(best_state), loss_scales=d.loss_scales))
    return policy


def state_hash(state):
    return data.array_digest(*[v.detach().cpu().numpy() for _,v in sorted(state.items())])


def prepare_spec(spec, settings, root, market=None, banks=None):
    c = data.configuration()
    c['data']['asset_subset_selection_end_date'] = settings['train_cutoff']
    market = data.load_market(c) if market is None else market
    family = spec['options']['teachers']
    teachers = banks.get(family) if banks is not None else None
    if teachers is None:
        teachers = data.teacher_bank(market, c, settings, family, root)
        if banks is not None: banks[family] = teachers
    actual = dict(settings, context=spec['options']['context'])
    prepared = data.prepare(market, teachers, actual, spec['options'])
    directory = Path(root)/'audits'/spec['id']
    save_csv(directory/'teacher_integrity.csv', data.data_audit(prepared))
    save_csv(directory/'conditional_support.csv', data.support_audit(prepared))
    d = prepared['dataset']
    data.write_json(directory/'data.json', dict(signature=prepared['signature'],
        training_actions_end=str(d.dates[d.fit_stop-1]), validation_actions_start=str(d.dates[d.val_start]),
        validation_actions_end=str(d.dates[d.val_stop-1]), state_dim=d.state_dim,
        action_dim=d.action_dim, trajectories=len(teachers),
        risk='Fixed 5% cash and training-selected 500 stocks, not the entire historical universe.',
        expected_target_update='Hold initial requested rate, G_t = rate * remaining_horizon; no realized-RTG conservation.',
        normalization='Fit only on gradient-training labels, before any label intervention.',
        teachers_signature=data.digest([t['id'] for t in teachers])))
    return prepared


def validation_choice(name, candidates, settings, root):
    rows = []
    for candidate in dict.fromkeys(candidates):
        for seed in settings['seeds']:
            path = Path(root)/'runs'/candidate/f'seed_{seed}'/'summary.json'
            if not path.exists() or not data.read_json(path)['completed']:
                raise RuntimeError(f'Cannot select with missing fit {candidate}/{seed}.')
            s = data.read_json(path); rows.append(dict(candidate=candidate, seed=seed, score=s['best_selection']))
    table = pd.DataFrame(rows); mean = table.groupby('candidate').score.mean().sort_values(kind='stable')
    selected = str(mean.index[0]); path = Path(root)/'decisions'/f'{name}.json'
    payload = dict(selected=selected, candidates=list(dict.fromkeys(candidates)),
        criterion='Mean factual validation action-selection score; not economic utility or test return.',
        scores={k:float(v) for k,v in mean.items()}, caveat='Different goal definitions change conditional information; this is screening, not proof of RTG value.')
    if path.exists() and data.read_json(path) != payload:
        raise ValueError(f'Validation decision changed after downstream work: {name}. Use a new output directory.')
    data.write_json(path, payload); save_csv(path.with_suffix('.csv'), table)
    print(f'Validation selected {name}: {selected}', flush=True)
    return selected


def run_stage(stage, settings, root=OUTPUT):
    root = Path(root); market = None; banks = {}
    for template in [r for r in experiment_plan() if r['stage']==stage]:
        spec = resolve(template, root)
        if market is None:
            c = data.configuration(); c['data']['asset_subset_selection_end_date'] = settings['train_cutoff']
            market = data.load_market(c)
        prepared = prepare_spec(spec, settings, root, market, banks)
        for seed in settings['seeds']:
            policy = fit(spec, seed, prepared, settings, root)
            evaluate_policy(policy, prepared, spec, seed, settings, root, validation=True, full_grid=False)
            del policy; gc.collect()
        del prepared; gc.collect()
    if stage == 'R':
        validation_choice('representation', ['T2_controlled_teachers']+[r['id'] for r in experiment_plan()
            if r['stage']=='R' and not r['extension']], settings, root)
    if stage == 'I':
        parent = data.read_json(root/'decisions/representation.json')['selected']
        validation_choice('interface', [parent]+[r['id'] for r in experiment_plan() if r['stage']=='I'], settings, root)
    if stage == 'L':
        parent = data.read_json(root/'decisions/interface.json')['selected']
        validation_choice('objective', [parent]+[r['id'] for r in experiment_plan() if r['stage']=='L'], settings, root)
    if stage == 'B':
        parent = data.read_json(root/'decisions/objective.json')['selected']
        validation_choice('final', [parent, 'B4_larger_dt'], settings, root)
    return status_table(root)


def status_table(root=OUTPUT):
    rows = []
    for path in sorted((Path(root)/'runs').glob('*/seed_*/summary.json')):
        rows.append(data.read_json(path))
    complete = {(r['id'], r['seed']) for r in rows}
    for path in sorted((Path(root)/'runs').glob('*/seed_*/checkpoint.pt')):
        key = (path.parent.parent.name, int(path.parent.name.split('_')[1]))
        if key not in complete:
            state = m._load_training_checkpoint(path, torch.device('cpu'))
            rows.append(dict(id=key[0], seed=key[1], completed=False, updates=state['update']))
            del state
    return pd.DataFrame(rows)


def evaluate_policy(policy, prepared, spec, seed, settings, root=OUTPUT, validation=True, full_grid=False):
    period = 'validation' if validation else 'development'
    name = period+('_full' if full_grid else '_screen')
    directory = Path(root)/'runs'/spec['id']/f'seed_{seed}'/name
    sweep = evaluation.scenarios(full_grid)
    signature = data.digest([state_hash(policy.state_dict()), prepared['signature'], settings, sweep, period])
    marker = directory/'complete.json'
    if marker.exists():
        if data.read_json(marker)['signature'] != signature:
            raise ValueError(f'Evaluation changed in {directory}. Do not mix checkpoints.')
        return pd.read_csv(directory/'metrics.csv')
    result = evaluation.rollout(policy, prepared, settings, sweep, validation)
    metrics, yearly = evaluation.summarize_rollout(result,sweep,prepared)
    metrics['study'] = spec['id']; metrics['seed'] = seed; metrics['period'] = period
    save_csv(directory/'metrics.csv',metrics); save_csv(directory/'yearly.csv',yearly)
    save_csv(directory/'goal_calibration.csv',result['episodes'])
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory/'paths.tmp'
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **{k:v for k,v in result.items() if k!='episodes'},
            dates=prepared['dataset'].dates[result['indices']].astype(str).to_numpy(dtype='U'),
            assets=np.asarray(prepared['bundle']['permnos'],dtype='U'))
    temp.replace(directory/'paths.npz')
    if validation:
        probe = evaluation.fixed_state_probes(policy,prepared)
        save_csv(directory/'conditioning_geometry.csv',evaluation.probe_geometry(probe))
        # JSON weights are readable and retain asset order in the paired paths file.
        probe['weights'] = probe.weights.map(json.dumps)
        save_csv(directory/'fixed_state_probes.csv',probe)
    data.write_json(marker,dict(signature=signature,scenarios=sweep,
        interpretation='Deployment uses train-derived requested goals, never future achieved RTG.'))
    return metrics


def load_selected(spec,seed,prepared,root):
    policy = Policy(spec,prepared['dataset'])
    checkpoint = m._load_training_checkpoint(Path(root)/'runs'/spec['id']/f'seed_{seed}'/'checkpoint.pt', torch.device('cpu'))
    if not checkpoint['completed']: raise ValueError('Evaluation requires a completed fit.')
    policy.load_state_dict(checkpoint['best_state']); policy.eval()
    return policy


def preflight(settings,root=OUTPUT):
    """Data/learning diagnostics. No full research model is trained here."""
    root = Path(root)
    tiny = synthetic_controls(settings['seeds'])
    save_csv(root/'preflight/synthetic_controls.csv',tiny)
    market = data.load_market(data.configuration()); banks = {}
    frames = []
    for name in ['T1_legacy_horizon','T2_controlled_teachers']:
        template = next(t for t in experiment_plan() if t['id']==name)
        spec = resolve(template,root); prepared = prepare_spec(spec,settings,root,market,banks)
        d = prepared['dataset']; calibrate_losses(d)
        policy = Policy(spec,d)
        batch = d.batch(d.training_pairs(42,0,4))
        loss_terms(policy,batch,d,settings)['objective'].backward()
        if not all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None):
            raise FloatingPointError('CPU gradient preflight failed.')
        probes = predictive_probe(prepared); probes['study'] = name; frames.append(probes)
        save_csv(root/'preflight'/f'{name}_support.csv',data.support_audit(prepared))
        del prepared,policy; gc.collect()
    frame = pd.concat(frames,ignore_index=True)
    save_csv(root/'preflight/predictive_probes.csv',frame)
    data.write_json(root/'preflight/complete.json',dict(
        finite_gradients=True, synthetic_training_only=True,
        caveat='Low-dimensional chronological ridge probes are diagnostics, not conditional mutual-information estimates.'))
    return tiny,frame


def predictive_probe(prepared):
    d = prepared['dataset']; rng = np.random.default_rng(126)
    state_projection = rng.normal(size=(d.state_dim,12))/np.sqrt(d.state_dim)
    action_projection = rng.normal(size=(d.action_dim,8))
    compressed = ((d.states-d.normalizer.state_mean)/d.normalizer.state_std)@state_projection
    rows = []; xs = []; ys = []; gs = []; train_masks = []
    for i,t in enumerate(d.trajectories):
        for train,ends in [(True,d.train_ends),(False,d.val_ends)]:
            steps = ends[np.linspace(0,len(ends)-1,min(100,len(ends)),dtype=int)]
            x = np.column_stack([np.ones(len(steps)),compressed[steps],
                np.full(len(steps),np.log(t['trajectory_lambda'])),d.codec.horizons[steps]/252])
            xs.append(x); ys.append(t['actions'][steps]@action_projection)
            gs.append((t['returns_to_go'][steps]-d.codec.mean)/d.codec.std)
            train_masks.extend([train]*len(steps))
    x,y,g = np.concatenate(xs),np.concatenate(ys),np.concatenate(gs)
    tr = np.asarray(train_masks); va = ~tr
    for mode in ['state_lambda_horizon','plus_factual_rtg','plus_shuffled_rtg']:
        if mode == 'state_lambda_horizon': design=x
        else:
            z=g.copy()
            if mode=='plus_shuffled_rtg': z[tr]=rng.permutation(z[tr])
            design=np.column_stack([x,z])
        fit=data.ridge_fit(design[tr],y[tr]); predicted=data.ridge_predict(fit,design[va])
        rows.append(dict(probe=mode,validation_action_projection_mse=float(np.mean((predicted-y[va])**2)),
            diagnostic_only=True,training_samples=int(tr.sum()),validation_samples=int(va.sum())))
    return pd.DataFrame(rows)


def synthetic_controls(seeds=(42,84,126),steps=100):
    """Small one-step sequence model: action-dependent versus pure-luck rewards."""
    rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        state=rng.normal(size=(768,2)).astype(np.float32)
        action=rng.uniform(.05,.95,size=(768,1)).astype(np.float32)
        signal=.10+.02*np.tanh(state[:,:1])
        for environment in ['controllable','luck']:
            goal=action*signal if environment=='controllable' else rng.normal(.05,.02,size=(768,1)).astype(np.float32)
            x=np.column_stack([state,goal/.1]);y=torch.tensor(action)
            for use in [False,True]:
                set_seed(seed)
                # Three tokens, causal self-attention, scalar action decoder.
                class TinyDT(nn.Module):
                    def __init__(self):
                        super().__init__();self.embed=nn.Linear(1,16)
                        self.position=nn.Parameter(torch.randn(3,16)*.01)
                        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(
                            16,2,32,dropout=0.,batch_first=True),1,enable_nested_tensor=False)
                        self.head=nn.Linear(16,1)
                    def forward(self,z):
                        h=self.embed(z.unsqueeze(-1))+self.position
                        h=self.encoder(h,mask=torch.triu(torch.ones(3,3,dtype=torch.bool),1))
                        return torch.sigmoid(self.head(h[:,-1]))
                model=TinyDT();opt=torch.optim.Adam(model.parameters(),lr=.003)
                inp=torch.tensor(x.copy());
                if not use:inp[:,-1]=0
                for _ in range(steps):
                    opt.zero_grad();loss=F.mse_loss(model(inp[:512]),y[:512]);loss.backward();opt.step()
                with torch.no_grad(): score=float(F.mse_loss(model(inp[512:]),y[512:]))
                rows.append(dict(seed=seed,environment=environment,rtg=use,heldout_action_mse=score))
    return pd.DataFrame(rows)


def finalist_names(root):
    root=Path(root)
    return [data.read_json(root/'decisions/final.json')['selected'],'C1_final_no_rtg','C2_final_shuffled']


def extend_finalists(settings,root=OUTPUT):
    root=Path(root)
    if not settings['extend_finalists']:
        print('Explicit setting: finalist continuation disabled.')
        return finalist_names(root)
    target=int(settings['extension_epochs'])
    if target <= settings['epochs']:raise ValueError('extension_epochs must exceed main epochs.')
    names=[]; market=None;banks={}
    for parent in finalist_names(root):
        spec=deepcopy(data.read_json(resolved_path(root,parent)))
        spec.update(id='E_'+parent,continuation=parent,stage='E',resolved_parent=parent)
        data.write_json(resolved_path(root,spec['id']),spec)
        actual=dict(settings,epochs=target)
        if market is None:market=data.load_market(data.configuration())
        prepared=prepare_spec(spec,actual,root,market,banks)
        for seed in settings['seeds']:
            policy=fit(spec,seed,prepared,actual,root)
            evaluate_policy(policy,prepared,spec,seed,actual,root,True,True)
            del policy;gc.collect()
        names.append(spec['id']);del prepared;gc.collect()
    return names


def lock_evaluation(settings,root=OUTPUT):
    root=Path(root)
    for stage in ['representation','interface','objective','final']:
        if not (root/'decisions'/f'{stage}.json').exists():raise RuntimeError(f'Missing validation decision: {stage}')
    names=[t['id'] for t in experiment_plan()]
    if settings['extend_finalists']:names+=['E_'+name for name in finalist_names(root)]
    records=[]
    for name in names:
        for seed in settings['seeds']:
            path=root/'runs'/name/f'seed_{seed}'/'summary.json'
            if not path.exists() or not data.read_json(path)['completed']:
                raise RuntimeError(f'Unfinished planned fit {name}/{seed}; development evaluation remains locked.')
            summary=data.read_json(path)
            records.append(dict(study=name,seed=seed,selected_state_hash=summary['selected_state_hash']))
    payload=dict(records=records,decisions={p.stem:data.read_json(p) for p in (root/'decisions').glob('*.json')},
        interpretation='All model choices above used validation only. Historical inspection of 2022-2024 cannot be undone.')
    path=root/'evaluation_lock.json'
    if path.exists() and data.read_json(path)!=payload:raise ValueError('Selections changed after evaluation was locked.')
    data.write_json(path,payload)
    return pd.DataFrame(records)


def run_development(settings,root=OUTPUT):
    root=Path(root)
    lock=data.read_json(root/'evaluation_lock.json')
    # Full surfaces for the final matched triplet; smaller diagnostic grids for
    # all other planned experiments. No further selection is performed here.
    final=set(('E_'+n if settings['extend_finalists'] else n) for n in finalist_names(root))
    market=data.load_market(data.configuration());banks={}
    for name in dict.fromkeys(r['study'] for r in lock['records']):
        spec=data.read_json(resolved_path(root,name));actual=dict(settings)
        if spec.get('continuation'):actual['epochs']=settings['extension_epochs']
        prepared=prepare_spec(spec,actual,root,market,banks)
        for seed in settings['seeds']:
            policy=load_selected(spec,seed,prepared,root)
            expected=next(r['selected_state_hash'] for r in lock['records'] if r['study']==name and r['seed']==seed)
            if state_hash(policy.state_dict())!=expected:raise ValueError('Selected model changed after evaluation lock.')
            evaluate_policy(policy,prepared,spec,seed,actual,root,False,name in final)
            del policy;gc.collect()
        del prepared;gc.collect()
    return collect_results(root,settings)


def run_confirmation(settings,root=OUTPUT):
    if not settings['run_confirmation']:
        print('Explicit setting: temporal confirmation disabled.');return pd.DataFrame()
    root=Path(root)
    if not (root/'evaluation_lock.json').exists():raise RuntimeError('Finish validation choices first.')
    parent=data.read_json(resolved_path(root,data.read_json(root/'decisions/final.json')['selected']))
    rows=[]
    for year in [2018,2020]:
        actual=dict(settings,train_cutoff=f'{year-1}-09-30',validation_start=f'{year}-01-01',
            validation_end=f'{year}-12-31',development_start=f'{year+1}-01-01',
            development_end=f'{year+2}-12-31',epochs=settings['extension_epochs'] if settings['extend_finalists'] else settings['epochs'],
            extend_finalists=False,run_confirmation=False)
        directory=root/'confirmation'/str(year);register(actual,directory)
        c=data.configuration();c['data']['asset_subset_selection_end_date']=actual['train_cutoff']
        market=data.load_market(c);banks={}
        specs=[]
        for no_rtg in [False,True]:
            spec=deepcopy(parent);spec.update(id='fold_no_rtg' if no_rtg else 'fold_factual',stage='F')
            spec['options']['rtg_enabled']=not no_rtg;spec['options']['shuffle']=False
            data.write_json(resolved_path(directory,spec['id']),spec);specs.append(spec)
            prepared=prepare_spec(spec,actual,directory,market,banks)
            for seed in actual['seeds']:
                policy=fit(spec,seed,prepared,actual,directory)
                evaluate_policy(policy,prepared,spec,seed,actual,directory,True,True)
                del policy;gc.collect()
            del prepared;gc.collect()
        data.write_json(directory/'fold_selection_complete.json',dict(parent=parent['id'],
            fixed_architecture=True,checkpoint_selection='Own-fold validation, no fold test selection'))
        for spec in specs:
            prepared=prepare_spec(spec,actual,directory,market,banks)
            for seed in actual['seeds']:
                policy=load_selected(spec,seed,prepared,directory)
                result=evaluate_policy(policy,prepared,spec,seed,actual,directory,False,True)
                rows.append(result.assign(fold=year));del policy;gc.collect()
            del prepared;gc.collect()
    frame=pd.concat(rows,ignore_index=True);save_csv(root/'summary/temporal_confirmation.csv',frame)
    return frame


def collect_results(root=OUTPUT,settings=None):
    root=Path(root);settings=settings or data.default_settings();frames=[]
    for path in sorted((root/'runs').glob('*/seed_*/*/metrics.csv')):
        if not (path.parent/'complete.json').exists():continue
        frame=pd.read_csv(path);frame['grid']=path.parent.name;frames.append(frame)
    if not frames:return pd.DataFrame()
    frame=pd.concat(frames,ignore_index=True)
    # Prefer full grids when a configuration has both screen and full evaluation.
    frame['priority']=frame.grid.str.endswith('_full').astype(int)
    frame=frame.sort_values('priority').drop_duplicates(
        ['study','seed','period','lambda_value','quantile','request_type'],keep='last').drop(columns='priority')
    save_csv(root/'summary/metrics.csv',frame)
    save_csv(root/'summary/rtg_sensitivity.csv',evaluation.sensitivity_table(frame,settings['return_effect_threshold']))
    save_csv(root/'summary/status.csv',status_table(root))
    bootstrap=[]
    for path in sorted((root/'runs').glob('*/seed_*/development_full/paths.npz')):
        marker=data.read_json(path.parent/'complete.json');sweep=marker['scenarios']
        with np.load(path,allow_pickle=False) as z:
            for lam in [.05,1.,20.]:
                matches=[(i,s) for i,s in enumerate(sweep) if s['request_type']=='within_lambda' and s['lambda_value']==lam]
                lo=min(matches,key=lambda x:x[1]['quantile'])[0];hi=max(matches,key=lambda x:x[1]['quantile'])[0]
                for block in [21,63]:
                    bootstrap.append(dict(study=path.parent.parent.parent.name,
                        seed=int(path.parent.parent.name.split('_')[1]),lambda_value=lam,
                        endpoint_return_gap=evaluation.performance(z['returns'][hi])['annualized_return']-evaluation.performance(z['returns'][lo])['annualized_return'],
                        **evaluation.paired_bootstrap(z['returns'][lo],z['returns'][hi],settings['bootstrap_resamples'],block)))
    save_csv(root/'summary/rtg_endpoint_bootstrap.csv',pd.DataFrame(bootstrap))
    paired_comparisons(root,frame,settings)
    return frame


def paired_comparisons(root,frame,settings):
    """Keep final factual/no/shuffle contrasts separate from the model search."""
    root=Path(root);decision=root/'decisions/final.json'
    if not decision.exists():return pd.DataFrame()
    factual=data.read_json(decision)['selected']
    pairs=[('T3_controlled_no_rtg','T2_controlled_teachers'),
           ('T4_controlled_shuffled','T2_controlled_teachers'),
           ('C1_final_no_rtg',factual),('C2_final_shuffled',factual)]
    if settings['extend_finalists']:
        pairs += [('E_C1_final_no_rtg','E_'+factual),('E_C2_final_shuffled','E_'+factual)]
    keys=['seed','period','lambda_value','quantile','request_type'];rows=[];gaps=[]
    numeric=['annualized_return','annualized_volatility','max_drawdown','goal_rmse','avg_effective_assets']
    for control,main in pairs:
        left=frame[frame.study==main];right=frame[frame.study==control]
        matched=left.merge(right,on=keys,suffixes=('_factual','_control'),validate='one_to_one')
        for _,r in matched.iterrows():
            row={k:r[k] for k in keys};row.update(factual=main,control=control)
            for metric in numeric:row[metric+'_factual_minus_control']=r[metric+'_factual']-r[metric+'_control']
            rows.append(row)
        subset=matched[matched.request_type=='within_lambda']
        for group,g in subset.groupby(['seed','period','lambda_value']):
            g=g.sort_values('quantile');lo,hi=g.iloc[0],g.iloc[-1]
            gf=hi.annualized_return_factual-lo.annualized_return_factual
            gc_=hi.annualized_return_control-lo.annualized_return_control
            gaps.append(dict(seed=group[0],period=group[1],lambda_value=group[2],factual=main,control=control,
                factual_return_gap=gf,control_return_gap=gc_,difference_in_return_gaps=gf-gc_,
                factual_effect_above_threshold=bool(gf>=settings['return_effect_threshold'])))
    result=pd.DataFrame(rows)
    save_csv(root/'summary/paired_policy_comparisons.csv',result)
    save_csv(root/'summary/paired_control_effects.csv',pd.DataFrame(gaps))
    histories=[]
    for control,main in pairs:
        for seed in settings['seeds']:
            a=root/'runs'/main/f'seed_{seed}'/'summary.json';b=root/'runs'/control/f'seed_{seed}'/'summary.json'
            if a.exists() and b.exists():
                histories.append(dict(factual=main,control=control,seed=seed,
                    selection_factual_minus_control=data.read_json(a)['best_selection']-data.read_json(b)['best_selection']))
    save_csv(root/'summary/paired_validation.csv',pd.DataFrame(histories))
    return result


def plot_results(root=OUTPUT,settings=None):
    root=Path(root);frame=collect_results(root,settings)
    if frame.empty:print('No completed evaluation yet.');return
    output=root/'plots';output.mkdir(parents=True,exist_ok=True)
    highlights={'T2_controlled_teachers'}
    if (root/'decisions/final.json').exists():
        highlights.update(finalist_names(root));highlights.update('E_'+n for n in finalist_names(root))
    def save(fig,name):
        fig.tight_layout();fig.savefig(output/(name+'.pdf'),bbox_inches='tight')
        fig.savefig(output/(name+'.png'),dpi=150,bbox_inches='tight')
        if any(name.startswith(h+'_') for h in highlights):plt.show()
        plt.close(fig)
    for name,g in frame.groupby('study'):
        fig,axes=plt.subplots(1,3,figsize=(16,4))
        for path in sorted((root/'runs'/name).glob('seed_*/history.csv')):
            h=pd.read_csv(path);label=path.parent.name
            axes[0].plot(h.epoch,h.train_fixed_loss,label=label+' train')
            axes[0].plot(h.epoch,h.val_fixed_loss,'--',label=label+' val')
            axes[1].plot(h.epoch,h.train_objective,label=label+' train')
            axes[1].plot(h.epoch,h.val_objective,'--',label=label+' val')
            axes[2].plot(h.epoch,h.val_selection,label=label)
        for ax,title in zip(axes,['Comparable fixed action loss','Experiment-specific objective','Validation selection']):
            ax.set(title=title,xlabel='epoch');ax.grid(alpha=.2);ax.legend(fontsize=6)
        fig.suptitle(name);save(fig,name+'_convergence')
        for period,p in g.groupby('period'):
            surface=p[p.request_type=='within_lambda']
            mean=surface.groupby(['lambda_value','quantile']).mean(numeric_only=True).reset_index()
            fig,axes=plt.subplots(1,4,figsize=(18,4))
            for ax,metric in zip(axes,['annualized_return','annualized_volatility','max_drawdown','avg_effective_assets']):
                matrix=mean.pivot(index='lambda_value',columns='quantile',values=metric)
                im=ax.imshow(matrix.to_numpy(),origin='lower',aspect='auto')
                ax.set(title=metric,xlabel='Training goal quantile',ylabel='lambda')
                ax.set_xticks(range(len(matrix.columns)),[f'{x:g}' for x in matrix.columns])
                ax.set_yticks(range(len(matrix.index)),[f'{x:g}' for x in matrix.index]);fig.colorbar(im,ax=ax)
            fig.suptitle(name+' / '+period+' (quantiles can mean different numerical budgets across lambda)')
            save(fig,name+'_'+period+'_surface')
            fig,axes=plt.subplots(1,2,figsize=(12,4))
            for (lam,seed),one in surface.groupby(['lambda_value','seed']):
                if lam not in [.05,1.,20.]:continue
                one=one.sort_values('quantile')
                axes[0].plot(one['quantile'],one.annualized_return,'o-',alpha=.6,label=f'lambda {lam:g}, seed {seed}')
            common=p[(p.request_type=='common_budget')&p.common_budget_available.astype(bool)]
            for seed,one in common.groupby('seed'):
                one=one.sort_values('lambda_value');axes[1].plot(one.annualized_volatility,one.annualized_return,'o-',label=str(seed))
            axes[0].set(xlabel='Requested training goal quantile',ylabel='Realized CAGR',title='RTG response, fixed lambda')
            axes[1].set(xlabel='Annual volatility',ylabel='CAGR',title='Lambda frontier, common return budgets')
            for ax in axes:
                ax.grid(alpha=.2)
                if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=5)
            save(fig,name+'_'+period+'_control')
    write_evidence_summary(root,frame)


def write_evidence_summary(root,frame):
    questions=[
        ('Teacher support','audits/*/conditional_support.csv','Are same-state/same-lambda actions and goals actually diverse?'),
        ('Prediction','preflight/predictive_probes.csv','Does factual RTG help beyond compressed state/lambda/horizon? Diagnostic only.'),
        ('Action sensitivity','runs/*/seed_*/validation_*/fixed_state_probes.csv','Changing weights is not proof of better returns.'),
        ('Return control','summary/rtg_sensitivity.csv','Require non-flat effects and paired factual/no/shuffle comparisons.'),
        ('Matched controls','summary/paired_control_effects.csv','Factual minus control response gaps, same data/config/seed; not a cherry-picked cross-model comparison.'),
        ('Control geometry','runs/*/seed_*/validation_*/conditioning_geometry.csv','Compare RTG/lambda action response and forecast return/volatility directions; not a general causal theorem.'),
        ('Uncertainty','summary/rtg_endpoint_bootstrap.csv','Paired date blocks; conditional on selected models, not multiple-search-adjusted.'),
        ('Temporal transfer','summary/temporal_confirmation.csv','Earlier folds retrain normalization, universe and model; same market history is not independent.'),
    ]
    save_csv(Path(root)/'summary/evidence_map.csv',pd.DataFrame(questions,columns=['question','artifact','interpretation']))
    text='# V26 evidence guide\n\n'
    text+='Primary claim: correct return information should add useful control beyond state and lambda.\n\n'
    text+='No success is inferred merely from sensitivity, a lower training loss, or a selected best curve.\n\n'
    for question,artifact,interpretation in questions:text+=f'- {question}: `{artifact}`. {interpretation}\n'
    text+='\nLimitations: previously inspected development years; marginal support checks; price-taking backtest; fixed cash; no transaction costs; a 500-stock training-selected subset; no general monotonicity theorem.\n'
    path=Path(root)/'summary/README.md';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text,encoding='utf-8')
