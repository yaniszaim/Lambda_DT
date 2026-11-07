"""Small, known-dynamics position market for V29 identification experiments.

One risky fixed-notional position plus cash, discrete exposures, exogenous Markov
signal, symmetric shocks and optional trading fees. This is a diagnostic model,
not a realistic financial simulator or an independent financial backtest.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import controllability_v29 as study
import lambda_rtg_v27 as base
import rtg_data_v26 as data
import joint_evaluation_v27 as ev

POSITIONS = np.linspace(0, 1, 9)
SIGNALS = np.array([-1., 0., 1.])
TRANSITION = .75*np.eye(3)+.25*np.ones((3, 3))/3


def environments(t):
    return [dict(id=i, alpha=float(a), sigma=float(n), fee=float(c))
            for i, (a, n, c) in enumerate(product(t['signal_strengths'], t['noises'], t['fees']))]


def teacher_policy(env, lam, quality, planner, horizon, bias=0.):
    """Finite-horizon DP for the teacher's forecast, followed by true policy evaluation."""
    policy = np.zeros((horizon, 3, len(POSITIONS)), int)
    value = np.zeros((horizon+1, 3, len(POSITIONS)))
    for t in range(horizon-1, -1, -1):
        for z, signal in enumerate(SIGNALS):
            continuation = TRANSITION[z]@value[t+1] if planner else np.zeros(len(POSITIONS))
            for h, holding in enumerate(POSITIONS):
                q = POSITIONS*(quality*env['alpha']*signal+bias)-env['fee']*abs(POSITIONS-holding)
                q -= 6*lam*POSITIONS**2*env['sigma']**2
                q += continuation
                action = int(q.argmax()); policy[t, z, h] = action; value[t, z, h] = q[action]
    reward, cost = evaluate_teacher(policy, env)
    return policy, reward, cost


def evaluate_teacher(policy, env):
    horizon = len(policy)
    value = np.zeros((horizon+1, 3, len(POSITIONS))); cost = value.copy()
    for t in range(horizon-1, -1, -1):
        for z, signal in enumerate(SIGNALS):
            for h, old in enumerate(POSITIONS):
                a = policy[t, z, h]; x = POSITIONS[a]
                value[t, z, h] = x*env['alpha']*signal-env['fee']*abs(x-old)+TRANSITION[z]@value[t+1, :, a]
                cost[t, z, h] = x*x*env['sigma']**2+TRANSITION[z]@cost[t+1, :, a]
    return value, cost


def market_paths(env, horizon, count, seed):
    rng = np.random.default_rng([seed, env['id']])
    z = np.ones((count, horizon+1), int)
    innovations = rng.choice([-1., 1.], (count, horizon))
    for t in range(horizon):
        u = rng.random(count)
        z[:, t+1] = (u[:, None] > TRANSITION[z[:, t]].cumsum(-1)).sum(-1).clip(0, 2)
    returns = env['alpha']*SIGNALS[z[:, :-1]]+env['sigma']*innovations
    return z, returns


def observations(z, holding, previous_reward, t, horizon, env):
    z, holding, previous_reward = np.broadcast_arrays(z, holding, previous_reward)
    return np.stack([SIGNALS[z], POSITIONS[holding], np.full(z.shape, (horizon-t)/horizon),
        np.full(z.shape, env['alpha']/.002), np.full(z.shape, env['sigma']/.025),
        np.full(z.shape, env['fee']/.002), previous_reward/.025], -1).astype(np.float32)


def make_bank(t, split):
    count = t['episodes_per_teacher'] if split == 'train' else t['validation_episodes']
    seed = t['train_seed'] if split == 'train' else t['validation_seed']
    rows = {k: [] for k in ['states', 'actions', 'raw', 'oracle', 'budget', 'lambda',
                           'env', 'quality', 'planner', 'path_group']}
    horizon = t['horizon']
    for env in environments(t):
        signal, market = market_paths(env, horizon, count, seed)
        for lam, quality, planner in product(t['lambdas'], t['quality'], [False, True]):
            # Optimistic, imperfect teachers provide risky behavior even when
            # the true signal has no predictive value. Otherwise the no-signal
            # cell would contain only cash and could not test lucky RTG labels.
            policy, values, _ = teacher_policy(env, lam, quality, planner, horizon,
                                               bias=.002*(1-quality))
            holding = np.zeros(count, int); last_reward = np.zeros(count)
            states = np.zeros((count, horizon, 7), np.float32)
            actions = np.zeros((count, horizon), int); rewards = np.zeros_like(actions, float)
            costs = rewards.copy(); oracle = rewards.copy()
            for step in range(horizon):
                z = signal[:, step]
                states[:, step] = observations(z, holding, last_reward, step, horizon, env)
                a = policy[step, z, holding]
                oracle[:, step] = values[step, z, holding]
                rewards[:, step] = POSITIONS[a]*market[:, step]-env['fee']*abs(POSITIONS[a]-POSITIONS[holding])
                costs[:, step] = POSITIONS[a]**2*env['sigma']**2
                actions[:, step] = a; holding = a; last_reward = rewards[:, step]
            for key, value in dict(states=states, actions=actions,
                raw=np.cumsum(rewards[:, ::-1], 1)[:, ::-1], oracle=oracle,
                budget=np.cumsum(costs[:, ::-1], 1)[:, ::-1],
                **{'lambda': np.full(count, lam)}, env=np.full(count, env['id']),
                quality=np.full(count, quality), planner=np.full(count, planner),
                path_group=np.arange(count)).items():
                rows[key].append(value)
    return {key: np.concatenate(value).astype(np.float32 if key not in ['actions', 'env', 'path_group'] else np.int64)
            for key, value in rows.items()}


def regression_features(bank):
    # Behavior descriptors are used ONLY for offline label estimation, never as policy inputs.
    x = bank['states'].astype(float); n, h, _ = x.shape
    descriptor = np.stack([np.log(bank['lambda']), bank['quality'], bank['planner']], -1)
    v = np.concatenate([np.ones((n, h, 1)), x,
                        np.broadcast_to(descriptor[:, None], (n, h, 3))], -1)
    return np.concatenate([v, v*v, x[:, :, 2:3]*v], -1)


def estimate_labels(train, validation):
    x, z = regression_features(train), regression_features(validation)
    y = train['raw']; result = np.zeros_like(y)
    # Group the SAME simulated market path across all teachers into one fold.
    fold = train['path_group'] % 2
    if len(np.unique(fold)) < 2: raise ValueError('At least two independent training paths required.')
    for part in [0, 1]:
        use = fold != part
        fitted = data.ridge_fit(x[use].reshape(-1, x.shape[-1]), y[use].ravel())
        result[~use] = data.ridge_predict(fitted, x[~use].reshape(-1, x.shape[-1])).reshape(result[~use].shape)
    fitted = data.ridge_fit(x.reshape(-1, x.shape[-1]), y.ravel())
    estimated_val = data.ridge_predict(fitted, z.reshape(-1, z.shape[-1])).reshape(validation['raw'].shape)
    return result.astype(np.float32), estimated_val.astype(np.float32)


def prepare(s, root=study.OUTPUT):
    directory = Path(root)/'simulation_data'; directory.mkdir(parents=True, exist_ok=True)
    marker = directory/'complete.json'; signature = data.digest([s['toy'], study.source_hashes()])
    if marker.exists():
        if data.read_json(marker)['signature'] != signature: raise ValueError('Changed simulation bank.')
        banks = []
        for split in ['train', 'validation']:
            with np.load(directory/f'{split}.npz', allow_pickle=False) as a: banks.append(dict(a))
        return banks[0], banks[1]
    train, validation = make_bank(s['toy'], 'train'), make_bank(s['toy'], 'validation')
    train['estimated'], validation['estimated'] = estimate_labels(train, validation)
    for split, bank in [('train', train), ('validation', validation)]:
        ev.save_arrays(directory/f'{split}.npz', **bank)
    data.write_json(marker, dict(signature=signature, train_episodes=len(train['states']),
        validation_episodes=len(validation['states']),
        expected_label='Oracle DP or group-cross-fitted expected return estimate; not raw RTG.',
        pooling='Models learn all observable alpha/noise/fee conditions jointly; test paths are independent.',
        task='Fixed-notional position; no market impact, wealth compounding or capital ruin.',
        cost='Additive conditional return variance; not total return variance or drawdown.'))
    base.csv(directory/'label_quality.csv', pd.DataFrame([
        dict(split=name, rmse_to_oracle=float(np.sqrt(np.mean((b['estimated']-b['oracle'])**2))),
             raw_rmse_to_oracle=float(np.sqrt(np.mean((b['raw']-b['oracle'])**2))))
        for name, b in [('train_crossfit', train), ('validation', validation)]]))
    return train, validation


def augment_bank(bank, settings):
    """CDT-inspired conflict relabeling within identical initial environment/state.

    No invented state/action pair. The original factual bank remains the observer
    target. Density filtering and all original CDT implementation details are NOT
    reproduced; this is an explicitly controlled discrete-action adaptation.
    """
    rng = np.random.default_rng(29004); donors = []; extra_reward = []; extra_cost = []
    for env in np.unique(bank['env']):
        members = np.flatnonzero(bank['env'] == env)
        c, r = bank['budget'][members, 0], bank['raw'][members, 0]
        for _ in range(max(1, int(len(members)*settings['augmentation_fraction']))):
            budget = rng.uniform(float(c.min()), float(c.max())+1e-10)
            eligible = np.flatnonzero(c <= budget)
            if not len(eligible): continue
            best = eligible[np.argmax(r[eligible])]
            goal = r[best]+rng.uniform(0, max(float(r.max()-r.min()), 1e-4))
            donors.append(members[best]); extra_reward.append(goal-r[best]); extra_cost.append(budget-c[best])
    if not donors: return bank
    result = {key: np.concatenate([value, value[donors]], axis=0) for key, value in bank.items()}
    result['raw'][len(bank['states']):] += np.asarray(extra_reward)[:, None]
    result['budget'][len(bank['states']):] += np.asarray(extra_cost)[:, None]
    return result


def scales(bank):
    result = {}
    for key in ['raw', 'oracle', 'estimated', 'budget']:
        result[key] = (float(bank[key].mean()), max(float(bank[key].std()), 1e-5))
    result['lambda'] = (float(np.log(bank['lambda']).mean()), max(float(np.log(bank['lambda']).std()), 1e-5))
    return result


class ToyPolicy(nn.Module):
    def __init__(self, spec, settings, scaling):
        super().__init__(); self.spec = deepcopy(spec); self.scaling = scaling
        width = settings['hidden']; self.horizon = settings['horizon']
        self.state_embed = nn.Linear(7, width)
        self.goal_embed = nn.Linear(1, width); self.control_embed = nn.Linear(1, width)
        self.time_embed = nn.Embedding(self.horizon, width)
        self.modality = nn.Parameter(torch.zeros(3, width))
        if spec['architecture'] == 'transformer':
            layer = nn.TransformerEncoderLayer(width, 4, width*4, .05, batch_first=True,
                                               activation='gelu', norm_first=True)
            self.network = nn.TransformerEncoder(layer, settings['layers'], enable_nested_tensor=False)
        else:
            inputs = width if spec['architecture'] == 'current' else width*self.horizon
            self.network = nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.head = nn.Linear(width, len(POSITIONS))

    def forward(self, states, goal, control):
        if self.spec['goal'] == 'none': goal = torch.zeros_like(goal)
        else:
            mean, std = self.scaling[self.spec['goal']]; goal = (goal-mean)/std
        kind = self.spec['control']
        if kind == 'none': control = torch.zeros_like(control)
        else:
            mean, std = self.scaling[kind]
            control = (torch.log(control.clamp_min(1e-8)) if kind == 'lambda' else control)-mean
            control = control/std
        length = states.shape[1]; time = self.time_embed(torch.arange(length, device=states.device))
        state = self.state_embed(states)+time
        g, c = self.goal_embed(goal[..., None])+time, self.control_embed(control[..., None])+time
        if self.spec['architecture'] == 'transformer':
            x = torch.stack([c+self.modality[0], g+self.modality[1], state+self.modality[2]], 2)
            x = x.reshape(len(states), 3*length, -1)
            mask = torch.triu(torch.ones(3*length, 3*length, device=x.device, dtype=torch.bool), 1)
            x = self.network(x, mask=mask)[:, 2::3]
        else:
            x = state+g+c
            if self.spec['architecture'] == 'mlp':
                x = F.pad(x, (0, 0, self.horizon-1, 0)).unfold(1, self.horizon, 1)
                x = x.permute(0, 1, 3, 2).flatten(2)
            x = self.network(x)
        return self.head(x)


def batch(bank, indices, spec):
    states = torch.as_tensor(bank['states'][indices])
    goal_key = spec['goal'] if spec['goal'] != 'none' else 'raw'
    goal = torch.as_tensor(bank[goal_key][indices])
    control = bank['budget'][indices] if spec['control'] == 'budget' else np.broadcast_to(
        bank['lambda'][indices, None], goal.shape).copy()
    return states, goal, torch.as_tensor(control), torch.as_tensor(bank['actions'][indices]).long()


def objective(model, bank, indices, entropy=0.):
    states, goal, control, actions = batch(bank, indices, model.spec)
    logits = model(states, goal, control)
    loss = F.cross_entropy(logits.reshape(-1, len(POSITIONS)), actions.reshape(-1))
    if entropy:
        logp = logits.log_softmax(-1)
        loss += entropy*(logp.exp()*logp).sum(-1).mean()
    return loss


def run(s, root=study.OUTPUT, train=None, validation=None):
    if train is None: train, validation = prepare(s, root)
    root = Path(root); t = s['toy']; scaling = scales(train)
    manifest = data.read_json(root/'protocol.json')['signature']; rows = []
    eval_rng = np.random.default_rng(29005)
    train_ix = eval_rng.choice(len(train['states']), min(512, len(train['states'])), replace=False)
    val_ix = eval_rng.choice(len(validation['states']), min(512, len(validation['states'])), replace=False)
    augmented = augment_bank(train, t)
    for spec in study.toy_plan():
        bank = augmented if spec['augment'] else train
        for seed in s['seeds']:
            base.set_seed(seed); model = ToyPolicy(spec, t, scaling)
            directory = root/'simulation'/spec['id']/f'seed_{seed}'
            signature = data.digest([manifest, spec, seed, scaling])

            def train_step(policy, update):
                rng = np.random.default_rng([seed, update, 29006])
                indices = rng.integers(len(bank['states']), size=t['batch_size'])
                return objective(policy, bank, indices, t['entropy_weight'] if spec['stochastic'] else 0.)

            def observe(policy):
                scores = []
                with torch.no_grad():
                    for source, indices in [(train, train_ix), (validation, val_ix)]:
                        values = [float(objective(policy, source, chunk))*len(chunk)
                                  for chunk in np.array_split(indices, max(1, int(np.ceil(len(indices)/64))))]
                        scores.append(sum(values)/len(indices))
                return dict(train_loss=scores[0], val_loss=scores[1])

            model = study.fit(model, directory, signature, train_step, observe, t['updates'],
                t['observe_every'], t['checkpoint_every'], seed, learning_rate=3e-4)
            rows.extend(evaluate(model, train, t, directory, seed))
            base.csv(root/'simulation_metrics.csv', pd.DataFrame(rows))
            del model
    return pd.DataFrame(rows)


@torch.no_grad()
def evaluate(model, bank, t, directory, seed):
    rows = []; directory = Path(directory)
    model_hash = base.legacy.state_hash(model.state_dict())
    for env in environments(t):
        members = bank['env'] == env['id']
        # Same numeric requests for all methods. Oracle ranges are used ONLY in this
        # known-dynamics diagnostic, never in real-data training or deployment.
        # Include requests supported by realized outcomes BUT NOT necessarily
        # by expected outcomes; otherwise the no-signal luck test is vacuous.
        expected_range = np.quantile(bank['oracle'][members, 0], [0., 1.])
        goals = np.unique(np.r_[np.quantile(bank['raw'][members, 0], t['goals']),
                                np.quantile(bank['oracle'][members, 0], t['goals'])])
        budgets = np.quantile(bank['budget'][members, 0], [.1, .5, .9])
        controls = budgets if model.spec['control'] == 'budget' else t['lambdas']
        if model.spec['control'] == 'none': controls = [1.]
        if model.spec['goal'] == 'none': goals = goals[len(goals)//2:len(goals)//2+1]
        for ci, control in enumerate(controls):
            for gi, goal in enumerate(goals):
                feedbacks = ['clock'] if model.spec['goal'] in ['oracle', 'estimated'] else ['portfolio']
                # Same raw-label model under a clock rule isolates label changes
                # from request-accounting changes in the expected-label comparison.
                if model.spec['id'] == 'S_joint': feedbacks += ['clock']
                for feedback in feedbacks:
                    path = directory/'evaluation'/f'env_{env["id"]}_c{ci}_g{gi}_{feedback}.json'
                    sig = data.digest([model_hash, t, env, float(control), float(goal), feedback])
                    if path.exists():
                        saved = data.read_json(path)
                        if saved['signature'] != sig: raise ValueError(f'Stale simulation evaluation: {path}')
                        rows.append(saved['result']); continue
                    result, arrays = rollout(model, env, t, float(control), float(goal), feedback, seed)
                    row = dict(model=model.spec['id'], seed=seed, **env, control=float(control),
                        control_type=model.spec['control'], goal=float(goal), goal_index=gi,
                        expected_teacher_support=bool(expected_range[0]-1e-8 <= goal <= expected_range[1]+1e-8),
                        expected_teacher_min=float(expected_range[0]), expected_teacher_max=float(expected_range[1]),
                        feedback=feedback, episode_path=str(path.with_suffix('.npz')), **result)
                    ev.save_arrays(path.with_suffix('.npz'), **arrays)
                    data.write_json(path, dict(signature=sig, result=row)); rows.append(row)
    return rows


@torch.no_grad()
def rollout(model, env, t, control, goal, feedback, seed):
    horizon, count = t['horizon'], t['evaluation_paths']
    z, market = market_paths(env, horizon, count, t['test_seed'])
    action_rng = np.random.default_rng([seed, env['id'], 29007])
    states = np.zeros((count, horizon, 7), np.float32)
    requests = np.full((count, horizon), goal, np.float32)
    controls = np.full((count, horizon), control, np.float32)
    actions = np.zeros((count, horizon), int); returns = np.zeros((count, horizon)); costs = returns.copy()
    holding = np.zeros(count, int); last = np.zeros(count)
    for step in range(horizon):
        states[:, step] = observations(z[:, step], holding, last, step, horizon, env)
        logits = model(torch.as_tensor(states[:, :step+1]), torch.as_tensor(requests[:, :step+1]),
                       torch.as_tensor(controls[:, :step+1]))[:, -1]
        if model.spec['stochastic']:
            cdf = logits.softmax(-1).numpy().cumsum(-1)
            action = (action_rng.random(count)[:, None] > cdf).sum(-1).clip(0, len(POSITIONS)-1)
        else: action = logits.argmax(-1).numpy()
        returns[:, step] = POSITIONS[action]*market[:, step]-env['fee']*abs(POSITIONS[action]-POSITIONS[holding])
        costs[:, step] = POSITIONS[action]**2*env['sigma']**2
        actions[:, step] = action; holding = action; last = returns[:, step]
        if step+1 < horizon:
            requests[:, step+1] = goal*(horizon-step-1)/horizon if feedback == 'clock' else requests[:, step]-last
            if model.spec['control'] == 'budget': controls[:, step+1] = controls[:, step]-costs[:, step]
    total = returns.sum(-1); total_cost = costs.sum(-1)
    result = dict(expected_return=float(total.mean()), return_se=float(total.std(ddof=1)/np.sqrt(count)) if count > 1 else 0.,
        return_std=float(total.std()), mean_cost=float(total_cost.mean()),
        target_bias=float(total.mean()-goal), shortfall=float(np.maximum(goal-total, 0).mean()),
        attainment=float((total >= goal).mean()), mean_turnover=float(np.abs(np.diff(np.column_stack(
            [np.zeros(count), POSITIONS[actions]]), axis=1)).sum(-1).mean()),
        cost_violation_rate=float((total_cost > control+1e-10).mean()) if model.spec['control'] == 'budget' else np.nan)
    if model.spec['control'] == 'lambda':
        _, value, c = teacher_policy(env, control, 1., True, horizon)
        _, myopic_value, myopic_cost = teacher_policy(env, control, 1., False, horizon)
        result['optimal_utility'] = float(value[0, 1, 0]-6*control*c[0, 1, 0])
        result['myopic_utility'] = float(myopic_value[0, 1, 0]-6*control*myopic_cost[0, 1, 0])
        result['planning_advantage'] = result['optimal_utility']-result['myopic_utility']
        result['utility_regret'] = result['optimal_utility']-float(np.mean(total-6*control*total_cost))
    return result, dict(episode_returns=total, episode_costs=total_cost, positions=POSITIONS[actions],
                        requests=requests, controls=controls)


def plots(root=study.OUTPUT):
    import matplotlib.pyplot as plt
    root = Path(root); f = pd.read_csv(root/'simulation_metrics.csv')
    directory = root/'plots'; directory.mkdir(exist_ok=True); figures = []
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for name, part in f.groupby('model'):
        a = part.groupby('sigma')[['target_bias', 'expected_return']].mean()
        axes[0].plot(a.index, a.target_bias*100, 'o-', label=name)
        b = part.groupby('fee').mean(numeric_only=True)
        if 'utility_regret' in b: axes[1].plot(b.index, b.utility_regret*100, 'o-', label=name)
        if part.cost_violation_rate.notna().any():
            c = part.groupby('goal_index').cost_violation_rate.mean()
            axes[2].plot(c.index, c, 'o-', label=name)
    axes[0].set(xlabel='Shock standard deviation', ylabel='Mean goal bias (pp)', title='Skill vs luck (pooled descriptive means)')
    axes[1].set(xlabel='One-way transaction fee', ylabel='Utility regret (pp)', title='Intertemporal consequences')
    axes[2].set(xlabel='Return request index', ylabel='Cost-budget violation rate', title='Conflicting requests')
    axes[0].legend(fontsize=6); axes[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(directory/'controlled_market.png', dpi=150); figures.append(fig)
    return figures
