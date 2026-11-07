"""V29 real-data diagnosis and matched summary-state/budget-token experiments."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import controllability_v29 as study
import lambda_rtg_v27 as base
import joint_evaluation_v27 as ev
import rtg_data_v26 as data


def risk_cost(weights, bundle, steps):
    """Daily forecast variance, not realized volatility or drawdown."""
    w = np.asarray(weights)
    return ((w*w*bundle['ex_ante_idiosyncratic_variance'][steps]).sum(-1)
            + np.asarray(bundle['ex_ante_factor_variance'])[steps].reshape(-1)
            * (w*bundle['ex_ante_factor_beta'][steps]).sum(-1)**2)/252


def causal_summaries(bundle):
    mask = bundle['tradable_mask'][:, :-1]
    market = (bundle['returns'][:, :-1]*mask).sum(-1)/np.maximum(mask.sum(-1), 1)
    r = pd.Series(market)
    return np.column_stack([r.rolling(20, min_periods=1).mean(),
        r.rolling(60, min_periods=1).mean(), r.rolling(20, min_periods=2).std().fillna(0),
        r.rolling(60, min_periods=2).std().fillna(0)]).astype(np.float32)


class SummaryDataset(base.RepresentativeDataset):
    def sample(self, teacher, step, factual=False, paired=False):
        batch = super().sample(teacher, step, factual, paired)
        begin = max(int(self.starts[step]), step-self.context_length+1)
        length = step-begin+1
        batch['budgets'] = torch.zeros(self.context_length, 1)
        batch['budgets'][-length:, 0] = torch.as_tensor(
            (self.costs[teacher][begin:step+1]-self.cost_mean)/self.cost_std)
        return batch


class Policy(base.Policy):
    def forward(self, batch):
        if self.spec['budget']:
            # No true preference lambda enters this baseline, including FiLM.
            batch = dict(batch, lambdas=batch['budgets'])
        return super().forward(batch)


def prepare(s, root=study.OUTPUT, original=None):
    root = Path(root)
    if original is None:
        parent = study.validate_parent(s)
        original = base.prepare(parent['settings'], root/'original')
        expected = data.read_json(Path(s['parent'])/'audits/data.json')['signature']
        if original['signature'] != expected:
            raise ValueError('Reconstructed market/teacher data differ from completed V27.')
    old = original['dataset']; b = original['bundle']
    settings = deepcopy(old.settings)
    settings.update(epochs=s['real_epochs'], batches=s['real_batches'], batch_size=s['real_batch_size'],
        validation_samples=s['validation_samples'], train_log_samples=s['validation_samples'],
        validation_every=s['validation_every'], checkpoint_batches=s['checkpoint_batches'],
        validation_monitor_every=0, seeds=s['seeds'], bootstrap_resamples=s['bootstrap_resamples'])
    summary = causal_summaries(b)
    states = np.column_stack([old.states, np.repeat(summary, old.action_dim, axis=1)])
    d = SummaryDataset(b, original['teachers'], states, original['codec'], old.starts, old.ends,
                       settings, old.options)
    d.costs = [data.segmented_sum(risk_cost(t['actions'], b, np.arange(len(states))),
                                 old.starts, old.ends) for t in original['teachers']]
    values = np.concatenate([v[:d.fit_stop] for v in d.costs])
    d.cost_mean, d.cost_std = float(values.mean()), max(float(values.std()), 1e-8)
    p = dict(original, dataset=d, settings=settings)
    p['signature'] = data.digest([original['signature'], settings,
                                 data.array_digest(states, *d.costs), d.cost_mean, d.cost_std])
    base.csv(root/'audits/task_dependencies.csv', pd.DataFrame([
        dict(quantity=name, action_dependent=dependent, policy_input=observed, explanation=reason)
        for name, dependent, observed, reason in [
            ('market_features', False, True, 'Historical market path is exogenous.'),
            ('next_daily_reward', True, False, 'Observed only after action; w dot next returns.'),
            ('wealth', True, False, 'Reported in metrics, not a state/constraint in this task.'),
            ('remaining_raw_RTG', True, True, 'Requested budget minus realized returns.'),
            ('holdings_or_trade_cost', False, False, 'No inventory constraint or trading friction.'),
            ('remaining_forecast_variance_budget', True, True, 'New budget model only; no hard risk guarantee.')]]))
    data.write_json(root/'audits/real_data.json', dict(signature=p['signature'],
        original_signature=original['signature'], original_state_dim=old.state_dim,
        new_state_dim=d.state_dim, teachers=len(d.trajectories), assets=d.action_dim,
        cost_mean=d.cost_mean, cost_std=d.cost_std,
        cost='Sum of DAILY forecast variances; not annual volatility; no risk guarantee',
        features='20/60-day market mean and volatility, as of the current close',
        constraint_gap='Teachers have a stock cap; softmax students do not enforce it. No exact constrained-optimizer superiority claim.',
        selection='Unweighted fixed factual validation MSE; no development selection'))
    return original, p


def train(prepared, s, root=study.OUTPUT):
    root = Path(root); d = prepared['dataset']; settings = prepared['settings']
    manifest = data.read_json(root/'protocol.json')['signature']
    for spec in study.real_plan():
        for seed in s['seeds']:
            base.set_seed(seed); model = Policy(spec, prepared, settings)
            signature = data.digest([manifest, spec, seed, prepared['signature']])

            def train_step(policy, update):
                batch = d.batch(d.training_pairs(seed, update, settings['batch_size']))
                batch['states'] += settings['state_noise']*torch.randn_like(batch['states'])*batch['attention_mask'].unsqueeze(-1)
                return base.loss(policy, batch, prepared)['objective']

            def observe(policy):
                with torch.no_grad():
                    a = base.evaluate_loss(policy, prepared, settings, False)
                    z = base.evaluate_loss(policy, prepared, settings, True)
                return dict(train_loss=a['objective'], val_loss=z['objective'])

            study.fit(model, root/'historical'/spec['id']/f'seed_{seed}', signature,
                train_step, observe, settings['epochs']*settings['batches'],
                settings['validation_every']*settings['batches'], settings['checkpoint_batches'], seed)
            del model; gc.collect()
    return study.status(root)


def budget_target(p, horizon, quantile):
    values = cost_pool(p, horizon)
    return float(np.quantile(values, quantile)) if len(values) else np.nan


def cost_pool(p, horizon):
    d = p['dataset']; ix = np.flatnonzero(d.codec.horizons[:d.fit_stop] == horizon)
    cache = p.setdefault('_v29_cost_pool', {})
    if horizon not in cache:
        cache[horizon] = np.concatenate([c[ix] for c in d.costs])
    return cache[horizon]


def scenarios(spec, settings):
    controls = [.1, .5, .9] if spec['budget'] else settings['lambda_grid']
    goals = [.1, .5, .9] if spec['use_rtg'] else [.5]
    return [dict(scenario=i, lambda_value=1. if spec['budget'] else c,
                 budget_quantile=c if spec['budget'] else np.nan,
                 goal_fraction=q, request_type='common')
            for i, (c, q) in enumerate((c, q) for c in controls for q in goals)]


@torch.no_grad()
def rollout(model, p, settings, scenario, period, path, checkpoint_every=63):
    """One inference request, checkpointed within the chronological rollout."""
    path = Path(path); meta_path = path.with_suffix('.json')
    d = p['dataset']; b = p['bundle']; ix = ev.period_steps(p, settings, period); n = len(ix)
    signature = data.digest([base.legacy.state_hash(model.state_dict()), p['signature'], scenario, period])
    weights = np.zeros((n, d.action_dim), np.float32)
    rewards = np.zeros(n); goals = np.zeros(n); budgets = np.zeros(n); costs = np.zeros(n)
    support = np.zeros(n, bool); budget_support = np.zeros(n, bool)
    episodes = []; t0 = 0; begin_episode = 0
    remaining = remaining_cost = requested = requested_cost = 0.
    if meta_path.exists():
        meta = data.read_json(meta_path)
        if meta['signature'] != signature: raise ValueError(f'Stale rollout: {path}')
        with np.load(path, allow_pickle=False) as a:
            weights, rewards, goals, budgets, costs, support = [a[k] for k in
                ['weights', 'returns', 'goals', 'budgets', 'costs', 'support']]
            budget_support = a['budget_support']
        t0 = meta['next_step']; begin_episode = meta['begin_episode']
        remaining, remaining_cost = meta['remaining'], meta['remaining_cost']
        requested, requested_cost = meta['requested'], meta['requested_cost']
        episodes = meta['episodes']

    def save(next_step):
        ev.save_arrays(path, weights=weights, returns=rewards, goals=goals, budgets=budgets,
                       costs=costs, support=support, budget_support=budget_support, indices=ix)
        data.write_json(meta_path, dict(signature=signature, next_step=next_step,
            begin_episode=begin_episode, remaining=remaining, remaining_cost=remaining_cost,
            requested=requested, requested_cost=requested_cost, episodes=episodes,
            completed=next_step == n))

    model.eval()
    for t in range(t0, n):
        step = ix[t]
        if t == 0 or d.starts[step] != d.starts[ix[t-1]]:
            begin_episode = t
            requested = ev.target(p, scenario, d.codec.horizons[step], settings)
            requested_cost = budget_target(p, d.codec.horizons[step], scenario['budget_quantile']) if model.spec['budget'] else 0.
            if not np.isfinite(requested+requested_cost): raise ValueError('Unsupported episode request.')
            remaining, remaining_cost = requested, requested_cost
        goals[t], budgets[t] = remaining, remaining_cost
        begin = max(begin_episode, t-d.context_length+1)
        batch = ev.old.model_batch(p, ix[begin:t+1], goals[None, begin:t+1], [scenario['lambda_value']])
        batch['budgets'] = torch.as_tensor(((budgets[None, begin:t+1, None]-d.cost_mean)/d.cost_std).astype(np.float32))
        w = model(batch)[0, -1].numpy()
        if not np.isfinite(w).all() or abs(w.sum()-1) > 1e-5 or w.min() < -1e-7:
            raise FloatingPointError('Invalid portfolio.')
        if np.max(np.abs(w*(1-b['tradable_mask'][step]))) > 1e-7:
            raise FloatingPointError('Nontradable allocation.')
        weights[t] = w; rewards[t] = w@b['forward_returns'][step]
        costs[t] = risk_cost(w[None], b, np.array([step]))[0]
        h = d.codec.horizons[step]
        if model.spec['budget']:
            pool = np.concatenate([ev.pool(p, lam, h) for lam in d.by_lambda])
            support[t] = len(pool) > 0 and pool.min() <= remaining <= pool.max()
            c = cost_pool(p, h)
            budget_support[t] = len(c) > 0 and c.min() <= remaining_cost <= c.max()
        else:
            support[t] = ev.supported(p, scenario['lambda_value'], h, remaining)
        remaining -= rewards[t]; remaining_cost -= costs[t]
        if t == n-1 or d.starts[ix[t+1]] != d.starts[step]:
            horizon = t-begin_episode+1
            episodes.append(dict(start=int(ix[begin_episode]), sessions=horizon,
                nominal=horizon == settings['horizon'], requested=requested,
                achieved=float(rewards[begin_episode:t+1].sum()), budget=requested_cost,
                achieved_cost=float(costs[begin_episode:t+1].sum()),
                budget_exceeded=bool(model.spec['budget'] and remaining_cost < -1e-10)))
        if (t+1) % checkpoint_every == 0 or t == n-1: save(t+1)
    return dict(weights=weights, returns=rewards, costs=costs, indices=ix,
                support=support, budget_support=budget_support, episodes=pd.DataFrame(episodes))


def evaluate(p, s, root=study.OUTPUT):
    root = Path(root); settings = p['settings']; rows = []
    manifest = data.read_json(root/'protocol.json')['signature']
    for spec in study.real_plan():
        for seed in s['seeds']:
            directory = root/'historical'/spec['id']/f'seed_{seed}'
            checkpoint = base.m._load_training_checkpoint(directory/'checkpoint.pt', torch.device('cpu'))
            if checkpoint['signature'] != data.digest([manifest, spec, seed, p['signature']]) or not checkpoint['completed']:
                raise ValueError(f'Incomplete or incompatible fit: {directory}')
            model = Policy(spec, p, settings); model.load_state_dict(checkpoint['best_state']); model.eval()
            for period in ['validation', 'development']:
                steps = ev.period_steps(p, settings, period)
                for scenario in scenarios(spec, settings):
                    if not ev.requests_available(p, settings, scenario, steps):
                        rows.append(dict(model=spec['id'], seed=seed, period=period, **scenario,
                                         available=False, reason='No common training-supported return request'))
                        continue
                    path = directory/period/f'request_{scenario["scenario"]:03d}.npz'
                    print(f'EVALUATE/REUSE {spec["id"]} {seed} {period} request {scenario["scenario"]}', flush=True)
                    out = rollout(model, p, settings, scenario, period, path)
                    ep = out['episodes']; complete = ep[ep.nominal]
                    rows.append(dict(model=spec['id'], seed=seed, period=period, **scenario,
                        available=True, path=str(path.relative_to(root)), **ev.old.performance(out['returns']),
                        avg_effective_assets=float(np.mean(1/np.sum(out['weights']**2, axis=-1))),
                        support_fraction=float(out['support'].mean()),
                        budget_support_fraction=float(out['budget_support'].mean()) if spec['budget'] else np.nan,
                        complete_episodes=len(complete),
                        goal_rmse=float(np.sqrt(np.mean((complete.achieved-complete.requested)**2))) if len(complete) else np.nan,
                        cost_violation_rate=float(ep.budget_exceeded.mean()) if spec['budget'] else np.nan,
                        cost_label='cumulative daily forecast variance'))
                    base.csv(root/'historical_metrics.csv', pd.DataFrame(rows))
            del model; gc.collect()
    frame = pd.DataFrame(rows); base.csv(root/'historical_metrics.csv', frame)
    compare(frame, s, root)
    state_effects(frame, s, root)
    return frame


def state_effects(frame, s, root):
    rows = []
    for new, old in [('R_lambda_state', 'B_lambda_only'), ('R_joint_state', 'C_joint'),
                     ('R_joint_mlp_state', 'F_joint_mlp')]:
        for seed in s['seeds']:
            for period in ['validation', 'development']:
                path = Path(s['parent'])/'runs'/old/f'seed_{seed}'/f'{period}_selected'/'metrics.csv'
                if not path.exists():
                    continue  # Synthetic fixtures have no historical checkpoint artifacts.
                reference = pd.read_csv(path)
                reference = reference[(reference.request_type == 'common') & reference.available]
                current = frame[(frame.model == new) & (frame.seed == seed) &
                                (frame.period == period) & frame.available]
                paired = current.merge(reference, on=['lambda_value', 'goal_fraction'], suffixes=('_new', '_old'))
                for row in paired.to_dict('records'):
                    rows.append(dict(model=new, baseline=old, seed=seed, period=period,
                        lambda_value=row['lambda_value'], goal_fraction=row['goal_fraction'],
                        **{k+'_change': row[k+'_new']-row[k+'_old'] for k in
                           ['annualized_return', 'annualized_volatility', 'goal_rmse']}))
    base.csv(Path(root)/'state_summary_effects.csv', pd.DataFrame(rows, columns=[
        'model', 'baseline', 'seed', 'period', 'lambda_value', 'goal_fraction',
        'annualized_return_change', 'annualized_volatility_change', 'goal_rmse_change']))


@lru_cache(maxsize=4)
def parent_archive(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in ['weights', 'returns', 'indices']}


def read_parent_path(parent, model, seed, period, scenario):
    directory = Path(parent)/'runs'/model/f'seed_{seed}'/f'{period}_selected'
    index = pd.read_csv(directory/'paths_index.csv')
    row = index[index.scenario == scenario].iloc[0]
    a = parent_archive(str(Path(parent)/row.path))
    return dict(weights=a['weights'][int(row.row)], returns=a['returns'][int(row.row)], indices=a['indices'])


def substitution(s, root=study.OUTPUT):
    """Discrete effective-lambda mapping fitted on validation allocations only."""
    root = Path(root); out = root/'diagnostics/substitution.csv'
    if out.exists(): return pd.read_csv(out)
    parent = Path(s['parent']); rows = []
    for seed in s['seeds']:
        def index(model, period):
            f = pd.read_csv(parent/'runs'/model/f'seed_{seed}'/f'{period}_selected/paths_index.csv')
            return f[f.request_type == 'common']
        candidates = index('B_lambda_only', 'validation')
        candidates = candidates[np.isclose(candidates.goal_fraction, .5)]
        for control in ['B_lambda_only', 'C_joint']:
            options = candidates if control == 'B_lambda_only' else index(control, 'validation')
            options = options[np.isclose(options.goal_fraction, .5)]
            cache = {int(row.scenario): read_parent_path(parent, control, seed, 'validation', int(row.scenario))
                     for row in options.itertuples()}
            for row in index('C_joint', 'validation').itertuples():
                target = read_parent_path(parent, 'C_joint', seed, 'validation', int(row.scenario))
                distances = {key: float(np.abs(target['weights']-a['weights']).sum(-1).mean())
                             for key, a in cache.items()}
                chosen = min(distances, key=distances.get)
                candidate = options[options.scenario == chosen].iloc[0]
                for period in ['validation', 'development']:
                    a = read_parent_path(parent, control, seed, period, chosen)
                    z = read_parent_path(parent, 'C_joint', seed, period, int(row.scenario))
                    if not np.array_equal(a['indices'], z['indices']): raise ValueError('Dates differ.')
                    rows.append(dict(seed=seed, control=control, period=period,
                        lambda_value=row.lambda_value, goal_fraction=row.goal_fraction,
                        effective_lambda=candidate.lambda_value, selected_on='validation action L1 only',
                        action_l1=float(np.abs(a['weights']-z['weights']).sum(-1).mean()),
                        **ev.paired_bootstrap(a['returns'], z['returns'], s, 63, seed)))
    frame = pd.DataFrame(rows); base.csv(out, frame); return frame


def teacher_gap(original, s, root=study.OUTPUT):
    path = Path(root)/'diagnostics/teacher_gap.csv'
    if path.exists(): return pd.read_csv(path)
    d = original['dataset']; b = original['bundle']; rows = []
    for lam, members in d.by_lambda.items():
        r = np.stack([d.trajectories[i]['rewards'] for i in members])
        # All rows can use only completed prior observations, including during deployment.
        score = pd.DataFrame(r.T).shift(1).rolling(252, min_periods=63).mean().fillna(0).to_numpy().T
        chooser = score.argmax(0)
        mean_w = np.mean([d.trajectories[i]['actions'] for i in members], axis=0)
        validation = ev.period_steps(original, d.settings, 'validation')
        best = int(np.argmax(r[:, validation].mean(-1)))
        strategies = dict(causal_trailing_selector=r[chooser, np.arange(r.shape[1])],
            validation_selected_teacher=r[best], mean_teacher_portfolio=np.sum(mean_w*b['forward_returns'], -1),
            hindsight_daily_oracle=r.max(0))
        for period in ['validation', 'development']:
            ix = ev.period_steps(original, d.settings, period)
            for name, returns in strategies.items():
                rows.append(dict(lambda_value=lam, period=period, method=name,
                    deployable=name != 'hindsight_daily_oracle', **ev.old.performance(returns[ix])))
            rows.append(dict(lambda_value=lam, period=period, method='teacher_disagreement', deployable=False,
                action_l1=float(np.mean([np.abs(d.trajectories[i]['actions'][ix]-mean_w[ix]).sum(-1).mean()
                                         for i in members]))))
    # Student rows are descriptive references, not development-selected teacher winners.
    for seed in s['seeds']:
        for period in ['validation', 'development']:
            reference = Path(s['parent'])/'runs/C_joint'/f'seed_{seed}'/f'{period}_selected/metrics.csv'
            if reference.exists():
                f = pd.read_csv(reference)
                for r in f[(f.request_type == 'common') & np.isclose(f.goal_fraction, .5) & f.available].to_dict('records'):
                    rows.append(dict(lambda_value=r['lambda_value'], period=period,
                        method='original_joint_student', seed=seed, deployable=True,
                        **{k:r[k] for k in ['annualized_return', 'annualized_volatility', 'max_drawdown']}))
    frame = pd.DataFrame(rows); base.csv(path, frame); return frame


def compare(frame, s, root):
    """Earlier-data selected risk ceilings; no ex-post volatility rescaling."""
    frame = frame[frame.available].copy(); rows = []; choices = []
    # Supported ceilings learned once from the lambda-only VALIDATION curve.
    ref = frame[(frame.period == 'validation') & (frame.model == 'R_lambda_state')]
    ceilings = np.quantile(ref.annualized_volatility, [.25, .5, .75])
    for ceiling in ceilings:
        for model, part in frame.groupby('model'):
            val = part[part.period == 'validation'].groupby('scenario').agg(
                ret=('annualized_return', 'mean'), vol=('annualized_volatility', 'mean'))
            feasible = val[val.vol <= ceiling].sort_values('ret', ascending=False)
            if feasible.empty:
                choices.append(dict(model=model, ceiling=ceiling, feasible=False)); continue
            scenario = int(feasible.index[0])
            choices.append(dict(model=model, ceiling=ceiling, scenario=scenario, feasible=True))
        selected = [r for r in choices if r['ceiling'] == ceiling and r['feasible']]
        for seed in s['seeds']:
            pairs = {}
            for choice in selected:
                hit = frame[(frame.model == choice['model']) & (frame.seed == seed) &
                            (frame.period == 'development') & (frame.scenario == choice['scenario'])]
                if len(hit): pairs[choice['model']] = hit.iloc[0]
            if 'R_lambda_state' not in pairs: continue
            for model, row in pairs.items():
                if model == 'R_lambda_state': continue
                with np.load(Path(root)/pairs['R_lambda_state'].path) as a, np.load(Path(root)/row.path) as b:
                    rows.append(dict(model=model, seed=seed, ceiling=ceiling,
                        realized_risk_exceeded=bool(row.annualized_volatility > ceiling),
                        **ev.paired_bootstrap(a['returns'], b['returns'], s, 63, seed)))
    base.csv(Path(root)/'historical_choices.csv', pd.DataFrame(choices))
    base.csv(Path(root)/'historical_comparisons.csv', pd.DataFrame(rows, columns=[
        'model', 'seed', 'ceiling', 'realized_risk_exceeded', 'block',
        'return_difference', 'return_low', 'return_high', 'volatility_difference',
        'volatility_low', 'volatility_high', 'drawdown_difference', 'drawdown_low', 'drawdown_high']))


def plots(root=study.OUTPUT):
    import matplotlib.pyplot as plt
    root = Path(root); directory = root/'plots'; directory.mkdir(exist_ok=True)
    figures = []
    if (root/'historical_metrics.csv').exists():
        f = pd.read_csv(root/'historical_metrics.csv')
        f = f[f.available & (f.period == 'development')]
        fig, axes = plt.subplots(1, 4, figsize=(20, 4))
        for name, part in f.groupby('model'):
            if name == 'R_budget_state': continue
            part = part[np.isclose(part.goal_fraction, .5)]
            for ax, metric in zip(axes, ['annualized_return', 'annualized_volatility', 'max_drawdown', 'avg_effective_assets']):
                grouped = part.groupby('lambda_value')[metric]
                means, std = grouped.mean(), grouped.std().fillna(0)
                scale = 1 if metric == 'avg_effective_assets' else 100
                ax.plot(means.index, means*scale, 'o-', label=name)
                ax.fill_between(means.index, (means-std)*scale, (means+std)*scale, alpha=.12)
                ax.set(xscale='log', xlabel='Lambda', title=metric)
        axes[0].legend(fontsize=7); fig.suptitle('2022-2024: middle RTG, mean +/- seed SD (not confidence intervals)')
        fig.tight_layout(); fig.savefig(directory/'real_lambda_four_panel.png', dpi=150); figures.append(fig)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for name, part in f.groupby('model'):
            part = part[np.isclose(part.goal_fraction, .5)]
            axis = 'budget_quantile' if name == 'R_budget_state' else 'lambda_value'
            mean = part.groupby(axis).mean(numeric_only=True)
            axes[0].plot(mean.annualized_volatility*100, mean.annualized_return*100, 'o-', label=name)
            if name == 'R_budget_state':
                axes[1].plot(mean.index, mean.cost_violation_rate, 'o-', label='forecast-variance budget')
        axes[0].set(xlabel='Annual volatility (%)', ylabel='Annual return (%)', title='Control interfaces')
        axes[0].legend(fontsize=7)
        axes[1].set(xlabel='Training budget quantile', ylabel='Episode violation fraction', title='Not a realized-volatility guarantee')
        fig.tight_layout(); fig.savefig(directory/'real_frontier_budget.png', dpi=150); figures.append(fig)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        part = f[f.model == 'R_joint_state']
        for ax, metric in zip(axes, ['annualized_return', 'annualized_volatility']):
            table = part.pivot_table(index='lambda_value', columns='goal_fraction', values=metric)*100
            im = ax.imshow(table, aspect='auto', origin='lower')
            ax.set_xticks(range(len(table.columns)), table.columns)
            ax.set_yticks(range(len(table.index)), table.index)
            ax.set(xlabel='RTG fraction', ylabel='Lambda', title=metric+' (%)')
            fig.colorbar(im, ax=ax)
        fig.tight_layout(); fig.savefig(directory/'real_joint_grid.png', dpi=150); figures.append(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, spec in zip(axes.flat, study.real_plan()):
        for path in sorted((root/'historical'/spec['id']).glob('seed_*/history.csv')):
            h = pd.read_csv(path)
            line, = ax.plot(h.updates, h.train_loss, label=path.parent.name+' train')
            ax.plot(h.updates, h.val_loss, '--', color=line.get_color(), label=path.parent.name+' validation')
        ax.set(xlabel='Optimizer updates', ylabel='Fixed MSE', title=spec['id'])
        if ax.lines: ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(directory/'real_validation.png', dpi=150); figures.append(fig)
    return figures
