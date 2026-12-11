"""Benefit gates, paired comparisons and compact outputs. No test-set tuning."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from runtime import atomic_json, complete, digest, lock, mark_complete, read, sha


class NeighborSupport:
    """Fit once, then check local realized-label coverage, not expected feasibility."""
    def __init__(self, training_x, settings):
        self.x = np.asarray(training_x)
        self.quantiles = settings['support_quantiles']
        self.k = min(settings['neighbor_count'], len(self.x)-1)
        self.last_key = None
        if self.k < 1:
            return
        self.scale = np.maximum(self.x.std(0), 1e-4)
        distance = np.sqrt(np.mean(((self.x[:, None]-self.x[None, :])/self.scale)**2, -1))
        np.fill_diagonal(distance, np.inf)
        self.cutoff = np.quantile(np.sort(distance, axis=1)[:, self.k-1], .95)

    def contains(self, labels, x, goal):
        if self.k < 1:
            return False
        key = tuple(x)
        if key != self.last_key:
            distance = np.sqrt(np.mean(((self.x-x)/self.scale)**2, -1))
            self.nearest = np.argsort(distance)[:self.k]
            self.inside = distance[self.nearest[-1]] <= self.cutoff
            self.last_key = key
        low, high = np.quantile(np.asarray(labels)[self.nearest].reshape(-1), self.quantiles)
        return bool(self.inside and low <= goal <= high)


def support_from_neighbors(training_x, labels, x, goal, settings):
    return NeighborSupport(training_x, settings).contains(labels, x, goal)


def save_evaluation(destination, records, arrays):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(destination/'records.json', records)
    temporary = destination/'paths.tmp'
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, returns=np.stack([x[0] for x in arrays]),
                            risks=np.stack([x[1] for x in arrays]), weights=np.stack([x[2] for x in arrays]))
    temporary.replace(destination/'paths.npz')


def write_shard(destination, name, records, arrays):
    folder = Path(destination)/'shards'/name
    save_evaluation(folder, records, arrays)
    mark_complete(folder, 'immutable_campaign_task_shard', [folder/'records.json', folder/'paths.npz'])


def load_shard(destination, name):
    folder = Path(destination)/'shards'/name
    if not complete(folder):
        return None
    records = read(folder/'records.json')
    with np.load(folder/'paths.npz', allow_pickle=False) as data:
        arrays = list(zip(data['returns'], data['risks'], data['weights']))
    return records, arrays


def gate_design(frame):
    x = np.stack(frame.x)
    lam = np.log10(frame.lambda_value.to_numpy())[:, None]/2
    goal = frame.requested.to_numpy()[:, None]
    return np.column_stack([x, lam, goal, x[:, :2]*lam, x[:, :2]*goal])


def grouped(frame, target):
    f = frame.copy()
    f['benefit'] = target
    # Independent futures reduce label noise; they are NOT additional observed histories.
    return f.groupby(['split', 'group', 'lambda_value', 'goal_fraction'], sort=False).agg(
        benefit=('benefit', 'mean'), requested=('requested', 'first'), supported=('supported', 'first'),
        x=('x', 'first')).reset_index()


def fit_gate(frame, gap, config):
    means = grouped(frame, gap)
    fit = means[means.split == 'gate_fit']
    tune = means[means.split == 'gate_tune']
    if fit.group.nunique() < config['gate']['minimum_fit_groups'] or tune.empty:
        raise ValueError('Too few independent histories to train/tune a gate; do not count grid points as histories.')
    best = None
    for penalty in config['gate']['ridge_penalties']:
        model = make_pipeline(StandardScaler(), Ridge(alpha=penalty))
        model.fit(gate_design(fit), fit.benefit)
        predictions = model.predict(gate_design(tune))
        for threshold in config['gate']['benefit_thresholds']:
            choose = (predictions > threshold) & tune.supported.to_numpy(bool)
            # Every history has equal weight; all settings are selected before evaluation.
            score = float((tune.assign(delta=choose*tune.benefit).groupby('group').delta.mean()).mean())
            if best is None or score > best[0]:
                best = (score, model, threshold, penalty, float(choose.mean()))
    score, model, threshold, penalty, activation = best
    enabled = score > 0
    prediction = model.predict(gate_design(frame))
    choices = enabled & (prediction > threshold) & frame.supported.to_numpy(bool)
    # Fit a rule threshold from gate-fit features, not evaluation outcomes.
    fit_vol = np.stack(fit.x)[:, 1]
    information = dict(ridge_penalty=penalty, benefit_threshold=threshold, tune_incremental_utility=score,
        enabled=enabled, tune_activation=activation if enabled else 0.,
        fit_histories=int(fit.group.nunique()), tune_histories=int(tune.group.nunique()),
        features=['20-day return', '20-day volatility', 'long return', 'long volatility', 'breadth',
                  'log lambda', 'request', 'return/volatility interactions with lambda/request'],
        scaler_mean=model[0].mean_.tolist(), scaler_scale=model[0].scale_.tolist(),
        ridge_coefficients=model[1].coef_.tolist(), ridge_intercept=float(model[1].intercept_),
        rule_volatility_threshold=float(np.quantile(fit_vol, .75)),
        selection='Mean paired utility improvement on gate-tune histories; all-negative selection disables gate.')
    return choices, prediction, information


def performance(r, w):
    r = np.asarray(r).reshape(-1)
    wealth = np.r_[1., np.cumprod(1+r)]
    drawdown = wealth/np.maximum.accumulate(wealth)-1
    vol = r.std()*np.sqrt(252)
    return dict(annual_return=float(wealth[-1]**(252/len(r))-1), volatility=float(vol),
        sharpe=float(r.mean()*252/vol) if vol > 0 else 0., max_drawdown=float(drawdown.min()),
        effective_assets=float(np.mean(1/(w*w).sum(-1))),
        turnover=float(np.abs(np.diff(w.reshape(-1, w.shape[-1]), axis=0)).sum(-1).mean()/2)
            if w.size > w.shape[-1] else 0.)


def paired_interval(values, resamples, seed):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(resamples, len(values)))].mean(-1)
    return dict(mean=float(values.mean()), low=float(np.quantile(means, .025)), high=float(np.quantile(means, .975)))


def analyze_pair(config, root, domain, architecture, seed, signature):
    root = Path(root)
    inputs = [root/'evaluations'/f'{domain}_{architecture}_{control}_s{seed}' for control in ['lambda', 'joint']]
    if not all(complete(path) for path in inputs):
        return None
    if any(read(path/'complete.json')['campaign_signature'] != signature for path in inputs):
        raise ValueError('Mismatched evaluation campaign.')
    destination = root/'analysis'/f'{domain}_{architecture}_s{seed}'
    pair_sig = digest([signature, [sha(p/'complete.json') for p in inputs]])
    with lock(destination/'run.lock'):
        if complete(destination, pair_sig):
            return destination
        frames = [pd.DataFrame(read(p/'records.json')) for p in inputs]
        if frames[0].to_json() != frames[1].to_json():
            raise ValueError('Policies were not evaluated on exactly the same histories, goals and future branches.')
        f = frames[0]
        a, b = [dict(np.load(p/'paths.npz', allow_pickle=False)) for p in inputs]
        utility = lambda x: x['returns'].sum(-1)-config['risk_multiplier']*f.lambda_value.to_numpy()*x['risks'].sum(-1)
        base_u, joint_u = utility(a), utility(b)
        gap = joint_u-base_u
        learned, predictions, info = fit_gate(f, gap, config)
        atomic_json(destination/'gate.json', info)
        choices = dict(lambda_only=np.zeros(len(f), bool), always_joint=np.ones(len(f), bool), learned_gate=learned)
        x = np.stack(f.x)
        choices['fixed_regime_rule'] = (x[:, 0] < 0) & (x[:, 1] > info['rule_volatility_threshold']) & f.supported.to_numpy(bool)
        unique = list(dict.fromkeys(f.group))
        rng = np.random.default_rng([seed, 300])
        coin = dict(zip(unique, rng.random(len(unique))))
        choices['fixed_half_episode_gate'] = np.array([coin[g] < .5 for g in f.group])
        # Matching rate is determined on gate-tune, not retrospectively adjusted to test success.
        for repeat in range(config['gate']['random_gate_repetitions']):
            coin = dict(zip(unique, rng.random(len(unique))))
            choices[f'random_gate_{repeat:02}'] = np.array([coin[g] < info['tune_activation'] for g in f.group])
        means = grouped(f, gap)
        lookup = dict(zip(zip(means.split, means.group, means.lambda_value, means.goal_fraction), means.benefit > 0))
        choices['oracle_diagnostic_only'] = np.array([lookup[k] for k in zip(f.split, f.group, f.lambda_value, f.goal_fraction)])
        f['predicted_benefit'] = predictions
        f['realized_utility_gap'] = gap
        f['joint_return_gain'] = b['returns'].sum(-1)-a['returns'].sum(-1)
        f['joint_risk_change'] = b['risks'].sum(-1)-a['risks'].sum(-1)
        f['learned_gate'] = learned
        f.to_json(destination/'decisions.json', orient='records', indent=2)
        metrics, comparisons = [], []
        for name, choose in choices.items():
            r = np.where(choose[:, None], b['returns'], a['returns'])
            risk = np.where(choose[:, None], b['risks'], a['risks'])
            w = np.where(choose[:, None, None], b['weights'], a['weights'])
            for (split, lam, goal), ix in f.groupby(['split', 'lambda_value', 'goal_fraction'], sort=False).groups.items():
                ix = np.asarray(ix)
                # Simulation branches are alternative worlds, never concatenate them into one backtest.
                if domain == 'simulation':
                    per_path = [performance(r[i], w[i]) for i in ix]
                    scores = {key: float(np.mean([v[key] for v in per_path])) for key in per_path[0]}
                else:
                    scores = performance(r[ix], w[ix])
                requested = f.requested.to_numpy()[ix]
                achieved = r[ix].sum(-1)
                metrics.append(dict(controller=name, split=split, lambda_value=lam, goal_fraction=goal,
                    seed=seed, architecture=architecture, domain=domain, **scores,
                    requested=float(requested.mean()), achieved=float(achieved.mean()),
                    goal_rmse=float(np.sqrt(np.mean((achieved-requested)**2))),
                    utility=float((r[ix].sum(-1)-config['risk_multiplier']*lam*risk[ix].sum(-1)).mean()),
                    activation=float(choose[ix].mean()), support_fraction=float(f.supported.iloc[ix].mean()),
                    independent_histories=int(f.group.iloc[ix].nunique()), paths=len(ix)))
            for split in ['gate_tune', 'evaluation']:
                selected = f.split == split
                diffs = f.loc[selected, ['group']].assign(delta=choose[selected]*gap[selected]).groupby('group').delta.mean()
                interval = paired_interval(diffs, config['gate']['bootstrap_resamples'], seed)
                comparisons.append(dict(controller=name, split=split, domain=domain, architecture=architecture,
                                        seed=seed, histories=len(diffs), **interval))
        pd.DataFrame(metrics).to_csv(destination/'metrics.csv', index=False)
        pd.DataFrame(comparisons).to_csv(destination/'paired_utility.csv', index=False)
        # Expected repeat-future benefit uses only a first half of branches to classify,
        # and the second half to assess it; avoid same-noise "oracle" optimism.
        f['half'] = (f.fork % 2).astype(int)
        conditional = f.groupby(['split', 'group', 'lambda_value', 'goal_fraction', 'half']).agg(
            utility_gap=('realized_utility_gap', 'mean'), return_gain=('joint_return_gain', 'mean'),
            risk_change=('joint_risk_change', 'mean'), predicted=('predicted_benefit', 'first'),
            learned=('learned_gate', 'first')).reset_index()
        conditional.to_csv(destination/'conditional_benefit.csv', index=False)
        if domain == 'simulation':
            cross = conditional.pivot(index=['split', 'group', 'lambda_value', 'goal_fraction'],
                                      columns='half', values='utility_gap').reset_index()
            cross = cross.rename(columns={0: 'discovery_half_benefit', 1: 'independent_half_benefit'})
            cross['discovery_positive'] = cross.discovery_half_benefit > 0
            cross.to_csv(destination/'independent_futures.csv', index=False)
        # Report local numerical control sensitivity without claiming causality or rank from correlation alone.
        control_rows = []
        mf = pd.DataFrame(metrics)
        for (name, split, goal), frame in mf.groupby(['controller', 'split', 'goal_fraction']):
            ordered = frame.sort_values('lambda_value')
            log_lam = np.log(ordered.lambda_value.to_numpy())
            for metric in ['annual_return', 'volatility', 'max_drawdown', 'effective_assets']:
                values = ordered[metric].to_numpy()
                differences = np.diff(values)
                control_rows.append(dict(controller=name, split=split, goal_fraction=goal, metric=metric,
                    endpoint_change=float(values[-1]-values[0]),
                    mean_absolute_sensitivity=float(np.mean(np.abs(differences/np.diff(log_lam)))),
                    fraction_nonincreasing=float(np.mean(differences <= 1e-8))))
        pd.DataFrame(control_rows).to_csv(destination/'lambda_sensitivity.csv', index=False)
        comparisons_at_control = []
        for name, choose in choices.items():
            for (lam, goal), ix in f[f.split == 'evaluation'].groupby(['lambda_value', 'goal_fraction']).groups.items():
                selected = np.asarray(ix)
                grouped_gain = f.loc[selected, ['group']].assign(delta=choose[selected]*gap[selected]).groupby('group').delta.mean()
                comparisons_at_control.append(dict(controller=name, lambda_value=lam, goal_fraction=goal,
                    **paired_interval(grouped_gain, config['gate']['bootstrap_resamples'], seed)))
        pd.DataFrame(comparisons_at_control).to_csv(destination/'paired_by_control.csv', index=False)
        mark_complete(destination, pair_sig, [destination/n for n in ['gate.json', 'decisions.json',
            'metrics.csv', 'paired_utility.csv', 'conditional_benefit.csv', 'lambda_sensitivity.csv',
            'paired_by_control.csv']]+([destination/'independent_futures.csv'] if domain == 'simulation' else []))
    return destination


def report(config, root, signature):
    with lock(Path(root)/'report.lock'):
        return _report(config, root, signature)


def _report(config, root, signature):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(root)
    destinations = []
    missing = []
    for domain in ['historical', 'simulation']:
        for architecture in ['transformer', 'mlp']:
            for seed in config['seeds']:
                path = analyze_pair(config, root, domain, architecture, seed, signature)
                if path is not None:
                    destinations.append(path)
                else:
                    missing.append(f'{domain}_{architecture}_s{seed}')
    included = {str(p.relative_to(root)): sha(p/'complete.json') for p in destinations}
    version = digest(included)[:12]
    out = root/'reports'/version
    out.mkdir(parents=True, exist_ok=True)
    if complete(out, signature):
        print(f'Existing verified report: {out}', flush=True)
        return out
    atomic_json(out/'coverage.json', dict(included=included, missing=missing, complete=not missing))
    if not destinations:
        print('No completed matched policy pairs yet. No partial results treated as zero.')
        return out
    table = pd.concat([pd.read_csv(p/'metrics.csv') for p in destinations], ignore_index=True)
    paired = pd.concat([pd.read_csv(p/'paired_utility.csv') for p in destinations], ignore_index=True)
    table.to_csv(out/'metrics.csv', index=False)
    paired.to_csv(out/'paired_utility.csv', index=False)
    pd.concat([pd.read_csv(p/'lambda_sensitivity.csv').assign(pair=p.name) for p in destinations],
              ignore_index=True).to_csv(out/'lambda_sensitivity.csv', index=False)
    pd.concat([pd.read_csv(p/'paired_by_control.csv').assign(pair=p.name) for p in destinations],
              ignore_index=True).to_csv(out/'paired_by_control.csv', index=False)
    for domain in table.domain.unique():
        part = table[(table.domain == domain) & (table.split == 'evaluation') & (table.architecture == 'transformer')]
        if part.empty:
            continue
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for name in ['lambda_only', 'always_joint', 'learned_gate', 'fixed_regime_rule']:
            selected = part[(part.controller == name) & np.isclose(part.goal_fraction, .5)]
            means = selected.groupby('lambda_value').mean(numeric_only=True)
            std = selected.groupby('lambda_value').std(numeric_only=True).fillna(0)
            for ax, metric in zip(axes, ['annual_return', 'volatility', 'max_drawdown', 'effective_assets']):
                ax.plot(means.index, means[metric], 'o-', label=name)
                ax.fill_between(means.index, means[metric]-std[metric], means[metric]+std[metric], alpha=.12)
                ax.set(xscale='log', xlabel='lambda', title=metric)
        axes[0].legend(fontsize=7)
        fig.suptitle(f'{domain}: middle numerical request; bands = seed SD (not market confidence)')
        fig.tight_layout()
        fig.savefig(out/f'{domain}_lambda_curves.png', dpi=160)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for name in ['lambda_only', 'always_joint', 'learned_gate']:
            chosen = part[(part.controller == name) & np.isclose(part.lambda_value, 1)]
            mean = chosen.groupby('goal_fraction').mean(numeric_only=True)
            axes[0].plot(mean.requested, mean.achieved, 'o-', label=name)
            axes[1].plot(mean.requested, mean.volatility, 'o-', label=name)
        if len(mean):
            axes[0].plot(mean.requested, mean.requested, 'k--', label='perfect target attainment')
        axes[0].set(xlabel='original requested return sum', ylabel='achieved return sum', title='Request calibration (lambda=1)')
        axes[1].set(xlabel='original requested return sum', ylabel='volatility', title='Risk cost of changing request')
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out/f'{domain}_rtg_calibration.png', dpi=160)
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, name in zip(axes, ['lambda_only', 'always_joint', 'learned_gate']):
            selected = part[part.controller == name]
            pivot = selected.pivot_table(index='lambda_value', columns='goal_fraction', values='annual_return')
            im = ax.imshow(pivot, aspect='auto', origin='lower')
            ax.set(xticks=range(len(pivot.columns)), xticklabels=pivot.columns,
                   yticks=range(len(pivot.index)), yticklabels=pivot.index,
                   xlabel='numerical request fraction', ylabel='lambda', title=name)
            fig.colorbar(im, ax=ax, label='annualized return')
        fig.tight_layout()
        fig.savefig(out/f'{domain}_joint_grid.png', dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, domain in enumerate(['historical', 'simulation']):
        for column, architecture in enumerate(['transformer', 'mlp']):
            ax = axes[row, column]
            for task in __import__('runtime').tasks(config):
                if task['domain'] != domain or task['architecture'] != architecture:
                    continue
                folder = root/'fits'/task['id']
                if not complete(folder):
                    continue
                history = pd.DataFrame(read(folder/'history.json'))
                label = f'{task["control"]} seed {task["seed"]}'
                line, = ax.plot(history.epoch, history.validation_fixed_loss, label=label)
                ax.plot(history.epoch, history.train_fixed_loss, '--', color=line.get_color(), alpha=.6)
            ax.set(title=f'{domain} {architecture}', xlabel='epoch', ylabel='fixed loss')
            if ax.lines:
                ax.legend(fontsize=6)
    fig.suptitle('Completed fits: validation solid, training dashed; no test loss used for selection')
    fig.tight_layout()
    fig.savefig(out/'convergence.png', dpi=160)
    plt.close(fig)
    notes = [
        '# V30 Evidence Report',
        f'Included {len(destinations)} of {4*len(config["seeds"])} matched policy pairs.',
        'Missing pairs: '+(', '.join(missing) or 'none'),
        'No performance-based skipping: missing is incomplete, not negative or zero.',
        'Gate predicts utility benefit, not a guarantee of achieving a requested return.',
        'Support means local realized TRAIN-label coverage, not expected-return feasibility.',
        'Historical 2022-2024 has been inspected before; this is retrospective development evidence.',
        'Historical metrics cover complete non-overlapping goal episodes; short year-end fragments are excluded.',
        'Simulation risk uses known conditional variance; historical utility uses causal estimated variance.',
        'Bootstrap intervals resample starting histories within each seed, not individual grid points or futures.',
        'Oracle uses outcome information and is diagnostic only. Seeds share market paths.',
        'A useful gate must beat fixed/random gates and lambda-only without breaking lambda risk control.',
        'A gate is a two-policy controller, not yet a single DT with certified return/risk guarantees.'
    ]
    (out/'README.md').write_text('\n\n'.join(notes)+'\n')
    mark_complete(out, signature, [p for p in out.iterdir() if p.is_file() and p.name != 'complete.json'])
    atomic_json(root/'latest_report.json', {'directory': str(out.relative_to(root)), 'complete_pairs': len(destinations)})
    print(f'Report: {out}', flush=True)
    return out
