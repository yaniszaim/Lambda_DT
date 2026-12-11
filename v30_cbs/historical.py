"""Historical adapter: unchanged V27 policy/loss, earlier training cutoff for a later gate."""
from copy import deepcopy
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from runtime import ROOT, atomic_json, complete, lock, mark_complete, read, PauseRun

sys.path.insert(0, str(ROOT/'payload/legacy'))
import rtg_data_v26 as data
import lambda_rtg_v27 as base
import rtg_evaluation_v26 as inference
import joint_evaluation_v27 as grid


def settings(config):
    s = base.default_settings()
    s.update(config['historical'])
    s.update(development_start=config['historical']['gate_fit'][0],
             development_end=config['historical']['evaluation'][1],
             lambda_grid=config['lambda_grid'], goal_grid=config['goal_grid'],
             threads=config['runtime']['threads'])
    return s


def prepare(config, root, signature):
    out = Path(root)/'prepared/historical'
    with lock(out/'prepare.lock'):
        if complete(out, signature):
            print('Historical data already prepared and verified.', flush=True)
            return
        s = settings(config)
        c = data.configuration()
        inputs = ROOT/'payload/inputs'
        c['data'].update(asset_subset_size=s['assets'], asset_subset_selection_end_date=s['train_cutoff'])
        if read(ROOT/'payload/manifest.json')['input_mode'] == 'full_universe_cache':
            c['data']['processed_cache_dir'] = str(inputs/'data/processed/full_universe_masked')
            c['data']['save_processed_cache'] = False
        else:
            c['data'].update(membership_path=str(inputs/'MSP500LIST.csv'),
                membership_daily_path=str(inputs/'data/raw/wrds_sp500_daily_membership_long.csv'),
                processed_cache_dir=str(out/'market_cache'))
        b = data.load_market(c)
        teachers = data.teacher_bank(b, c, s, 'controlled', out)
        p = base.prepare(s, out, bundle=b, teachers=teachers)
        # Preserve the existing architecture, normalization and scaled-MSE training objective.
        temporary = out/'prepared.tmp'
        torch.save(p, temporary)
        temporary.replace(out/'prepared.pt')
        atomic_json(out/'settings.json', s)
        mark_complete(out, signature, [out/'prepared.pt', out/'settings.json'],
            teachers=len(teachers), assets=p['dataset'].action_dim,
            selection_cutoff=s['train_cutoff'])


def causal_features(bundle, steps):
    """Only returns observed at or before the action date; never forward returns."""
    mask = bundle['tradable_mask'][:, :-1]
    r = bundle['returns'][:, :-1]
    market = (r*mask).sum(-1)/np.maximum(mask.sum(-1), 1)
    rows = []
    for step in np.asarray(steps, int):
        recent = market[max(0, step-19):step+1]
        long = market[max(0, step-62):step+1]
        rows.append([recent.mean()*252, recent.std()*np.sqrt(252),
                     long.mean()*252, long.std()*np.sqrt(252),
                     float(((r[step] > 0)*mask[step]).sum()/max(mask[step].sum(), 1))])
    return np.asarray(rows, dtype=np.float64)


class Historical:
    def __init__(self, config, root, signature):
        self.config = config
        path = Path(root)/'prepared/historical'
        if not complete(path, signature):
            raise RuntimeError('Run prepare historical before training; preparation never happens implicitly.')
        # Only this project's own checksummed checkpoint, never an external pickle.
        self.p = torch.load(path/'prepared.pt', map_location='cpu', weights_only=False)
        self.settings = settings(config)
        self.d = self.p['dataset']

    def policy(self, task):
        spec = dict(id=task['id'], architecture=task['architecture'], use_lambda=True,
                    use_rtg=task['control'] == 'joint', corruption=None)
        return base.Policy(spec, self.p, self.settings)

    def batch(self, seed, update):
        pairs = self.d.training_pairs(seed, update, self.settings['batch_size'])
        return self.d.batch(pairs, factual=True)

    def validation_batches(self):
        pairs = self.d.evaluation_pairs(True, self.settings['validation_samples'])
        for i in range(0, len(pairs), self.settings['batch_size']):
            yield self.d.batch(pairs[i:i+self.settings['batch_size']], factual=True)

    def train_log_batches(self):
        pairs = self.d.evaluation_pairs(False, self.settings['validation_samples'])
        for i in range(0, len(pairs), self.settings['batch_size']):
            yield self.d.batch(pairs[i:i+self.settings['batch_size']], factual=True)

    def loss(self, policy, batch):
        return base.loss(policy, batch, self.p)['objective']

    def evaluation(self, policy, device, destination):
        from evaluation import save_evaluation, NeighborSupport, load_shard, write_shard
        b, d, c = self.p['bundle'], self.d, self.config
        horizon = self.settings['horizon']
        lams = np.array([l for l in c['lambda_grid'] for _ in c['goal_grid']])
        fractions = np.tile(c['goal_grid'], len(c['lambda_grid']))
        low, high = grid.bounds(self.p, horizon, self.settings)
        intersection = bool(np.isfinite(low+high) and high > low)
        if not intersection:
            values = np.concatenate([grid.pool(self.p, l, horizon) for l in d.by_lambda])
            low, high = np.quantile(values, [.1, .9])
        goals = low+fractions*(high-low)
        train_starts = np.array([a for a in np.unique(d.starts[:d.fit_stop])
                                 if d.ends[a]-a == horizon and d.ends[a] <= d.fit_stop], dtype=int)
        train_x = causal_features(b, train_starts)
        support_model = NeighborSupport(train_x, c['gate'])
        label = {l: np.stack([d.trajectories[i]['raw_rtg'][train_starts]
                             for i in d.by_lambda[d.codec.nearest(l)]], -1) for l in c['lambda_grid']}
        records, arrays = [], []
        policy.eval()
        for split in ['gate_fit', 'gate_tune', 'evaluation']:
            first, last = map(pd.Timestamp, c['historical'][split])
            for start in np.unique(d.starts):
                end = int(d.ends[start])
                # Require the forward-return outcome, not just the action, inside the partition.
                if end-start != horizon or end >= len(d.dates):
                    continue
                if d.dates[start] < first or d.dates[end] > last:
                    continue
                shard_name = f'{split}_{start}'
                saved = load_shard(destination, shard_name)
                if saved is not None:
                    records.extend(saved[0])
                    arrays.extend(saved[1])
                    continue
                if time.monotonic() >= getattr(self, 'deadline', float('inf')):
                    raise PauseRun('Evaluation checkpointed by episode; resubmit the same task.')
                record_start = len(records)
                ix = np.arange(start, end)
                x = causal_features(b, [start])[0]
                support = np.array([support_model.contains(label[l], x, goal)
                                    for l, goal in zip(lams, goals)])
                remaining = goals.copy()
                budgets = np.empty((len(lams), horizon))
                weights = np.empty((len(lams), horizon, d.action_dim), np.float32)
                returns = np.empty((len(lams), horizon))
                risks = returns.copy()
                for t, step in enumerate(ix):
                    budgets[:, t] = remaining
                    begin = max(0, t-self.settings['context']+1)
                    for a in range(0, len(lams), c['runtime']['inference_batch_size']):
                        z = slice(a, a+c['runtime']['inference_batch_size'])
                        batch = inference.model_batch(self.p, ix[begin:t+1], budgets[z, begin:t+1], lams[z])
                        w = policy({k: v.to(device) for k, v in batch.items()})[:, -1].cpu().numpy()
                        weights[z, t] = w
                    w = weights[:, t]
                    if not np.isfinite(w).all() or not np.allclose(w.sum(-1), 1, atol=1e-5):
                        raise ValueError('Invalid portfolio weights.')
                    if np.any(np.abs(w*(1-b['tradable_mask'][step])) > 1e-6):
                        raise ValueError('Nontradable position.')
                    returns[:, t] = w@b['forward_returns'][step]
                    risks[:, t] = ((w*w*b['ex_ante_idiosyncratic_variance'][step]).sum(-1)
                        + float(np.asarray(b['ex_ante_factor_variance'][step]).reshape(-1)[0])
                        * (w@b['ex_ante_factor_beta'][step])**2)/252
                    remaining -= returns[:, t]
                for j, (lam, goal) in enumerate(zip(lams, goals)):
                    records.append(dict(split=split, group=str(d.dates[start].date()), fork=0,
                        lambda_value=float(lam), goal_fraction=float(fractions[j]), requested=float(goal),
                        supported=bool(support[j]), common_intersection=intersection,
                        x=x.tolist(), date=str(d.dates[start].date())))
                    arrays.append((returns[j], risks[j], weights[j]))
                write_shard(destination, shard_name, records[record_start:], arrays[record_start:])
                print(f'Evaluated {split} episode {d.dates[start].date()}', flush=True)
        if not records:
            raise ValueError('No complete historical evaluation episodes.')
        save_evaluation(destination, records, arrays)
