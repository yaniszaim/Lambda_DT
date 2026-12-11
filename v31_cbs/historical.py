"""V31 historical engine.

- Walk-forward folds: universe re-selected and teachers rebuilt at each training cutoff.
- Arms: lambda-only (Transformer / MLP), joint, RTG-only, realized-variance label (D), and
  lambda-only with a hindsight realized-utility term (C).
- Evaluation on EVERY test session (continuous calendar), with turnover for trading costs,
  a dense lambda grid, goal requests, and closed-loop online lambda controllers (B).
- Block 0: the same evaluation applied read-only to the completed V30 checkpoints.
"""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from runtime import ROOT, atomic_json, complete, lock, mark_complete, read, PauseRun
import controllers as ctl
from analysis import metrics

sys.path.insert(0, str(ROOT/'payload/legacy'))
import rtg_data_v26 as data  # noqa: E402
import lambda_rtg_v27 as base  # noqa: E402
import rtg_evaluation_v26 as inference  # noqa: E402
import lambda_mechanism_v26 as legacy  # noqa: E402


# ----------------------------------------------------------------------------- settings
def fold_settings(config, fold):
    s = base.default_settings()
    s.update(config['historical'])
    s.update(train_cutoff=fold['train_cutoff'], validation_start=fold['validation_start'],
             validation_end=fold['validation_end'], development_start=fold['test_start'],
             development_end=fold['test_end'], lambda_grid=config['train_lambdas'],
             goal_grid=config['goal_fractions'], threads=config['runtime']['threads'])
    return s


def v30_settings(v30_config):
    """Exactly V30's historical.settings(), rebuilt from V30's own config.json."""
    s = base.default_settings()
    s.update(v30_config['historical'])
    s.update(development_start=v30_config['historical']['gate_fit'][0],
             development_end=v30_config['historical']['evaluation'][1],
             lambda_grid=v30_config['lambda_grid'], goal_grid=v30_config['goal_grid'],
             threads=v30_config['runtime']['threads'])
    return s


def fold_by_name(config, name):
    for fold in config['folds']:
        if fold['name'] == name:
            return fold
    raise KeyError(name)


def v30_paths(config):
    v = config['v30']
    root = Path(v['root'])
    results = root/'results'/v['campaign']
    return root, results, results/'prepared/historical'


# ----------------------------------------------------------------------------- preparation
def prepare_fold(config, root, signature, fold):
    """CPU work: load market, select the 500-stock universe using only pre-cutoff data,
    rebuild the 120 causal teachers, and save one prepared file per fold."""
    out = Path(root)/'prepared'/fold['name']
    with lock(out/'prepare.lock'):
        if complete(out, signature):
            return out
        started = time.monotonic()
        s = fold_settings(config, fold)
        c = data.configuration()
        inputs = ROOT/'payload/inputs'
        c['data'].update(asset_subset_size=s['assets'], asset_subset_selection_end_date=s['train_cutoff'])
        if read(ROOT/'payload/manifest.json')['input_mode'] != 'full_universe_cache':
            raise RuntimeError('V31 expects the full-universe processed cache payload.')
        c['data']['processed_cache_dir'] = str(inputs/'data/processed/full_universe_masked')
        c['data']['save_processed_cache'] = False
        print(f'[{fold["name"]}] loading market and selecting universe through {s["train_cutoff"]}', flush=True)
        b = data.load_market(c)
        print(f'[{fold["name"]}] building teachers', flush=True)
        teachers = data.teacher_bank(b, c, s, 'controlled', out)
        p = base.prepare(s, out, bundle=b, teachers=teachers)
        temporary = out/'prepared.tmp'
        torch.save(p, temporary)
        temporary.replace(out/'prepared.pt')
        atomic_json(out/'settings.json', s)
        window = (fold['test_start'], fold['test_end'])
        diag = diagnostics(p, window, out)
        mark_complete(out, signature, [out/'prepared.pt', out/'settings.json', *diag],
                      teachers=len(teachers), assets=p['dataset'].action_dim,
                      selection_cutoff=s['train_cutoff'], seconds=time.monotonic()-started)
        print(f'[{fold["name"]}] prepared in {(time.monotonic()-started)/60:.1f} min', flush=True)
        return out


def ensure_v30_diagnostics(config, root, signature, engine):
    out = Path(root)/'diagnostics'/'v30'
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        files = diagnostics(engine.p, engine.window, out)
        mark_complete(out, signature, files, source=str(v30_paths(config)[2]/'prepared.pt'))


# ----------------------------------------------------------------------------- labels
def relabel_variance(p, settings):
    """Direction D: replace the return-to-go label with REALIZED variance-to-go, the sum of the
    teacher's squared daily portfolio returns over the rest of the episode (an outcome label
    for risk). Everything else (states, actions, episodes, normalization fit window) is unchanged."""
    d, b = p['dataset'], p['bundle']
    starts, ends, fit = d.starts, d.ends, d.fit_stop
    n = len(d.dates)
    horizon = ends - np.arange(n)
    items = []
    for t in p['teachers']:
        t2 = dict(t)
        v = np.asarray(t['rewards'], np.float64)**2
        raw = data.segmented_sum(v, starts, ends)
        t2.update(raw_rtg=raw, returns_to_go=raw.astype(np.float32), goal_rewards=v.astype(np.float32))
        items.append(t2)
    tables = {}
    for lam in sorted({t['trajectory_lambda'] for t in items}):
        members = [t for t in items if t['trajectory_lambda'] == lam]
        tables[lam] = np.concatenate([np.column_stack([horizon[:fit], t['raw_rtg'][:fit]]) for t in members])
    codec = data.RTGCodec('raw', horizon, p['codec'].features, tables, {}, {})
    values = np.concatenate([t['returns_to_go'][:fit] for t in items])
    codec.mean, codec.std = float(values.mean()), max(float(values.std()), 1e-12)
    dataset = base.RepresentativeDataset(b, items, d.states, codec, starts, ends, settings, d.options)
    q = dict(p)
    q.update(teachers=items, codec=codec, dataset=dataset)
    for key in list(q):
        if key.startswith('_v27_'):
            q.pop(key)
    return q


# ----------------------------------------------------------------------------- engine
class Engine:
    """Adapter used by training.fit / training.evaluate."""

    def __init__(self, config, prepared_file, settings, label, window, name):
        self.config, self.settings, self.label, self.window, self.name = config, settings, label, window, name
        print(f'Loading {prepared_file} (label={label})', flush=True)
        # Only this project's (or V30's) own checksummed prepared file, never an external pickle.
        p = torch.load(prepared_file, map_location='cpu', weights_only=False)
        self.p = relabel_variance(p, settings) if label == 'variance' else p
        self.d = self.p['dataset']
        fit = self.d.fit_stop
        self.utility_scale = max(float(np.std(np.concatenate(
            [np.asarray(t['rewards'][:fit]) for t in self.p['teachers']]))), 1e-6)
        self.deadline = float('inf')

    # --- training interface (unchanged V27 objective unless the arm asks for hindsight)
    def policy(self, task):
        spec = dict(id=task['id'], architecture=task['architecture'], use_lambda=task['use_lambda'],
                    use_rtg=task['use_rtg'], corruption=None)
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

    def loss_for(self, task):
        weight = float(self.config['hindsight_weight']) if task['loss'] == 'hindsight' else 0.0
        scale = self.utility_scale

        def loss(policy, batch):
            w = policy(batch)
            objective = legacy.fixed_components(w, batch)['mse_loss']*self.p['mse_scale']
            if weight:
                # Direction C: realized (hindsight) daily utility of the student's own weights,
                # using next-session returns that are inside the training partition.
                r = (w*batch['forward_returns']).sum(-1)
                var = (w.square()*batch['ex_ante_idiosyncratic_variance']).sum(-1)
                var = var + batch['ex_ante_factor_variance'].squeeze(-1)*(w*batch['ex_ante_factor_beta']).sum(-1).square()
                utility = r - 6*batch['raw_lambdas'].squeeze(-1)*var/252
                valid = batch['attention_mask'] > 0
                objective = objective - weight*utility[valid].mean()/scale
            if not bool(torch.isfinite(objective)):
                raise FloatingPointError('Nonfinite loss; stopped rather than hiding a failed fit.')
            return objective
        return loss

    # --- evaluation
    def evaluation(self, policy, device, destination, task, max_days=None):
        requests = build_requests(self.config, task)
        out = rollout(policy, self.p, self.settings, self.config, requests, self.window, self.label,
                      device, deadline=lambda: self.deadline, max_days=max_days)
        return save_rollout(out, requests, Path(destination), self.config)


# ----------------------------------------------------------------------------- requests
def build_requests(config, task):
    """Inference requests (no retraining). Goal values are fixed per episode from TRAIN labels."""
    rows = []
    if task['use_lambda'] and not task['use_rtg']:
        for lam in config['dense_lambdas']:
            rows.append(dict(id=f'lam{lam:.4g}', kind='fixed', lam=float(lam), fraction=None))
        for c in ctl.build(config, config['dense_lambdas'][0], config['dense_lambdas'][-1]):
            rows.append(dict(kind='controller', lam=None, fraction=None, **c))
    elif task['use_lambda'] and task['use_rtg']:
        seen = set()
        for lam in config['train_lambdas']:
            for f in config['goal_fractions']:
                seen.add((round(lam, 6), f))
                rows.append(dict(id=f'lam{lam:.4g}_goal{f:g}', kind='fixed', lam=float(lam), fraction=float(f),
                                 bounds='common'))
        for lam in config['dense_lambdas']:
            if (round(lam, 6), .5) not in seen:
                rows.append(dict(id=f'lam{lam:.4g}_goal0.5', kind='fixed', lam=float(lam), fraction=.5,
                                 bounds='common'))
    else:
        for f in config['single_goal_fractions']:
            rows.append(dict(id=f'goal{f:g}', kind='fixed', lam=1.0, fraction=float(f), bounds='pooled'))
    return rows


def test_steps(dataset, window):
    """Every action session whose next-session return is realized inside [start, end]."""
    dates = pd.DatetimeIndex(dataset.dates)
    start, end = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    idx = np.flatnonzero((dates >= start) & (dates <= end))
    idx = idx[idx + 1 < len(dates)]
    return idx[dates[idx + 1] <= end]


def goal_value(p, fraction, horizon, kind, quantiles=(.1, .9)):
    codec = p['codec']
    pools = [codec.pool(lam, int(horizon)) for lam in codec.tables]
    if kind == 'common':
        low = max(float(np.quantile(v, quantiles[0])) for v in pools)
        high = min(float(np.quantile(v, quantiles[1])) for v in pools)
        if high > low:
            return low + fraction*(high-low), True
    pooled = np.concatenate(pools)
    low, high = np.quantile(pooled, quantiles)
    return float(low + fraction*(high-low)), kind != 'common'


def portfolio_risk(w, bundle, step):
    f = float(np.asarray(bundle['ex_ante_factor_variance'][step]).reshape(-1)[0])
    return ((w*w*bundle['ex_ante_idiosyncratic_variance'][step]).sum(-1)
            + f*(w@bundle['ex_ante_factor_beta'][step])**2)/252


@torch.no_grad()
def rollout(policy, p, settings, config, requests, window, label, device, deadline=float('inf'), max_days=None):
    d, b = p['dataset'], p['bundle']
    steps = test_steps(d, window)
    if max_days:
        steps = steps[:max_days]
    if not len(steps):
        raise ValueError(f'No test sessions in {window}.')
    R, D, A = len(requests), len(steps), d.action_dim
    context, chunk = settings['context'], config['runtime']['inference_batch_size']
    fixed_lam = np.array([r['lam'] if r['kind'] == 'fixed' else np.nan for r in requests], float)
    goal_rows = np.array([r.get('fraction') is not None for r in requests])
    ctrl_index = np.flatnonzero([r['kind'] == 'controller' for r in requests])
    bank = ctl.ControllerBank([requests[i] for i in ctrl_index], config['dense_lambdas'][0],
                              config['dense_lambdas'][-1], config) if len(ctrl_index) else None
    cash_index = A - 1
    rec = {k: np.zeros((R, D), np.float32) for k in
           ['ret', 'exvar', 'turnover', 'lam', 'cash', 'budget', 'effn', 'maxw', 'loss']}
    prev_w = np.zeros((R, A)); prev_w[:, cash_index] = 1.0
    prev_ret = None
    episodes = []
    starts = d.starts[steps]
    position = 0
    for start in pd.unique(starts):
        # Read the deadline at every episode so a SIGTERM during evaluation (which sets it to 0) stops promptly.
        if time.monotonic() >= (deadline() if callable(deadline) else deadline):
            raise PauseRun('Evaluation reached its time budget; resubmit the same task (it restarts this evaluation).')
        ix = steps[starts == start]
        if np.any(np.diff(ix) != 1):
            raise ValueError('Episode sessions are not consecutive.')
        horizon = int(d.ends[start] - start)
        goals = np.zeros(R)
        supported = np.ones(R, bool)
        for j, r in enumerate(requests):
            if r.get('fraction') is not None:
                goals[j], supported[j] = goal_value(p, r['fraction'], horizon, r['bounds'])
        remaining = goals.copy()
        budgets = np.zeros((R, len(ix)))
        achieved = np.zeros(R)
        for t, step in enumerate(ix):
            budgets[:, t] = remaining
            begin = max(0, t - context + 1)
            lam = fixed_lam.copy()
            if bank:
                lam[ctrl_index] = bank.lambdas()
            W = np.empty((R, A), np.float32)
            for a in range(0, R, chunk):
                z = slice(a, a+chunk)
                batch = inference.model_batch(p, ix[begin:t+1], budgets[z, begin:t+1], lam[z])
                W[z] = policy({k: v.to(device) for k, v in batch.items()})[:, -1].float().cpu().numpy()
            W = W.astype(np.float64)
            if not np.isfinite(W).all() or not np.allclose(W.sum(-1), 1, atol=1e-4):
                raise ValueError('Invalid policy weights.')
            cash = np.zeros(R)
            if bank:
                vol = np.sqrt(np.maximum(portfolio_risk(W[ctrl_index], b, step)*252, 0))
                cash[ctrl_index] = bank.cash(exante_vol=vol)
            W = (1-cash)[:, None]*W
            W[:, cash_index] += cash
            if np.any(np.abs(W*(1-b['tradable_mask'][step])) > 1e-6):
                raise ValueError('Nontradable position.')
            R_t = np.asarray(b['forward_returns'][step], np.float64)
            r = W@R_t
            if prev_ret is not None:
                gross = 1 + prev_w@prev_ret
                drifted = prev_w*(1+prev_ret)/gross[:, None]
            else:
                drifted = prev_w
            turnover = np.abs(W - drifted)[:, :cash_index].sum(-1)
            risky = W[:, :cash_index]
            col = position + t
            rec['ret'][:, col] = r
            rec['exvar'][:, col] = portfolio_risk(W, b, step)
            rec['turnover'][:, col] = turnover
            rec['lam'][:, col] = lam
            rec['cash'][:, col] = W[:, cash_index]
            rec['budget'][:, col] = remaining
            rec['effn'][:, col] = risky.sum(-1)**2/np.maximum((risky**2).sum(-1), 1e-12)
            rec['maxw'][:, col] = risky.max(-1)
            increment = r if label == 'return' else r*r
            remaining = remaining - np.where(goal_rows, increment, 0)
            achieved += increment
            if bank:
                rec['loss'][ctrl_index, col] = bank.update(r[ctrl_index])
            prev_w, prev_ret = W, R_t
        for j in np.flatnonzero(goal_rows):
            episodes.append(dict(request=requests[j]['id'], lambda_value=requests[j]['lam'],
                                 goal_fraction=requests[j]['fraction'], episode_start=str(d.dates[start].date()),
                                 horizon=horizon, sessions=len(ix), requested=goals[j], achieved=achieved[j],
                                 achieved_variance=float((rec['ret'][j, position:position+len(ix)].astype(float)**2).sum()),
                                 supported_common=bool(supported[j]), label=label))
        position += len(ix)
        print(f'  evaluated episode {d.dates[start].date()} ({len(ix)} sessions)', flush=True)
    rec['dates'] = np.array([str(x.date()) for x in pd.DatetimeIndex(d.dates)[steps]])
    rec['cash_return'] = np.asarray(b['forward_returns'][steps, cash_index], np.float32)
    return dict(rec=rec, episodes=pd.DataFrame(episodes), steps=steps)


def save_rollout(out, requests, destination, config):
    destination.mkdir(parents=True, exist_ok=True)
    rec = out['rec']
    np.savez_compressed(destination/'daily.npz', **rec)
    atomic_json(destination/'requests.json', requests)
    episodes = out['episodes']
    episodes.to_csv(destination/'episodes.csv', index=False)
    rows = []
    for j, r in enumerate(requests):
        row = dict(request=r['id'], kind=r['kind'], lambda_value=r.get('lam'), goal_fraction=r.get('fraction'),
                   mode=r.get('mode'), loss=r.get('loss'), target=r.get('target'), eta=r.get('eta'),
                   base_lambda=r.get('base_lambda'))
        row.update(metrics(rec['ret'][j], rec['turnover'][j], rec['cash_return'], config['costs_bps']))
        row.update(mean_lambda=float(rec['lam'][j].mean()), mean_cash=float(rec['cash'][j].mean()),
                   mean_effective_assets=float(rec['effn'][j].mean()), mean_max_weight=float(rec['maxw'][j].mean()),
                   mean_exante_vol=float(np.sqrt(np.maximum(rec['exvar'][j], 0)*252).mean()))
        if r['kind'] == 'controller' and r['mode'] != 'exante':
            eps = 1.0 if r['loss'] == 'variance' else config['controllers']['breach_alpha']
            row.update(mean_loss=float(rec['loss'][j].mean()), loss_target=eps)
        rows.append(row)
    pd.DataFrame(rows).to_csv(destination/'summary.csv', index=False)
    return [destination/'daily.npz', destination/'requests.json', destination/'episodes.csv', destination/'summary.csv']


# ----------------------------------------------------------------------------- diagnostics
def drifted_turnover(W, R):
    """Two-way risky turnover of a weight path W (D x A) given next-session asset returns R."""
    out = np.zeros(len(W))
    prev = np.zeros(W.shape[1]); prev[-1] = 1.0
    prev_r = None
    for t in range(len(W)):
        drifted = prev if prev_r is None else prev*(1+prev_r)/(1+prev@prev_r)
        out[t] = np.abs(W[t]-drifted)[:-1].sum()
        prev, prev_r = W[t], R[t]
    return out


def diagnostics(p, window, out):
    """Benchmarks on the test window and the reliability (rho) of each label on TRAIN data."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    d, b = p['dataset'], p['bundle']
    steps = test_steps(d, window)
    R = np.asarray(b['forward_returns'][steps], np.float64)
    mask = b['tradable_mask'][steps]
    names, rets, turns = [], [], []
    ew = data.fixed_cash(mask, mask)
    names.append('equal_weight_95_5'); rets.append((ew*R).sum(-1)); turns.append(drifted_turnover(ew, R))
    lambdas = sorted({t['trajectory_lambda'] for t in p['teachers']})
    for lam in lambdas:
        members = [t for t in p['teachers'] if t['trajectory_lambda'] == lam]
        W = np.mean([np.asarray(t['actions'][steps], np.float64) for t in members], axis=0)
        names.append(f'teacher_mean_lam{lam:g}'); rets.append((W*R).sum(-1)); turns.append(drifted_turnover(W, R))
    np.savez_compressed(out/'benchmarks.npz', names=np.array(names), ret=np.array(rets, np.float32),
                        turnover=np.array(turns, np.float32),
                        cash_return=np.asarray(R[:, -1], np.float32),
                        dates=np.array([str(x.date()) for x in pd.DatetimeIndex(d.dates)[steps]]))
    # Reliability of each label (Section 2.3 / direction D). For each lambda group and each
    # complete TRAIN episode: total label variance, the common (market) share, the teacher-
    # specific share, and the share of label variance that PERSISTS into the next episode
    # (an estimate of the controllable component rho).
    fit, horizon = d.fit_stop, int(p['dataset'].settings['horizon'])
    starts = np.array([a for a in np.unique(d.starts[:fit]) if d.ends[a]-a == horizon and d.ends[a] <= fit])
    rows = []
    groups = [(lam, [t for t in p['teachers'] if t['trajectory_lambda'] == lam]) for lam in lambdas]
    # 'all' pools the lambda groups: the relevant reliability for arms that do not see lambda
    # (RTG-only, variance label), where differences BETWEEN lambda groups are controllable too.
    groups.append(('all', list(p['teachers'])))
    for label in ['return', 'variance']:
        for lam, members in groups:
            Y = []
            for t in members:
                v = np.asarray(t['rewards'], np.float64)
                v = v if label == 'return' else v*v
                Y.append([v[a:d.ends[a]].sum() for a in starts])
            Y = np.array(Y)
            total = Y.var()
            market = Y.mean(0).var()
            D = Y - Y.mean(0, keepdims=True)
            persist = np.mean([np.mean(D[:, e]*D[:, e+1]) for e in range(Y.shape[1]-1)]) if Y.shape[1] > 1 else np.nan
            corr = np.mean([np.corrcoef(D[:, e], D[:, e+1])[0, 1] for e in range(Y.shape[1]-1)
                            if D[:, e].std() > 0 and D[:, e+1].std() > 0]) if Y.shape[1] > 1 else np.nan
            rows.append(dict(label=label, lambda_value=lam, teachers=len(members), episodes=Y.shape[1],
                             total_variance=total, market_share=market/total if total else np.nan,
                             teacher_share=D.var()/total if total else np.nan,
                             persistent_share_rho=persist/total if total else np.nan,
                             teacher_rank_persistence=corr))
    pd.DataFrame(rows).to_csv(out/'rho.csv', index=False)
    return [out/'benchmarks.npz', out/'rho.csv']
