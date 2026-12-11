"""V33 Phase 2: new training, all on the Mac CPU.

2.1  Adjustable-cash ('two-fund') teachers, per Yubo's M6: each lambda holds ONE risky fund (the
     variant's lambda_ref mean-variance portfolio) plus a lambda-dependent cash share
     s = clip((mu_P - r_f)/(12 lambda var_P), 0, 1) (the optimum of the teachers' own objective
     mu'w - 6 lambda w'Sigma w over w = s x). lambda -> large is all cash, so the safe action of the
     controller lives inside the model. The student learns its own cash weight.
2.2  Same, with the risky fund anchored halfway to equal weight (DeMiguel-style 1/N shrinkage), so
     an equal-weight-like portfolio is inside the lambda family.
2.3  Return-command students on the real teacher bank with the two return labels that P2 / Yubo's
     R6 say a policy can act on: alpha-to-go (realized return minus ex-ante beta x market) and
     planned return-to-go (the teacher's own forecast of its trades). Gated by Phase 1.2.
2.4  Goal scheduler on real data with conservative return estimates, non-overlapping windows and
     calibration (predicted vs realized success), on V31 models and on the two-fund models.
2.5  One rescue attempt for the cost-aware student (H2): smoothed teacher aims (fewer trades),
     DAgger (relabel the holdings the student actually visits; the teachers' optimal trade from
     any holdings is closed form), and a turnover controller with a safe 'no trade' fallback.
"""
from copy import deepcopy
from pathlib import Path
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from runtime import PauseRun, atomic_json, complete, lock, mark_complete, read
from execution import Executor, VarExecutor, rule_name, drift, clean, clean_var, portfolio_risk
from analysis import metrics
import historical as h31
import hist32 as H32
import p0
import p1

import rtg_data_v26 as data  # noqa: E402
import lambda_rtg_v27 as base  # noqa: E402
import rtg_evaluation_v26 as inference  # noqa: E402
import masked_full_universe as mfu  # noqa: E402


def fold_dict(config, fold):
    return h31.fold_by_name(config, fold)


def prep_settings(config, fold):
    return read(Path(config['prep']['root'])/'prepared'/fold/'settings.json')


def window4(config, fold):
    f = fold_dict(config, fold)
    return [f['validation_start'], f['validation_end'], f['test_start'], f['test_end']]


# ============================================================================= 2.1 / 2.2 banks
def variant_key(v):
    return (v['signal'], float(v['noise']), int(v['behavior_seed']))


def risky_funds(config, p, kind):
    """Risky fund per forecast variant: the lambda_ref teacher's risky weights normalized to one;
    for 'tfa' blended 50/50 with equal weight over tradable stocks."""
    lam_ref = config['p2']['two_fund']['lambda_ref']
    mask = np.asarray(p['bundle']['tradable_mask'], np.float32)[:, :-1]
    ew = mask/np.maximum(mask.sum(-1, keepdims=True), 1)
    funds = {}
    for t in p['teachers']:
        if abs(t['trajectory_lambda'] - lam_ref) < 1e-9:
            x = np.asarray(t['actions'], np.float32)[:, :-1]
            x = x/np.maximum(x.sum(-1, keepdims=True), 1e-12)
            if kind == 'tfa':
                x = 0.5*x + 0.5*ew
            funds[variant_key(t['variant'])] = x
    if len(funds) != 24:
        raise ValueError(f'Expected 24 risky funds, found {len(funds)}.')
    return funds


def bank(config, fold, kind, root, signature):
    out = Path(root)/'p2bank'/kind/fold
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        p = p1.load_prepared(config, fold)
        b = p['bundle']
        lams = sorted({t['trajectory_lambda'] for t in p['teachers']})
        funds = risky_funds(config, p, kind)
        keys = sorted(funds)
        idio = np.asarray(b['ex_ante_idiosyncratic_variance'], np.float64)[:, :-1]
        beta = np.asarray(b['ex_ante_factor_beta'], np.float64)[:, :-1]
        n = len(b['dates'])
        fvar = np.asarray(b['ex_ante_factor_variance'], np.float64).reshape(n, -1)[:, 0]
        rf = float(np.asarray(b['forward_returns'])[:, -1].mean()*252)
        S = np.zeros((len(keys), len(lams), n), np.float32)
        MU = np.zeros((len(keys), n), np.float32)
        VAR = np.zeros((len(keys), n), np.float32)
        for i, key in enumerate(keys):
            x = funds[key].astype(np.float64)
            fc = data.causal_forecasts(b, *key)[:, :-1].astype(np.float64)
            mu = (x*fc).sum(-1)
            var = (x*x*idio).sum(-1) + fvar*(x*beta).sum(-1)**2
            change = np.r_[True, np.abs(np.diff(x, axis=0)).sum(-1) > 1e-7]
            held_mu = pd.Series(np.where(change, mu, np.nan)).ffill().to_numpy()
            held_var = pd.Series(np.where(change, var, np.nan)).ffill().to_numpy()
            MU[i], VAR[i] = held_mu, held_var
            for j, lam in enumerate(lams):
                S[i, j] = np.clip((held_mu - rf)/(12*lam*np.maximum(held_var, 1e-8)), 0, 1)
        np.savez_compressed(out/'shares.npz', S=S, MU=MU, VAR=VAR, lambdas=np.array(lams),
                            keys=np.array([f'{k[0]}|{k[1]}|{k[2]}' for k in keys]), rf=np.array(rf))
        # Teacher-average portfolio per lambda on the test window (benchmark + sanity check).
        f = fold_dict(config, fold)
        steps = h31.test_steps(p['dataset'], (f['test_start'], f['test_end']))
        R = np.asarray(b['forward_returns'][steps], np.float64)
        rows = []
        for j, lam in enumerate(lams):
            W = np.zeros((len(steps), R.shape[1]))
            for i, key in enumerate(keys):
                s = S[i, j, steps].astype(np.float64)[:, None]
                W[:, :-1] += s*funds[key][steps]
                W[:, -1] += 1 - s[:, 0]
            W /= len(keys)
            ret = (W*R).sum(-1)
            row = dict(fold=fold, bank=kind, lam=lam, mean_cash=float(W[:, -1].mean()))
            row.update(metrics(ret, h31.drifted_turnover(W, R), R[:, -1], config['costs_bps']))
            rows.append(row)
        pd.DataFrame(rows).to_csv(out/'teacher_benchmark.csv', index=False)
        mark_complete(out, signature, [out/'shares.npz', out/'teacher_benchmark.csv'])


class CashPolicy(nn.Module):
    """base.Policy with a LEARNED cash weight (hierarchical cash head, no fixed 5%)."""

    def __init__(self, spec, prepared, settings):
        super().__init__()
        self.spec = deepcopy(spec)
        c = deepcopy(settings['model'])
        c.update(context_length=settings['context'], condition_on_previous_action=False,
                 condition_on_rtg=True, fixed_cash_weight=None, hierarchical_cash_head=True)
        d = prepared['dataset']
        self.core = mfu.AssetLevelMaskedLambdaDecisionTransformer(d.state_dim, d.action_dim, c, conditioning='token_film')

    def forward(self, batch):
        goal = batch.get('model_returns_to_go', batch['returns_to_go'])
        lam = batch['lambdas']
        if not self.spec['use_rtg']:
            goal = torch.zeros_like(goal)
        if not self.spec['use_lambda']:
            lam = torch.zeros_like(lam)
        return self.core(states=batch['states'], prev_actions=torch.zeros_like(batch['prev_actions']),
                         returns_to_go=goal, timesteps=batch['timesteps'], attention_mask=batch['attention_mask'],
                         action_mask=batch['action_mask'], lambdas=lam)


class TwoFundEngine(h31.Engine):
    def __init__(self, config, fold, root, kind):
        f = fold_dict(config, fold)
        self.config, self.label, self.window, self.name = config, 'return', (f['test_start'], f['test_end']), fold
        self.settings = prep_settings(config, fold)
        p = p1.load_prepared(config, fold)
        b = p['bundle']
        z = np.load(Path(root)/'p2bank'/kind/fold/'shares.npz')
        keys = [tuple([k.split('|')[0], float(k.split('|')[1]), int(k.split('|')[2])]) for k in z['keys']]
        lams = list(z['lambdas'])
        funds = risky_funds(config, p, kind)
        R = np.asarray(b['forward_returns'], np.float32)
        items = []
        for t in p['teachers']:
            i, j = keys.index(variant_key(t['variant'])), lams.index(t['trajectory_lambda'])
            s = z['S'][i, j][:, None]
            w = np.concatenate([s*funds[keys[i]], 1-s], 1).astype(np.float32)
            items.append(dict(id=f"{kind}_{t['id']}", strategy_name=kind, variant=t['variant'],
                              trajectory_lambda=t['trajectory_lambda'], actions=w,
                              rewards=(w*R).sum(-1).astype(np.float32)))
        del p
        H32._PREPARED.clear()                      # drop the fixed-cash teachers (memory)
        audit_dir = Path(root)/'p2bank'/kind/fold/f'engine_{os.getpid()}'
        self.p = base.prepare(self.settings, audit_dir, bundle=b, teachers=items)
        self.d = self.p['dataset']
        fit = self.d.fit_stop
        self.utility_scale = max(float(np.std(np.concatenate([np.asarray(t['rewards'][:fit]) for t in self.p['teachers']]))), 1e-6)
        self.deadline = float('inf')

    def policy(self, task):
        spec = dict(id=task['id'], architecture='transformer', use_lambda=True, use_rtg=False, corruption=None)
        return CashPolicy(spec, self.p, self.settings)

    def evaluation(self, policy, device, destination, task, max_days=None):
        return tf_h1(self, policy, device, Path(destination), max_days)


def run_rules_var(targets, mk, rules):
    D, G, A = targets.shape
    nR = len(rules)
    ret, turn, exv, track = (np.zeros((nR, G, D), np.float32) for _ in range(4))
    for k, rule in enumerate(rules):
        ex = VarExecutor(rule, G, A)
        for t in range(D):
            W, tau = ex.step(targets[t].astype(np.float64), None if t == 0 else mk['R'][t-1], mk['mask'][t])
            ret[k, :, t] = W@mk['R'][t]
            turn[k, :, t] = tau
            exv[k, :, t] = portfolio_risk(W, mk['idio'][t], mk['beta'][t], mk['fvar'][t])
            track[k, :, t] = np.abs(W - targets[t])[:, :-1].sum(-1)
    return ret, turn, exv, track


@torch.no_grad()
def tf_h1(engine, policy, device, out, max_days=None):
    """Dense-lambda targets on validation + test, every execution rule (variable cash), saved like V32 H1."""
    cfg = engine.config
    p, d = engine.p, engine.d
    steps, tag = H32.window_steps(d, window4(cfg, engine.name))
    max_days = max_days or cfg['runtime'].get('smoke_max_days')
    if max_days:
        steps, tag = steps[:max_days], tag[:max_days]
    lams = cfg['dense_lambdas']
    T = H32.rollout_targets(policy, p, engine.settings, steps, lams, device, cfg['runtime']['inference_batch_size'],
                            engine.deadline if np.isfinite(engine.deadline) else float('inf'))
    mk = H32.market_arrays(p, steps)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'market.npz', **mk)
    np.savez_compressed(out/'targets.npz', targets=T.astype(np.float16))
    rules = cfg['h1']['rules']
    ret, turn, exv, track = run_rules_var(T, mk, rules)
    dates = np.array([str(x.date()) for x in pd.DatetimeIndex(d.dates)[steps]])
    cash_ret = mk['R'][:, -1].astype(np.float32)
    np.savez_compressed(out/'rules.npz', ret=ret, turnover=turn, exvar=exv, track=track, dates=dates, tag=tag,
                        cash_return=cash_ret, lambdas=np.array(lams), rules=np.array([rule_name(r) for r in rules]),
                        mean_cash=T[..., -1].mean(0).astype(np.float32))
    rows = H32.summarize_rules(engine.name, rules, lams, ret, turn, track, cash_ret, tag, cfg['costs_bps'], 'policy')
    for r in rows:
        g = list(lams).index(r['lambda_value'])
        m = tag == (0 if r['window'] == 'validation' else 1)
        r['mean_target_cash'] = float(T[m, g, -1].mean())
    pd.DataFrame(rows).to_csv(out/'summary.csv', index=False)
    return [out/'market.npz', out/'targets.npz', out/'rules.npz', out/'summary.csv']


def tf_controllers(config, task, root, signature):
    """Controllers on a two-fund model: the single built-in dial (lambda_cash: lambda, then cash
    beyond lambda_max) vs cash-only overlay on lambda* and vs equal weight + cash, with the fixed
    (unclipped-safe-end) updates. Returns rows like p0.b2."""
    src = task['fit_id']
    ev = Path(root)/'evaluations'/src
    out = Path(root)/'p2ctrl'/src
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        z = dict(np.load(ev/'rules.npz'))
        T = np.load(ev/'targets.npz')['targets']
        mk = dict(np.load(ev/'market.npz'))
        sel = H32.select_rule_lambda(z, config['primary_cost_bps'])
        cfgs = [x for x in p0.b2_configs(config) if not x['clipped'] and x['mode'] in
                ('fixed_star', 'cash_only_star', 'lambda_cash', 'lambda_cash_daily', 'ew_cash', 'two_fund',
                 'voltarget_star', 'voltarget_ew', 'cushion_star', 'two_fund_losslimit')]
        rec, bounds = p0.replay_controllers(config, T, mk, z, sel, cfgs, var_cash=True)
        rows = p0.guarantee_rows(config, cfgs, rec, bounds, z['tag'], z['cash_return'], src, sel)
        pd.DataFrame(rows).to_csv(out/'summary.csv', index=False)
        np.savez_compressed(out/'daily.npz', ret=rec['ret'], turnover=rec['turnover'], cash=rec['cash'], tag=z['tag'],
                            cash_return=z['cash_return'], dates=z['dates'], configs=np.array([x['id'] for x in cfgs]))
        atomic_json(out/'selection.json', sel)
        mark_complete(out, signature, [out/'summary.csv', out/'daily.npz', out/'selection.json'])


# ============================================================================= 2.4 goals
def goals(config, task, root, signature):
    """Goal scheduler with the V32 design (fixed lookup) and a conservative design (heavier shrinkage,
    lower prior, non-overlapping windows), with predicted-vs-realized success for calibration."""
    out = Path(root)/'p2goals'/task['source_id']
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        if task['source_kind'] == 'v31':
            z = p0.rules_npz(config, task['source_id'])
        else:
            z = dict(np.load(Path(root)/'evaluations'/task['source_id']/'rules.npz'))
        prim = config['primary_cost_bps']/1e4
        sel = H32.select_rule_lambda(z, config['primary_cost_bps'])
        rows = []
        for design in config['p2']['goals']['designs']:
            a = dict(config['a1'])
            r, model = p0.a1_run(config, z, sel['rule_index'], sel['lambda_index'], prim, a, shrink=design['shrink'],
                                 prior=design['prior_annual_return'],
                                 start_every=None if design['start_every'] != 'horizon' else 10**9)
            if design['start_every'] == 'horizon':
                r = []
                for H_str, gl in a['goals'].items():
                    aa = dict(a, goals={H_str: gl})
                    rr, model = p0.a1_run(config, z, sel['rule_index'], sel['lambda_index'], prim, aa,
                                          shrink=design['shrink'], prior=design['prior_annual_return'], start_every=int(H_str))
                    r += rr
            for x in r:
                x.update(model=task['source_id'], source_kind=task['source_kind'], design=design['name'],
                         rule=sel['rule'], lam_star=sel['lam'], mu_daily=model['mu'], sd_daily=model['sd'])
            rows += r
        pd.DataFrame(rows).to_csv(out/'summary.csv', index=False)
        mark_complete(out, signature, [out/'summary.csv'])


# ============================================================================= 2.3 return commands
def consensus_forecast(b):
    fcs = [data.causal_forecasts(b, s, 0.0, 17) for s in ['factor', 'momentum', 'reversal', 'blend']]
    return np.mean(fcs, 0).astype(np.float32)


class ReturnCommandEngine(h31.Engine):
    """Joint lambda + return-label student on the ORIGINAL (V31) teacher bank, label = atg or prt."""

    def __init__(self, config, fold, label):
        f = fold_dict(config, fold)
        self.config, self.window, self.name = config, (f['test_start'], f['test_end']), fold
        self.settings = prep_settings(config, fold)
        self.rlabel = label
        self.label = 'return'
        p = p1.load_prepared(config, fold)
        d, b = p['dataset'], p['bundle']
        inc = p1.label_series(p, kinds=(label,))[label]
        starts, ends, fit = d.starts, d.ends, d.fit_stop
        n = len(d.dates)
        horizon = ends - np.arange(n)
        items = []
        for t, v in zip(p['teachers'], inc):
            raw = data.segmented_sum(v, starts, ends)
            items.append(dict(t, raw_rtg=raw, returns_to_go=raw.astype(np.float32), goal_rewards=v.astype(np.float32)))
        tables = {}
        for lam in sorted({t['trajectory_lambda'] for t in items}):
            tables[lam] = np.concatenate([np.column_stack([horizon[:fit], t['raw_rtg'][:fit]]) for t in items if t['trajectory_lambda'] == lam])
        codec = data.RTGCodec('raw', horizon, p['codec'].features, tables, {}, {})
        values = np.concatenate([t['returns_to_go'][:fit] for t in items])
        codec.mean, codec.std = float(values.mean()), max(float(values.std()), 1e-12)
        dataset = base.RepresentativeDataset(b, items, d.states, codec, starts, ends, self.settings, d.options)
        q = {k: v for k, v in p.items() if not k.startswith('_v27_')}
        q.update(teachers=items, codec=codec, dataset=dataset)
        self.p, self.d = q, dataset
        self.utility_scale = max(float(np.std(np.concatenate([np.asarray(t['rewards'][:fit]) for t in items]))), 1e-6)
        self.deadline = float('inf')
        self.market = p1.market(b)[0]
        self.consensus = consensus_forecast(b) if label == 'prt' else None

    def evaluation(self, policy, device, destination, task, max_days=None):
        return label_rollout(self, policy, device, Path(destination), max_days)


@torch.no_grad()
def label_rollout(eng, policy, device, destination, max_days=None):
    """V31-style episode rollout for joint (lambda, label) requests; the remaining label is decremented
    by the label's own increment (alpha: r - beta_w m; plan: w'mu_consensus/252). Records the
    realized return per episode as well, which is what the slope test uses."""
    cfg, p = eng.config, eng.p
    d, b = p['dataset'], p['bundle']
    steps = h31.test_steps(d, eng.window)
    max_days = max_days or cfg['runtime'].get('smoke_max_days')
    if max_days:
        steps = steps[:max_days]
    reqs = []
    for lam in cfg['train_lambdas']:
        for fr in cfg['goal_fractions']:
            reqs.append(dict(id=f'lam{lam:.4g}_goal{fr:g}', kind='fixed', lam=float(lam), fraction=float(fr), bounds='common'))
    R_, A = len(reqs), d.action_dim
    lam = np.array([r['lam'] for r in reqs], float)
    context, chunk = eng.settings['context'], cfg['runtime']['inference_batch_size']
    rec = {k: np.zeros((R_, len(steps)), np.float32) for k in ['ret', 'turnover', 'increment', 'budget', 'cash']}
    prev_w = np.zeros((R_, A)); prev_w[:, -1] = 1
    prev_ret = None
    episodes = []
    starts = d.starts[steps]
    pos = 0
    beta = np.asarray(b['ex_ante_factor_beta'], np.float64)
    for start in pd.unique(starts):
        if time.monotonic() >= eng.deadline:
            raise PauseRun('Evaluation stopped (time budget or stop request).')
        ix = steps[starts == start]
        horizon = int(d.ends[start]-start)
        goals = np.array([h31.goal_value(p, r['fraction'], horizon, r['bounds'])[0] for r in reqs])
        remaining = goals.copy()
        budgets = np.zeros((R_, len(ix)))
        ach_label, ach_ret = np.zeros(R_), np.zeros(R_)
        for t, step in enumerate(ix):
            budgets[:, t] = remaining
            begin = max(0, t-context+1)
            W = np.empty((R_, A), np.float32)
            for a in range(0, R_, chunk):
                z = slice(a, a+chunk)
                batch = inference.model_batch(p, ix[begin:t+1], budgets[z, begin:t+1], lam[z])
                W[z] = policy({k: v.to(device) for k, v in batch.items()})[:, -1].float().cpu().numpy()
            W = W.astype(np.float64)
            Rt = np.asarray(b['forward_returns'][step], np.float64)
            r = W@Rt
            drifted = prev_w if prev_ret is None else prev_w*(1+prev_ret)/(1+prev_w@prev_ret)[:, None]
            turn = np.abs(W - drifted)[:, :-1].sum(-1)
            if eng.rlabel == 'atg':
                inc = r - (W*beta[step]).sum(-1)*eng.market[step]
            else:
                inc = (W*eng.consensus[step]).sum(-1)/252
            col = pos+t
            rec['ret'][:, col], rec['turnover'][:, col], rec['increment'][:, col] = r, turn, inc
            rec['budget'][:, col], rec['cash'][:, col] = remaining, W[:, -1]
            remaining = remaining - inc
            ach_label += inc
            ach_ret += r
            prev_w, prev_ret = W, Rt
        for j, rq in enumerate(reqs):
            episodes.append(dict(request=rq['id'], lambda_value=rq['lam'], goal_fraction=rq['fraction'],
                                 episode_start=str(d.dates[start].date()), horizon=horizon, sessions=len(ix),
                                 requested=goals[j], achieved_label=ach_label[j], achieved_return=ach_ret[j],
                                 market=float(eng.market[ix].sum()), label=eng.rlabel))
        pos += len(ix)
    destination.mkdir(parents=True, exist_ok=True)
    rec['dates'] = np.array([str(x.date()) for x in pd.DatetimeIndex(d.dates)[steps]])
    rec['cash_return'] = np.asarray(b['forward_returns'][steps, -1], np.float32)
    np.savez_compressed(destination/'daily.npz', **rec)
    atomic_json(destination/'requests.json', reqs)
    ep = pd.DataFrame(episodes)
    ep.to_csv(destination/'episodes.csv', index=False)
    rows = []
    for j, rq in enumerate(reqs):
        row = dict(request=rq['id'], lam=rq['lam'], goal_fraction=rq['fraction'])
        row.update(metrics(rec['ret'][j], rec['turnover'][j], rec['cash_return'], cfg['costs_bps']))
        rows.append(row)
    for lam_v, g in ep.groupby('lambda_value'):
        x, yl, yr = g.requested.to_numpy(), g.achieved_label.to_numpy(), g.achieved_return.to_numpy()
        if x.var() > 0:
            rows.append(dict(request=f'slope_lam{lam_v:g}', lam=lam_v,
                             slope_label=float(np.polyfit(x, yl, 1)[0]), slope_return=float(np.polyfit(x, yr, 1)[0])))
    pd.DataFrame(rows).to_csv(destination/'summary.csv', index=False)
    return [destination/'daily.npz', destination/'requests.json', destination/'episodes.csv', destination/'summary.csv']


def gate_open(root, label):
    dec = read(Path(root)/'p1gate'/'decision.json')['decision']
    return bool(dec.get(label, {}).get('go', False))


# ============================================================================= 2.5 H2 rescue
def h2s_prep(config, fold, root, signature):
    """Smoothed daily aims (EMA, half-life h) per (variant, lambda), then Garleanu-Pedersen partial
    trading toward the SMOOTHED aim for each kappa. Also the variant-average (consensus) smoothed
    aim per lambda, which is the DAgger relabeling target."""
    h = config['p2']['h2']
    out = Path(root)/'p2h2'/'h2prep'/fold
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        f = fold_dict(config, fold)
        p = p1.load_prepared(config, fold)
        b, d = p['bundle'], p['dataset']
        dates = pd.DatetimeIndex(d.dates)
        last = min(int(dates.searchsorted(pd.Timestamp(f['test_end']), side='right'))-1, len(dates)-2)
        variants = [(sig, nz, seed) for sig in h['signals'] for nz in h['noise'] for seed in h['behavior_seeds']]
        started = time.monotonic()
        H32._SHARED['bundle'] = b
        A = b['tradable_mask'].shape[1]
        n_dates = len(dates)
        R = np.asarray(b['forward_returns'], np.float64)
        mask = np.asarray(b['tradable_mask'], float)
        a = 1-0.5**(1/h['aim_half_life'])
        lams = config['train_lambdas']
        cons = np.zeros((len(lams), n_dates, A), np.float64)
        n_teachers = len(variants)*len(lams)*len(h['kappas'])
        actions = np.lib.format.open_memmap(out/'actions.tmp.npy', mode='w+', dtype=np.float16, shape=(n_teachers, n_dates, A))
        meta = []
        j = 0
        for vi, v in enumerate(variants):
            H32._SHARED['forecasts'] = {v: data.causal_forecasts(b, *v)}
            for li, lam in enumerate(lams):
                part = H32._aim_job((list(v), lam, h['iterations_first'], h['iterations_warm'], 0.04, last)).astype(np.float64)
                aim = np.zeros((n_dates, A))
                aim[:last+1] = part
                aim[last+1:] = part[last]
                sm = np.zeros_like(aim)
                sm[0] = aim[0]
                for t in range(1, last+1):
                    sm[t] = clean(((1-a)*clean(sm[t-1][None], mask[t], 0.05)[0] + a*aim[t])[None], mask[t], 0.05)[0]
                sm[last+1:] = sm[last]
                cons[li] += sm/len(variants)
                for kappa in h['kappas']:
                    theta = float(H32.theta_random_walk(kappa/(6*lam)))
                    x = sm[0].copy()
                    path = np.zeros((n_dates, A), np.float32)
                    path[0] = x
                    for t in range(1, last+1):
                        Dd = clean(drift(x[None], R[t-1])[0][None], mask[t], 0.05)[0]
                        x = clean((Dd + theta*(sm[t] - Dd))[None], mask[t], 0.05)[0]
                        path[t] = x
                    path[last+1:] = path[last]
                    actions[j] = path.astype(np.float16)
                    meta.append(dict(index=j, signal=v[0], noise=v[1], behavior_seed=v[2], lam=lam, kappa=kappa, theta=theta))
                    j += 1
            print(f'[{fold}] smoothed aims: variant {vi+1}/{len(variants)} ({(time.monotonic()-started)/60:.1f} min)', flush=True)
        actions.flush()
        del actions
        (out/'actions.tmp.npy').replace(out/'actions.npy')
        np.save(out/'consensus_aims.npy', cons.astype(np.float16))
        atomic_json(out/'teachers.json', meta)
        acts = np.load(out/'actions.npy', mmap_mode='r')
        steps = h31.test_steps(d, (f['test_start'], f['test_end']))
        rows = []
        for lam in lams:
            for kappa in h['kappas']:
                ids = [m_['index'] for m_ in meta if m_['lam'] == lam and m_['kappa'] == kappa]
                Wm = np.mean([np.asarray(acts[i][steps], np.float64) for i in ids], 0)
                row = dict(fold=fold, lam=lam, kappa=kappa, theta=float(H32.theta_random_walk(kappa/(6*lam))))
                row.update(metrics((Wm*R[steps]).sum(-1), h31.drifted_turnover(Wm, R[steps]), R[steps, -1], config['costs_bps']))
                row['turnover_per_year'] = row['mean_turnover']*252
                rows.append(row)
        pd.DataFrame(rows).to_csv(out/'teacher_benchmark.csv', index=False)
        mark_complete(out, signature, [out/'actions.npy', out/'consensus_aims.npy', out/'teachers.json', out/'teacher_benchmark.csv'],
                      seconds=time.monotonic()-started)


class DaggerDataset(H32.H2Dataset):
    """H2 dataset whose extra (DAgger) trajectories take their previous-holdings input from the
    STUDENT's executed path and their target from the teacher's trade at those holdings."""

    def __init__(self, *args, dagger_from=None, dagger_steps=None, dagger_share=0.5, **kw):
        super().__init__(*args, **kw)
        self.dagger_from = len(self.trajectories) if dagger_from is None else dagger_from
        self.dagger_steps = dagger_steps
        self.dagger_share = dagger_share

    def sample(self, teacher, step, factual=False, paired=False):
        t = self.trajectories[teacher]
        if 'executed' not in t:
            return super().sample(teacher, step, factual=factual, paired=paired)
        result = base.RepresentativeDataset.sample(self, teacher, step, factual=True)
        C = self.context_length
        begin = max(int(self.starts[step]), step-C+1)
        valid = step-begin+1
        acts = t['executed']
        prev = np.zeros((valid, self.action_dim), np.float32)
        lo = max(begin, 1)
        if lo <= step:
            w = np.asarray(acts[lo-1:step], np.float64)
            Rr = np.asarray(self.forward_returns[lo-1:step], np.float64)
            prev[lo-begin:] = (w*(1+Rr)/(1+(w*Rr).sum(-1, keepdims=True))).astype(np.float32)
        result['prev_actions'][C-valid:] = torch.from_numpy(prev)
        return result

    def evaluation_pairs(self, validation=True, count=960):
        """Validation/train-log pairs from the ORIGINAL teachers only (DAgger rows have no labels there)."""
        ends = self.val_ends if validation else self.train_ends
        n = self.dagger_from
        per_teacher = min(len(ends), max(2, int(np.ceil(count/n))))
        fractions = (np.arange(per_teacher)+.5)/per_teacher
        return [(teacher, int(ends[min(len(ends)-1, int(f*len(ends)))])) for teacher in range(n) for f in fractions]

    def training_pairs(self, seed, update, batch_size):
        n_d = len(self.trajectories) - self.dagger_from
        if n_d <= 0 or self.dagger_steps is None:
            return super().training_pairs(seed, update, batch_size)
        rng = np.random.default_rng([seed, update, 3303])
        pairs = super().training_pairs(seed, update, batch_size)
        for i in range(batch_size):
            if rng.random() < self.dagger_share:
                pairs[i] = (int(self.dagger_from + rng.integers(n_d)), int(rng.choice(self.dagger_steps)))
        return pairs


class H2SEngine(H32.H2Engine):
    """H2 engine on the smoothed-aim teachers (prep in results/<campaign>/p2h2/h2prep/<fold>)."""

    def __init__(self, config, fold, root):
        super().__init__(config, fold, Path(root)/'p2h2', True)
        self.root = Path(root)
        self.base_items = list(self.d.trajectories)

    def add_dagger(self, items, steps, share):
        d = self.d
        self.d = DaggerDataset(self.p['bundle'], self.base_items + items, d.states, self.p['codec'], d.starts, d.ends,
                               self.settings, d.options, dagger_from=len(self.base_items), dagger_steps=steps, dagger_share=share)
        self.p['dataset'] = self.d

    def evaluation(self, policy, device, destination, task, max_days=None):
        return h2_evaluate(self, policy, device, Path(destination), max_days)


@torch.no_grad()
def closed_loop(eng, policy, device, steps, lam, kappa, q_ctrl=None):
    """Student in closed loop (holdings carried across episodes) for request rows (lam, kappa).
    q_ctrl: optional dict(budget=array, eta, cap) -> extra trade-rate controller with a safe 'no trade'
    end (executed = D + q (W - D), q unclipped below zero). Returns dict of arrays."""
    cfg = eng.config
    p, d, b = eng.p, eng.d, eng.p['bundle']
    codec = p['codec']
    R_, A = len(lam), d.action_dim
    C = eng.settings['context']
    u = np.log1p(np.asarray(kappa, float))
    Hold = np.zeros((R_, A)); Hold[:, -1] = 1
    prevR = None
    rec = {k: np.zeros((R_, len(steps)), np.float32) for k in ['ret', 'turnover', 'q']}
    executed = np.zeros((R_, len(steps), A), np.float16)
    starts = d.starts[steps]
    pos = 0
    lam_norm = ((np.log10(lam) - d.normalizer.lambda_mean)/d.normalizer.lambda_std).astype(np.float32)
    q = np.ones(R_)
    chunk = cfg['runtime']['inference_batch_size']
    for start in pd.unique(starts):
        if time.monotonic() >= eng.deadline:
            raise PauseRun('Closed-loop rollout stopped (time budget or stop request).')
        ix = steps[starts == start]
        prev_seq = np.zeros((R_, len(ix), A), np.float32)
        for t, step in enumerate(ix):
            Dprev = Hold if prevR is None else drift(Hold, prevR)
            prev_seq[:, t] = Dprev
            begin = max(0, t-C+1)
            sl = ix[begin:t+1]
            L = len(sl)
            states = (d.states[sl]-d.normalizer.state_mean)/d.normalizer.state_std
            rtg = ((u - codec.mean)/codec.std).astype(np.float32)
            batch = dict(states=torch.as_tensor(np.broadcast_to(states, (R_, L, states.shape[1])).astype(np.float32)),
                         prev_actions=torch.as_tensor(prev_seq[:, begin:t+1]),
                         returns_to_go=torch.as_tensor(np.broadcast_to(rtg[:, None, None], (R_, L, 1)).copy()),
                         action_mask=torch.as_tensor(np.broadcast_to(b['tradable_mask'][sl], (R_, L, A)).astype(np.float32)),
                         attention_mask=torch.ones((R_, L)),
                         timesteps=torch.as_tensor(np.broadcast_to(sl-d.starts[sl], (R_, L)).copy()),
                         lambdas=torch.as_tensor(np.broadcast_to(lam_norm[:, None, None], (R_, L, 1)).copy()))
            W = np.zeros((R_, A))
            for a in range(0, R_, chunk):
                z = slice(a, a+chunk)
                W[z] = policy({k: v[z].to(device) for k, v in batch.items()})[:, -1].double().cpu().numpy()
            if q_ctrl is not None:
                W = Dprev + np.maximum(q, 0.0)[:, None]*(W - Dprev)
                W = clean(W, b['tradable_mask'][step], 0.05)
            Rt = np.asarray(b['forward_returns'][step], np.float64)
            turn = np.abs(W - (Hold if prevR is None else drift(Hold, prevR)))[:, :-1].sum(-1)
            col = pos+t
            rec['ret'][:, col], rec['turnover'][:, col], rec['q'][:, col] = W@Rt, turn, q
            executed[:, col] = W.astype(np.float16)
            if q_ctrl is not None:
                Lt = np.minimum(turn/(q_ctrl['budget']/252), q_ctrl['cap'])
                q = np.minimum(q - q_ctrl['eta']*(Lt-1), 1.0)
            Hold, prevR = W, Rt
        pos += len(ix)
    rec['executed'] = executed
    return rec


def h2_evaluate(eng, policy, device, destination, max_days=None):
    cfg, h = eng.config, eng.config['p2']['h2']
    d, b = eng.d, eng.p['bundle']
    steps = h31.test_steps(d, eng.window)
    max_days = max_days or cfg['runtime'].get('smoke_max_days')
    if max_days:
        steps = steps[:max_days]
    rows, recs = [], {}
    lam = np.array([l for l in cfg['train_lambdas'] for _ in h['kappas']], float)
    kap = np.array([k for _ in cfg['train_lambdas'] for k in h['kappas']], float)
    fixed = closed_loop(eng, policy, device, steps, lam, kap)
    lam_c = np.array([l for l in h['controller_lambdas'] for _ in h['turnover_budgets']], float)
    tb = np.array([t for _ in h['controller_lambdas'] for t in h['turnover_budgets']], float)
    ctrl = closed_loop(eng, policy, device, steps, lam_c, np.full(len(lam_c), max(h['kappas'])),
                       q_ctrl=dict(budget=tb, eta=h['eta_turnover'], cap=h['turnover_cap']))
    cash_ret = np.asarray(b['forward_returns'][steps, -1], np.float32)
    for j in range(len(lam)):
        row = dict(request=f'lam{lam[j]:g}_kappa{kap[j]:g}', kind='fixed', lam=lam[j], kappa=kap[j])
        row.update(metrics(fixed['ret'][j], fixed['turnover'][j], cash_ret, cfg['costs_bps']))
        row['turnover_per_year'] = row['mean_turnover']*252
        rows.append(row)
    T = len(steps)
    for j in range(len(lam_c)):
        row = dict(request=f'ctrl_lam{lam_c[j]:g}_tb{tb[j]:g}', kind='turnover_controller', lam=lam_c[j], kappa=max(h['kappas']),
                   budget=tb[j])
        row.update(metrics(ctrl['ret'][j], ctrl['turnover'][j], cash_ret, cfg['costs_bps']))
        Lt = np.minimum(ctrl['turnover'][j]/(tb[j]/252), h['turnover_cap'])
        row.update(turnover_per_year=row['mean_turnover']*252, turnover_ratio=float(Lt.mean()),
                   turnover_bound=1 + (1 + h['eta_turnover']*h['turnover_cap'])/(h['eta_turnover']*T),
                   mean_q=float(ctrl['q'][j].mean()))
        row['within_turnover_bound'] = bool(row['turnover_ratio'] <= row['turnover_bound'] + 1e-9)
        rows.append(row)
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination/'daily.npz', ret_fixed=fixed['ret'], turnover_fixed=fixed['turnover'],
                        ret_ctrl=ctrl['ret'], turnover_ctrl=ctrl['turnover'], q_ctrl=ctrl['q'], cash_return=cash_ret,
                        dates=np.array([str(x.date()) for x in pd.DatetimeIndex(d.dates)[steps]]))
    pd.DataFrame(rows).to_csv(destination/'summary.csv', index=False)
    return [destination/'daily.npz', destination/'summary.csv']


def finetune(eng, policy, device, updates, seed, folder, lr_scale=0.5):
    """Short continuation of training on the (DAgger-augmented) dataset; best validation kept."""
    from training import evaluate_loss, move
    s = eng.settings
    opt = torch.optim.AdamW(policy.parameters(), lr=s['learning_rate']*lr_scale, weight_decay=s['weight_decay'])
    best = evaluate_loss(eng, policy, device)
    best_state = {k: v.clone() for k, v in policy.state_dict().items()}
    history = [dict(update=0, validation=best)]
    every = s['validation_every']*s['batches']
    for u in range(1, updates+1):
        if time.monotonic() >= eng.deadline:
            raise PauseRun('DAgger fine-tune stopped (time budget or stop request).')
        policy.train()
        batch = move(eng.batch(seed, 10**6 + u), device)
        for g in opt.param_groups:
            g['lr'] = s['minimum_lr'] + 0.5*(s['learning_rate']*lr_scale - s['minimum_lr'])*(1+np.cos(np.pi*u/updates))
        opt.zero_grad(set_to_none=True)
        loss = eng.loss(policy, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), s['gradient_clip'])
        opt.step()
        if u % every == 0 or u == updates:
            val = evaluate_loss(eng, policy, device)
            history.append(dict(update=u, validation=val))
            if val < best:
                best, best_state = val, {k: v.clone() for k, v in policy.state_dict().items()}
    policy.load_state_dict(best_state)
    policy.eval()
    return history


def dagger(config, task, root, signature, device):
    """DAgger rounds starting from the completed 'smooth' fit of the same fold and seed."""
    h = config['p2']['h2']
    out = Path(root)/'evaluations'/task['id']
    fitdir = Path(root)/'fits'/task['id']
    with lock(fitdir/'run.lock'):
        if complete(out, signature):
            return
        base_fit = Path(root)/'fits'/task['base_fit']
        if not complete(base_fit):
            raise RuntimeError('Base (smooth) fit is not complete.')
        torch.manual_seed(task['seed'])
        eng = H2SEngine(config, task['fold'], root)
        if config['runtime'].get('smoke'):
            eng.settings = dict(eng.settings, **config['runtime']['smoke'])
        eng.loss = eng.loss_for(dict(task, loss='imitation'))
        eng.deadline = time.monotonic() + config['runtime']['max_hours']*3600
        policy = eng.policy(task).to(device)
        policy.load_state_dict(torch.load(base_fit/'best.pt', map_location='cpu', weights_only=False)['model'])
        policy.eval()
        d, b = eng.d, eng.p['bundle']
        fit_stop = d.fit_stop
        train_steps = np.arange(1, fit_stop - 1)
        if config['runtime'].get('smoke_max_days'):
            train_steps = train_steps[-config['runtime']['smoke_max_days']:]
        prep = Path(root)/'p2h2'/'h2prep'/task['fold']
        cons = np.load(prep/'consensus_aims.npy', mmap_mode='r')
        R = np.asarray(b['forward_returns'], np.float64)
        mask = np.asarray(b['tradable_mask'], float)
        lam = np.array([l for l in config['train_lambdas'] for _ in h['kappas']], float)
        kap = np.array([k for _ in config['train_lambdas'] for k in h['kappas']], float)
        items, log = [], []
        fitdir.mkdir(parents=True, exist_ok=True)
        n = len(d.dates)
        for rnd in range(h['dagger_rounds']):
            t0 = time.monotonic()
            roll = closed_loop(eng, policy, device, train_steps, lam, kap)
            for j in range(len(lam)):
                li = config['train_lambdas'].index(lam[j])
                theta = float(H32.theta_random_walk(kap[j]/(6*lam[j])))
                W = roll['executed'][j].astype(np.float64)
                label = np.zeros((n, W.shape[1]), np.float32)
                executed = np.zeros((n, W.shape[1]), np.float32)
                executed[train_steps] = W
                for k, step in enumerate(train_steps):
                    Dd = W[0] if k == 0 else drift(W[k-1][None], R[train_steps[k-1]])[0]
                    Dd = clean(Dd[None], mask[step], 0.05)[0]
                    label[step] = clean((Dd + theta*(np.asarray(cons[li, step], np.float64) - Dd))[None], mask[step], 0.05)[0]
                lab_k = np.full(n, np.log1p(kap[j]), np.float32)
                items.append(dict(id=f'dagger_r{rnd}_{j}', strategy_name='dagger', trajectory_lambda=float(lam[j]),
                                  actions=label, executed=executed, raw_rtg=lab_k.astype(np.float64), returns_to_go=lab_k,
                                  lambdas=np.full(n, lam[j], np.float32), rewards=np.zeros(n, np.float32)))
            eng.add_dagger(items, train_steps[::2], h['dagger_share'])
            hist = finetune(eng, policy, device, h['dagger_updates'], task['seed']+rnd, fitdir)
            log.append(dict(round=rnd, rollout_turnover_per_year=float(roll['turnover'].mean()*252), history=hist,
                            seconds=time.monotonic()-t0, dagger_items=len(items)))
            print(f'{task["id"]}: DAgger round {rnd+1}/{h["dagger_rounds"]} done ({(time.monotonic()-t0)/60:.1f} min)', flush=True)
        torch.save(dict(model=policy.state_dict(), rounds=len(log)), fitdir/'best.pt')
        atomic_json(fitdir/'history.json', log)
        mark_complete(fitdir, signature, [fitdir/'best.pt', fitdir/'history.json'], task=task)
        files = h2_evaluate(eng, policy, device, out)
        mark_complete(out, signature, files, task=task)
