"""Deployable goal-budget rollouts and paired evidence for V26.

No achieved future RTG is ever passed into a rollout. Targets and support ranges
come only from training labels; transforms are re-applied to the remaining budget.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import rtg_data_v26 as data
from metrics import compute_performance_metrics, compute_policy_diagnostics


def scenarios(full=False):
    grid = data.GRID if full else [.05, 1., 20.]
    quantiles = [.1, .25, .5, .75, .9] if full else [.1, .5, .9]
    rows = [dict(lambda_value=lam, quantile=q, request_type='within_lambda')
            for lam in grid for q in quantiles]
    # Only these rows compare lambda at a common NUMERICAL return budget.
    rows += [dict(lambda_value=lam, quantile=.5, request_type='common_budget') for lam in grid]
    return rows


def period_indices(prepared, settings, validation):
    d = prepared['dataset']
    if validation: return np.arange(d.val_start, d.val_stop)
    dates = d.dates
    lo = dates.searchsorted(pd.Timestamp(settings['development_start']))
    hi = dates.searchsorted(pd.Timestamp(settings['development_end']), side='right')-1
    if hi <= lo: raise ValueError('Development interval has no complete forward-return observations.')
    return np.arange(lo, hi)


def model_batch(prepared, steps, goals, lambdas):
    d = prepared['dataset']; codec = prepared['codec']; b = prepared['bundle']
    size, length = goals.shape
    states = (d.states[steps]-d.normalizer.state_mean)/d.normalizer.state_std
    encoded = np.stack([codec.encode(goals[i], steps, lam) for i,lam in enumerate(lambdas)])
    raw = np.broadcast_to(np.asarray(lambdas)[:,None,None], (size,length,1)).copy()
    values = dict(states=np.broadcast_to(states, (size,*states.shape)).copy(),
        prev_actions=np.zeros((size,length,d.action_dim), np.float32),
        returns_to_go=((encoded[:,:,None]-codec.mean)/codec.std).astype(np.float32),
        action_mask=np.broadcast_to(b['tradable_mask'][steps], (size,length,d.action_dim)).copy(),
        attention_mask=np.ones((size,length),np.float32),
        timesteps=np.broadcast_to(steps-d.starts[steps], (size,length)).copy(),
        lambdas=((np.log10(raw)-d.normalizer.lambda_mean)/d.normalizer.lambda_std).astype(np.float32),
        raw_lambdas=raw.astype(np.float32))
    return {k:torch.as_tensor(v) for k,v in values.items()}


def goal_increment(mode, rewards, weights, bundle, step, lambdas):
    if mode == 'log':
        if np.any(rewards <= -1): raise FloatingPointError('Nonpositive wealth in log rollout.')
        return np.log1p(rewards)
    if mode == 'excess':
        eq = data.fixed_cash(bundle['tradable_mask'][step:step+1], bundle['tradable_mask'][step:step+1])[0]
        return rewards-np.dot(eq, bundle['forward_returns'][step])
    if mode == 'utility':
        risk = (weights*weights*bundle['ex_ante_idiosyncratic_variance'][step]).sum(-1)
        risk += float(np.asarray(bundle['ex_ante_factor_variance'][step]).reshape(-1)[0])*(
            weights*bundle['ex_ante_factor_beta'][step]).sum(-1)**2
        return rewards-6*np.asarray(lambdas)*risk/252
    return rewards


@torch.no_grad()
def rollout(policy, prepared, settings, sweep, validation=True):
    d = prepared['dataset']; b = prepared['bundle']; codec = prepared['codec']
    indices = period_indices(prepared, settings, validation)
    count, n, assets = len(sweep), len(indices), d.action_dim
    weights = np.empty((count,n,assets), np.float32)
    rewards = np.empty((count,n), np.float32); goals = rewards.copy()
    increments = rewards.copy(); requested = rewards.copy(); support = np.zeros((count,n),bool)
    lambdas = np.array([s['lambda_value'] for s in sweep])
    remaining = np.zeros(count); rates = np.zeros(count)
    available = np.ones(count, bool); episode_rows = []; episode_start = 0
    policy.eval()
    for t, step in enumerate(indices):
        reset = t == 0 or d.starts[step] != d.starts[indices[t-1]]
        if reset:
            episode_start = t
            for i,s in enumerate(sweep):
                target = codec.target(s['lambda_value'], codec.horizons[step], s['quantile'], s['request_type']=='common_budget')
                available[i] = np.isfinite(target)
                # Unsupported common-budget paths are explicitly marked, not reported as evidence.
                remaining[i] = target if available[i] else codec.target(s['lambda_value'], codec.horizons[step], .5)
                rates[i] = remaining[i]/codec.horizons[step]
        goals[:,t] = remaining; requested[:,t] = rates*codec.horizons[indices[episode_start]]
        for i,lam in enumerate(lambdas):
            pool = codec.pool(lam, codec.horizons[step])
            support[i,t] = available[i] and float(pool.min()) <= remaining[i] <= float(pool.max())
        start = max(episode_start, t-d.context_length+1)
        for a in range(0,count,8):
            z = min(count,a+8)
            batch = model_batch(prepared, indices[start:t+1], goals[a:z,start:t+1], lambdas[a:z])
            weights[a:z,t] = policy(batch)[:,-1].numpy()
        w = weights[:,t]; mask = b['tradable_mask'][step]
        if not np.isfinite(w).all() or np.max(np.abs(w.sum(-1)-1)) > 1e-5:
            raise FloatingPointError('Invalid portfolio weights in rollout.')
        if np.any(w < -1e-7) or np.max(np.abs(w*(1-mask))) > 1e-7:
            raise FloatingPointError('Portfolio violates tradability/long-only constraints.')
        rewards[:,t] = np.sum(w*b['forward_returns'][step], axis=-1)
        increments[:,t] = goal_increment(codec.mode, rewards[:,t], w, b, step, lambdas)
        if codec.mode == 'expected':
            # Expected-return command: hold rate, not a fictitious realized-return recurrence.
            remaining = rates*np.maximum(codec.horizons[step]-1, 0)
        else: remaining -= increments[:,t]
        end = t == n-1 or d.starts[indices[t+1]] != d.starts[step]
        if end:
            for i,s in enumerate(sweep):
                achieved = float(increments[i,episode_start:t+1].sum())
                target = float(requested[i,episode_start])
                episode_rows.append(dict(s, scenario=i, episode_start=str(d.dates[indices[episode_start]].date()),
                    episode_end=str(d.dates[step].date()), sessions=t-episode_start+1,
                    requested=target, achieved=achieved, error=achieved-target,
                    common_budget_available=bool(available[i]),
                    complete_horizon=bool(t-episode_start+1 == codec.horizons[indices[episode_start]])))
    return dict(indices=indices, weights=weights, returns=rewards, goals=goals,
                goal_increments=increments, support=support, episodes=pd.DataFrame(episode_rows))


def performance(returns):
    series = pd.Series(returns)
    result = compute_performance_metrics(series)
    result['legacy_cagr_over_vol'] = result['sharpe']
    rf = (1.02**(1/252)-1)
    std = float(series.std(ddof=0))
    result['sharpe'] = float((series.mean()-rf)/max(std,1e-12)*np.sqrt(252))
    wealth = np.r_[1., np.cumprod(1+np.asarray(returns))]
    result['max_drawdown'] = float(np.min(wealth/np.maximum.accumulate(wealth)-1))
    return result


def summarize_rollout(result, sweep, prepared):
    d = prepared['dataset']; b = prepared['bundle']; rows = []; yearly = []
    dates = d.dates[result['indices']]
    for i,s in enumerate(sweep):
        w = result['weights'][i]; r = result['returns'][i]
        episodes = result['episodes'].query('scenario == @i')
        eligible = episodes.common_budget_available.all()
        complete = episodes[episodes.complete_horizon]
        frame = pd.DataFrame(w,index=dates,columns=b['permnos'])
        rows.append(dict(s, scenario=i, **performance(r), **compute_policy_diagnostics(frame),
            support_fraction=float(result['support'][i].mean()), common_budget_available=bool(eligible),
            goal_rmse=float(np.sqrt(np.mean(complete.error**2))) if len(complete) else np.nan,
            mean_requested=float(complete.requested.mean()) if len(complete) else np.nan,
            mean_achieved=float(complete.achieved.mean()) if len(complete) else np.nan,
            turnover_definition='L1 target-weight change, excludes drift/costs',
            support_definition='training lambda/horizon range, NOT full conditional-state support'))
        for year in sorted(set(dates.year)):
            yearly.append(dict(s, scenario=i, year=int(year), **performance(r[dates.year==year])))
    return pd.DataFrame(rows), pd.DataFrame(yearly)


@torch.no_grad()
def fixed_state_probes(policy, prepared, samples=12):
    d = prepared['dataset']; codec = prepared['codec']; rows = []
    chosen = d.val_ends[np.linspace(0,len(d.val_ends)-1,min(samples,len(d.val_ends)),dtype=int)]
    teacher = 0
    for step in chosen:
        begin = max(int(d.starts[step]), step-d.context_length+1)
        steps = np.arange(begin,step+1)
        factual = d.trajectories[teacher]['raw_rtg'][steps]
        for common in [False, True]:
            for lam in [.05,1.,20.]:
                for q in [.1,.5,.9]:
                    target = codec.target(lam, codec.horizons[step], q, common)
                    if not np.isfinite(target): continue
                    if codec.mode == 'expected': goals = target*codec.horizons[steps]/codec.horizons[step]
                    else:
                        # A constant offset preserves G_u-G_(u+1)=r_(u+1) in history.
                        goals = factual+(target-factual[-1])
                    batch = model_batch(prepared,steps,goals[None,:],[lam])
                    w = policy(batch)[0,-1].numpy(); b = prepared['bundle']
                    risk = float(np.sum(w*w*b['ex_ante_idiosyncratic_variance'][step]) +
                        float(np.asarray(b['ex_ante_factor_variance'][step]).reshape(-1)[0])*
                        np.sum(w*b['ex_ante_factor_beta'][step])**2)
                    rows.append(dict(date=str(d.dates[step].date()), lambda_value=lam, quantile=q,
                        common_budget=common, target=target, forecast_risk=risk,
                        forecast_return=float(np.dot(w,b['ex_ante_expected_returns'][step])), weights=w.tolist()))
    return pd.DataFrame(rows)


def sensitivity_table(frame, threshold=.005):
    rows = []
    for (study,seed,period,lam), g in frame[frame.request_type=='within_lambda'].groupby(
            ['study','seed','period','lambda_value']):
        g = g.sort_values('quantile'); y = g.annualized_return.to_numpy()
        delta = float(y[-1]-y[0]); differences = np.diff(y)
        rows.append(dict(study=study,seed=seed,period=period,lambda_value=lam,
            endpoint_return_gap=delta, return_effect_above_threshold=bool(delta>=threshold),
            adjacent_positive_fraction=float(np.mean(differences>1e-5)),
            flat=bool(np.ptp(y)<1e-5), minimum_support_fraction=float(g.support_fraction.min())))
    return pd.DataFrame(rows)


def paired_bootstrap(lo, hi, resamples=500, block=21, seed=26):
    lo, hi = np.asarray(lo), np.asarray(hi)
    if lo.shape != hi.shape: raise ValueError('Paired bootstrap needs identical dates.')
    rng = np.random.default_rng(seed); n = len(lo); stats = []
    for _ in range(resamples):
        starts = rng.integers(0,n,size=int(np.ceil(n/block)))
        ix = ((starts[:,None]+np.arange(block))%n).ravel()[:n]
        a, b = performance(lo[ix]), performance(hi[ix])
        stats.append([b['annualized_return']-a['annualized_return'],
                      b['annualized_volatility']-a['annualized_volatility']])
    q = np.quantile(stats,[.025,.975],axis=0)
    return dict(return_low=float(q[0,0]), return_high=float(q[1,0]),
                volatility_low=float(q[0,1]), volatility_high=float(q[1,1]), block=block,
                limitation='Conditional on selected model/period; not selection-adjusted or independent market replication.')


def probe_geometry(frame):
    """Local finite-difference evidence; not a causal or global monotonicity proof."""
    rows=[]
    for date,one in frame.groupby('date'):
        directional={}
        local=one[~one.common_budget.astype(bool)]
        for lam,g in local.groupby('lambda_value'):
            g=g.sort_values('quantile');lo,hi=g.iloc[0],g.iloc[-1]
            w0=np.asarray(lo.weights);w1=np.asarray(hi.weights)
            delta=float(hi.target-lo.target)
            vector=np.array([hi.forecast_return-lo.forecast_return,
                np.sqrt(hi.forecast_risk)-np.sqrt(lo.forecast_risk)])
            directional[lam]=vector
            rows.append(dict(date=date,axis='rtg',held_constant=lam,delta_input=delta,
                action_l1=float(np.abs(w1-w0).sum()),forecast_return_delta=vector[0],
                forecast_volatility_delta=vector[1],response_norm=float(np.linalg.norm(vector))))
        common=one[one.common_budget.astype(bool)&np.isclose(one['quantile'],.5)].sort_values('lambda_value')
        if len(common)>1:
            lo,hi=common.iloc[0],common.iloc[-1]
            if not np.isclose(lo.target,hi.target):raise ValueError('Lambda probe did not hold numerical RTG fixed.')
            vector=np.array([hi.forecast_return-lo.forecast_return,
                np.sqrt(hi.forecast_risk)-np.sqrt(lo.forecast_risk)])
            rtg_vector=directional.get(1.,np.zeros(2));den=np.linalg.norm(vector)*np.linalg.norm(rtg_vector)
            rows.append(dict(date=date,axis='lambda',held_constant=float(lo.target),
                delta_input=float(np.log(hi.lambda_value/lo.lambda_value)),
                action_l1=float(np.abs(np.asarray(hi.weights)-np.asarray(lo.weights)).sum()),
                forecast_return_delta=vector[0],forecast_volatility_delta=vector[1],
                response_norm=float(np.linalg.norm(vector)),
                two_axis_direction_cosine=float(np.dot(vector,rtg_vector)/den) if den>1e-12 else np.nan,
                caveat='Return/volatility finite differences at sampled fixed states; not independent risk/return guarantees.'))
    return pd.DataFrame(rows)
