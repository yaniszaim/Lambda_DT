"""V33 Phase 1: analyses that need no training (rebuilt V31 folds + exported V31 evaluations).

1.1  Yubo's predictions Q1-Q5 (Section 5 of the progress update):
     Q1 (data)    in TRAINING data, volatile states are followed by negative market returns (d_tr < 0);
     Q2 (models)  in volatile states the student's market beta falls as the RTG request rises iff d_tr < 0;
     Q3 (models)  adding the episode market return to the regression of achieved on requested return
                  shrinks the request coefficient;
     Q4 (data)    per state bucket, kappa_hat = N/D from the teacher bank predicts the SIGN of the realized
                  RTG effect (N = Var a + (d_tr+d_te)Cov(a,b) + d_tr d_te Var b;
                  D = Var a + 2 d_tr Cov(a,b) + d_tr^2 Var b + E[b^2] s_tr^2 + s_xi^2);
     Q5 (models)  the RTG effect falls with lambda with a log-log slope between -1 and -2.
     'Models' are the V31 walk-forward joint (lambda + RTG) Transformers, 3 seeds x 4 folds, whose
     per-request daily returns and per-episode outcomes were exported by V31.
1.2  Reliability of candidate RETURN labels on the real teacher bank, estimated before any training:
     rtg (realized return-to-go), atg (alpha-to-go: realized return minus ex-ante beta x market
     return), prt (planned return-to-go: the teacher's own forecast of its portfolio return), and
     vtg (realized variance-to-go). For each label, the predicted achieved-vs-requested slope of a
     perfect imitator = Cov(label deviation in episode e, realized-return deviation in episode e+1)
     / Var(label), with teacher deviations taken from the same-day, same-lambda teacher mean
     (risk labels use realized variance as the outcome). Bootstrap over episodes.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from runtime import atomic_json, complete, lock, mark_complete, read
import historical as h31

import rtg_data_v26 as data  # noqa: E402  (payload/legacy is on sys.path via historical)

def load_prepared(config, fold):
    """One shared cache (hist32's) so a worker never holds two prepared folds (about 1 GB each)."""
    import hist32 as H32
    return H32.load_prepared(Path(config['prep']['root'])/'prepared'/fold/'prepared.pt')


def market(b):
    """Equal-weight risky market return realized after each action session (the factor that the
    ex-ante betas are estimated against), and trailing state variables known at the decision."""
    R = np.asarray(b['forward_returns'], np.float64)[:, :-1]
    mask = np.asarray(b['tradable_mask'], np.float64)[:, :-1] > 0.5
    m = np.where(mask, R, np.nan)
    m = np.nanmean(m, 1)
    m = np.nan_to_num(m)
    past = np.r_[np.nan, m[:-1]]                       # returns known at the decision (realized by t)
    s = pd.Series(past)
    vol = (s.rolling(63, min_periods=40).std()*np.sqrt(252)).to_numpy()
    trend = s.rolling(63, min_periods=40).sum().to_numpy()
    return m, vol, trend


def buckets(dates, vol, trend, cutoff):
    train = (pd.DatetimeIndex(dates) <= pd.Timestamp(cutoff)) & np.isfinite(vol)
    q1, q2 = np.nanquantile(vol[train], [1/3, 2/3])
    tercile = np.where(vol <= q1, 0, np.where(vol <= q2, 1, 2))
    up = (trend > 0).astype(int)
    label = np.array([f"vol{t}_{'up' if u else 'down'}" for t, u in zip(tercile, up)])
    label[~np.isfinite(vol)] = 'none'
    return label, tercile, (q1, q2)


def episodes_in(d, lo, hi, horizon):
    starts = np.array([a for a in np.unique(d.starts) if d.ends[a]-a == horizon and lo <= a and d.ends[a] <= hi])
    return starts


def v31_eval(config, fold, arm, seed):
    return Path(config['v31']['export'])/'evaluations'/f'{fold}_{arm}_s{seed}'


# ----------------------------------------------------------------------------- 1.1
def yubo(config, fold, root, signature):
    out = Path(root)/'p1yubo'/fold
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        f = h31.fold_by_name(config, fold)
        p = load_prepared(config, fold)
        d, b = p['dataset'], p['bundle']
        dates = pd.DatetimeIndex(d.dates)
        m, vol, trend = market(b)
        lab, terc, vol_thr = buckets(dates, vol, trend, f['train_cutoff'])
        horizon = int(d.settings['horizon']) if hasattr(d, 'settings') else 63
        fit = d.fit_stop
        # ---- Q1: forward 63-session market return after each state, TRAINING period only.
        fwd = pd.Series(m[::-1]).rolling(horizon, min_periods=horizon).sum().to_numpy()[::-1]
        rows_q1 = []
        tr = np.arange(len(dates)) < fit - horizon
        for name in sorted(set(lab[tr]) - {'none'}) + ['volatile', 'calm', 'all']:
            sel = tr & ((lab == name) if name not in ('volatile', 'calm', 'all') else
                        ((terc == 2) if name == 'volatile' else (terc == 0) if name == 'calm' else np.ones(len(lab), bool)))
            sel &= lab != 'none'
            x = fwd[sel]
            x = x[np.isfinite(x)]
            rows_q1.append(dict(fold=fold, state=name, sessions=int(len(x)), mean_forward_63d_market=float(x.mean()) if len(x) else np.nan,
                                se_nonoverlap=float(x.std()/np.sqrt(max(len(x)/horizon, 1))) if len(x) else np.nan))
        q1 = pd.DataFrame(rows_q1)
        q1.to_csv(out/'q1_market_after_states.csv', index=False)
        d_tr_vol = float(q1.loc[q1.state == 'volatile', 'mean_forward_63d_market'].iloc[0])
        # ---- Q4: per (lambda, bucket) kappa_hat from the teacher bank (training episodes) and the
        #          realized test market drift d_te; compare with the realized RTG effect of the joint models.
        # Overlapping 63-session windows (start every `stride` sessions) so each state bucket has enough
        # windows; point estimates only (overlap makes naive standard errors too small).
        stride = config['p1']['window_stride']
        tr_starts = np.arange(64, fit - horizon, stride)
        ts_i = int(dates.searchsorted(pd.Timestamp(f['test_start'])))
        te_i = int(dates.searchsorted(pd.Timestamp(f['test_end']), side='right'))
        te_starts = np.arange(ts_i, te_i - horizon, stride)
        Mtr = np.array([m[a:a+horizon].sum() for a in tr_starts])
        Mte = np.array([m[a:a+horizon].sum() for a in te_starts])
        Btr, Bte = lab[tr_starts], lab[te_starts]
        lambdas = sorted({t['trajectory_lambda'] for t in p['teachers']})
        rows = []
        for lam in lambdas:
            members = [t for t in p['teachers'] if t['trajectory_lambda'] == lam]
            G = np.array([[np.asarray(t['rewards'][a:a+horizon], np.float64).sum() for a in tr_starts] for t in members])
            for bk in sorted(set(Btr) - {'none'}):
                e = Btr == bk
                if e.sum() < 8 or np.var(Mtr[e]) <= 0:
                    continue
                X = np.column_stack([np.ones(e.sum()), Mtr[e]])
                coef, res, *_ = np.linalg.lstsq(X, G[:, e].T, rcond=None)
                alpha, beta = coef[0], coef[1]
                resid = G[:, e].T - X@coef
                s_xi = float(resid.var(0, ddof=2).mean()) if e.sum() > 2 else np.nan
                va, vb = float(alpha.var(ddof=1)), float(beta.var(ddof=1))
                cab = float(np.cov(alpha, beta, ddof=1)[0, 1])
                d_tr, s_tr = float(Mtr[e].mean()), float(Mtr[e].var(ddof=1))
                te = Bte == bk
                d_te = float(Mte[te].mean()) if te.any() else np.nan
                N = va + (d_tr + d_te)*cab + d_tr*d_te*vb
                Dn = va + 2*d_tr*cab + d_tr**2*vb + float((beta**2).mean())*s_tr + s_xi
                N_stat = va + 2*d_tr*cab + d_tr**2*vb          # if deployment drift equals training drift
                rows.append(dict(fold=fold, lam=lam, bucket=bk, train_episodes=int(e.sum()), test_episodes=int(te.sum()),
                                 var_alpha=va, var_beta=vb, cov_alpha_beta=cab, d_tr=d_tr, d_te=d_te, sigma2_tr=s_tr,
                                 sigma2_xi=s_xi, mean_beta2=float((beta**2).mean()), N=N, D=Dn, kappa_hat=N/Dn if Dn > 0 else np.nan,
                                 kappa_stationary=N_stat/Dn if Dn > 0 else np.nan,
                                 hurts_predicted=bool(N < 0) if np.isfinite(N) else None))
        k = pd.DataFrame(rows)
        # Realized RTG effect: episode outcome difference between goal 0.9 and goal 0.1 requests.
        eff = []
        for seed in config['v31']['seeds']:
            ev = v31_eval(config, fold, 'tf_joint', seed)
            if not (ev/'episodes.csv').exists():
                continue
            ep = pd.read_csv(ev/'episodes.csv')
            ep = ep[np.isin(np.round(ep.lambda_value, 6), np.round(config['train_lambdas'], 6))]
            for (lam, start), g in ep.groupby(['lambda_value', 'episode_start']):
                hi_, lo_ = g[g.goal_fraction == 0.9], g[g.goal_fraction == 0.1]
                if len(hi_) and len(lo_):
                    ix = int(dates.searchsorted(pd.Timestamp(start)))
                    eff.append(dict(seed=seed, lam=lam, episode_start=start, bucket=lab[ix],
                                    effect=float(hi_.achieved.iloc[0] - lo_.achieved.iloc[0]),
                                    request_gap=float(hi_.requested.iloc[0] - lo_.requested.iloc[0]),
                                    market=float(m[ix:d.ends[ix]].sum())))
        eff = pd.DataFrame(eff)
        eff.to_csv(out/'q4_realized_episode_effects.csv', index=False)
        if len(eff) and len(k):
            agg = eff.groupby(['lam', 'bucket']).agg(realized_effect=('effect', 'mean'), request_gap=('request_gap', 'mean'),
                                                     n=('effect', 'size')).reset_index()
            k = k.merge(agg, on=['lam', 'bucket'], how='left')
            k['predicted_gain'] = k['kappa_hat']*k['request_gap']
            k['sign_match'] = np.where(k['realized_effect'].notna() & k['N'].notna(),
                                       np.sign(k['N']) == np.sign(k['realized_effect']), np.nan)
        k.to_csv(out/'q4_kappa_by_bucket.csv', index=False)
        # ---- Q2, Q3, Q5 on the joint models' exported daily returns and episodes.
        rows2, rows3, rows5 = [], [], []
        steps = h31.test_steps(d, (f['test_start'], f['test_end']))
        for seed in config['v31']['seeds']:
            ev = v31_eval(config, fold, 'tf_joint', seed)
            if not (ev/'daily.npz').exists():
                continue
            z = np.load(ev/'daily.npz')
            reqs = read(ev/'requests.json')
            ev_dates = pd.DatetimeIndex(z['dates'])
            ix = dates.get_indexer(ev_dates)
            if (ix < 0).any() or not np.array_equal(ix, steps[:len(ix)]):
                raise ValueError('Evaluation dates do not align with the rebuilt fold.')
            mt = m[ix]
            volatile = terc[ix] == 2
            trained = set(np.round(config['train_lambdas'], 6))
            for j, rq in enumerate(reqs):
                if rq.get('fraction') is None or round(rq['lam'], 6) not in trained:
                    continue
                r = z['ret'][j].astype(float)
                for name, sel in [('volatile', volatile), ('other', ~volatile), ('all', np.ones(len(r), bool))]:
                    if sel.sum() > 20 and mt[sel].var() > 0:
                        bt = float(np.cov(r[sel], mt[sel])[0, 1]/mt[sel].var(ddof=1))
                        rows2.append(dict(fold=fold, seed=seed, lam=rq['lam'], goal=rq['fraction'], state=name, beta=bt,
                                          days=int(sel.sum())))
            ep = pd.read_csv(ev/'episodes.csv')
            ep = ep[np.isin(np.round(ep.lambda_value, 6), np.round(config['train_lambdas'], 6))]
            ep['market'] = [m[int(dates.searchsorted(pd.Timestamp(s))):d.ends[int(dates.searchsorted(pd.Timestamp(s)))]].sum()
                            for s in ep.episode_start]
            for lam, g in ep.groupby('lambda_value'):
                y, x1, x2 = g.achieved.to_numpy(), g.requested.to_numpy(), g.market.to_numpy()
                if len(g) < 6 or x1.var() <= 0:
                    continue
                b1 = np.linalg.lstsq(np.column_stack([np.ones(len(y)), x1]), y, rcond=None)[0][1]
                b2 = np.linalg.lstsq(np.column_stack([np.ones(len(y)), x1, x2]), y, rcond=None)[0][1]
                rows3.append(dict(fold=fold, seed=seed, lam=lam, coef_request=b1, coef_request_with_market=b2,
                                  shrinks=bool(abs(b2) < abs(b1)), episodes=int(g.episode_start.nunique())))
                hi_ = g[g.goal_fraction == 0.9].set_index('episode_start').achieved
                lo_ = g[g.goal_fraction == 0.1].set_index('episode_start').achieved
                e_ = (hi_ - lo_).dropna()
                rows5.append(dict(fold=fold, seed=seed, lam=lam, rtg_effect=float(e_.mean()), episodes=int(len(e_))))
        q2 = pd.DataFrame(rows2)
        if len(q2):
            sl = []
            for (seed, lam, state), g in q2.groupby(['seed', 'lam', 'state']):
                if g.goal.nunique() >= 2:
                    sl.append(dict(fold=fold, seed=seed, lam=lam, state=state,
                                   beta_slope_on_goal=float(np.polyfit(g.goal, g.beta, 1)[0]),
                                   d_tr_volatile=d_tr_vol))
            q2s = pd.DataFrame(sl)
            q2s['prediction_holds'] = np.where(q2s.state == 'volatile',
                                               (q2s.beta_slope_on_goal < 0) == (q2s.d_tr_volatile < 0), np.nan)
        else:
            q2s = pd.DataFrame()
        q2.to_csv(out/'q2_beta_by_request.csv', index=False)
        q2s.to_csv(out/'q2_beta_slopes.csv', index=False)
        pd.DataFrame(rows3).to_csv(out/'q3_market_control.csv', index=False)
        pd.DataFrame(rows5).to_csv(out/'q5_effect_by_lambda.csv', index=False)
        atomic_json(out/'states.json', dict(vol_terciles=[float(x) for x in vol_thr],
                                            d_tr_volatile=d_tr_vol, horizon=horizon))
        files = [out/x for x in ['q1_market_after_states.csv', 'q4_kappa_by_bucket.csv', 'q4_realized_episode_effects.csv',
                                 'q2_beta_by_request.csv', 'q2_beta_slopes.csv', 'q3_market_control.csv',
                                 'q5_effect_by_lambda.csv', 'states.json']]
        mark_complete(out, signature, files)


# ----------------------------------------------------------------------------- 1.2
def variant_forecasts(b, variant):
    return data.causal_forecasts(b, variant['signal'], variant['noise'], variant['behavior_seed'])


def label_series(p, kinds=('rtg', 'atg', 'prt', 'vtg')):
    """Daily per-teacher increments of each label (sum over an episode = the episode label)."""
    b = p['bundle']
    m, _, _ = market(b)
    beta = np.asarray(b['ex_ante_factor_beta'], np.float64)
    out = {k: [] for k in kinds}
    cache = {}
    for t in p['teachers']:
        w = np.asarray(t['actions'], np.float64)
        r = np.asarray(t['rewards'], np.float64)
        if 'rtg' in kinds:
            out['rtg'].append(r)
        if 'vtg' in kinds:
            out['vtg'].append(r*r)
        if 'atg' in kinds:
            out['atg'].append(r - (w*beta).sum(-1)*m)
        if 'prt' in kinds:
            v = t['variant']
            key = (v['signal'], v['noise'], v['behavior_seed'])
            if key not in cache:
                cache.clear()
                cache[key] = variant_forecasts(b, v)
            out['prt'].append((w*cache[key]).sum(-1)/252)
    return {k: np.array(v) for k, v in out.items()}


def episode_sums(x, starts, ends):
    return np.stack([x[:, a:ends[a]].sum(1) for a in starts], 1)


def slopes(L, Y, lam_of, groups, pairs):
    """P2-consistent predicted achieved-vs-requested slopes for one label.
    Numerator: within-episode, within-lambda teacher deviations of the label times the outcome
    deviation in the SAME episode (intent labels: the plan is set before the outcome) and in the NEXT
    episode (outcome labels: only skill that persists can be selected). Denominator: the label's total
    variance within its lambda group (market moves included), as in rho = s_f^2/(s_f^2+s_m^2+s_e^2)."""
    num_same = num_next = tot = 0.0
    for g in groups:
        idx = np.flatnonzero(lam_of == g)
        DL = L[idx] - L[idx].mean(0, keepdims=True)
        DY = Y[idx] - Y[idx].mean(0, keepdims=True)
        a, b = pairs[:, 0], pairs[:, 1]
        num_same += (DL[:, a]*DY[:, a]).sum()
        num_next += (DL[:, a]*DY[:, b]).sum()
        tot += ((L[idx][:, a] - L[idx][:, a].mean())**2).sum()
    return (num_same/tot, num_next/tot) if tot > 0 else (np.nan, np.nan)


PRIMARY = {'rtg': 'next', 'atg': 'next', 'vtg': 'next', 'prt': 'same'}


def labels(config, fold, root, signature):
    out = Path(root)/'p1labels'/fold
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        p = load_prepared(config, fold)
        d = p['dataset']
        horizon = 63
        starts = episodes_in(d, 0, d.fit_stop, horizon)
        S = label_series(p)
        lam_of = np.array([t['trajectory_lambda'] for t in p['teachers']])
        groups = sorted(set(lam_of))
        E = {k: episode_sums(v, starts, d.ends) for k, v in S.items()}
        n_ep = len(starts)
        pairs = np.column_stack([np.arange(n_ep-1), np.arange(1, n_ep)])
        rng = np.random.default_rng(0)
        rows = []
        for k in ['rtg', 'atg', 'prt', 'vtg']:
            Y = E['vtg'] if k == 'vtg' else E['rtg']
            same, nxt = slopes(E[k], Y, lam_of, groups, pairs)
            boots = np.array([slopes(E[k], Y, lam_of, groups, pairs[rng.integers(0, len(pairs), len(pairs))])
                              for _ in range(config['p1']['bootstrap'])])
            j = 0 if PRIMARY[k] == 'same' else 1
            common = np.mean([E[k][lam_of == g].mean(0).var()/max(E[k][lam_of == g].var(), 1e-30) for g in groups])
            rows.append(dict(fold=fold, label=k, outcome='variance' if k == 'vtg' else 'return', episodes=int(n_ep),
                             primary=PRIMARY[k], predicted_slope=float([same, nxt][j]),
                             slope_lo90=float(np.nanquantile(boots[:, j], .05)), slope_hi90=float(np.nanquantile(boots[:, j], .95)),
                             slope_same_episode=float(same), slope_next_episode=float(nxt), common_share=float(common)))
        pd.DataFrame(rows).to_csv(out/'label_reliability.csv', index=False)
        mark_complete(out, signature, [out/'label_reliability.csv'])


def gate(config, root, signature):
    """Pre-registered go/no-go for the real-data return-command fits (Phase 2.3)."""
    out = Path(root)/'p1gate'
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        frames = [pd.read_csv(Path(root)/'p1labels'/f['name']/'label_reliability.csv') for f in config['folds']]
        t = pd.concat(frames)
        rule = config['p2']['return_command']['gate']
        decision = {}
        for label in config['p2']['return_command']['labels']:
            x = t[t.label == label]
            rtg = t[t.label == 'rtg']
            pooled = float(x.predicted_slope.mean())
            pooled_lo = float(x.slope_lo90.mean())
            go = bool(pooled_lo > rule['min_lower_bound'] and pooled >= rule['min_ratio_to_rtg']*max(float(rtg.predicted_slope.mean()), 1e-6))
            decision[label] = dict(go=go, pooled_predicted_slope=pooled, pooled_lo90=pooled_lo,
                                   rtg_pooled_predicted_slope=float(rtg.predicted_slope.mean()))
        atomic_json(out/'decision.json', dict(rule=rule, decision=decision,
                                              note='Decided from training-period teacher data only, before any return-command fit.'))
        mark_complete(out, signature, [out/'decision.json'])
