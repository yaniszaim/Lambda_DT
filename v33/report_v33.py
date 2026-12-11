"""V33 report: reads completed task outputs only; every section is skipped if its inputs are missing.
Not part of the campaign signature (can be revised and re-run at any time): python report_v33.py"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def _read_all(pattern_dir, name):
    frames = []
    for p in sorted(Path(pattern_dir).glob(f'*/{name}')):
        try:
            frames.append(pd.read_csv(p))
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _sharpe(x):
    s = x.std(ddof=1)
    return x.mean()/s*np.sqrt(252) if s > 0 else np.nan


def report(config, root):
    root = Path(root)
    out = root/'report'
    out.mkdir(parents=True, exist_ok=True)
    S = {}
    md = ['# V33 results (auto-generated)', '']

    # ------------------------------------------------------------------ Phase 0
    b2 = _read_all(root/'p0b2', 'summary.csv')
    if len(b2):
        t = b2[b2.window == 'test']
        b2.to_csv(out/'p0_b2_all.csv', index=False)
        g = t[t.within_guarantee.notna()].groupby(['clipped', 'loss'])['within_guarantee'].agg(['mean', 'size']).reset_index()
        g.to_csv(out/'p0_guarantee_rates.csv', index=False)
        S['p0_guarantee'] = g.to_dict('records')
        perf = t.groupby(['mode', 'loss', 'budget', 'clipped'])[['sharpe_net5bp', 'ann_vol', 'max_drawdown', 'mean_cash', 'mean_loss']].mean().reset_index()
        perf.to_csv(out/'p0_controller_performance.csv', index=False)
        md += ['## Phase 0.1 controllers (real data, test windows)', g.to_string(index=False), '']
    a1 = _read_all(root/'p0a1', 'summary.csv')
    if len(a1):
        x = a1.groupby(['lookup', 'horizon', 'goal'])[['hit_dp_exposure', 'predicted_hit_dp', 'hit_full', 'hit_matched_constant', 'hit_dp_lambda']].mean().reset_index()
        x.to_csv(out/'p0_a1_fixed.csv', index=False)
        S['p0_a1'] = x.to_dict('records')
        md += ['## Phase 0.2 goal scheduler, fixed lookup vs V32 round-up', x.round(3).to_string(index=False), '']
    sel = root/'p0select'/'summary.csv'
    if sel.exists():
        s = pd.read_csv(sel)
        x = s.groupby('protocol')[['sharpe_net5bp', 'ew_sharpe_net', 'sharpe_minus_ew', 'sharpe_minus_ew_lo', 'sharpe_minus_ew_hi',
                                   'cagr_net5bp', 'turnover_per_year']].mean().reset_index()
        x.to_csv(out/'p0_selection.csv', index=False)
        S['p0_selection'] = x.to_dict('records')
        md += ['## Phase 0.4 selection protocols (test 2017-2024, mean over models)', x.round(3).to_string(index=False), '']
    aud = root/'p0audit'/'summary.csv'
    if aud.exists():
        a = pd.read_csv(aud)
        S['p0_audit'] = a.to_dict('records')
        md += ['## Phase 0.5 data audit (CRSP exits inside test windows)', a.round(4).to_string(index=False), '']
    if (root/'p0audit_ciz'/'note.json').exists():
        S['p0_audit_ciz'] = json.loads((root/'p0audit_ciz'/'note.json').read_text())
        md += ['CIZ 2024 overlap: ' + json.dumps(S['p0_audit_ciz']), '']

    # ------------------------------------------------------------------ simulator
    sim = root/'sim'
    rows_sb, rows_sd = [], []
    for p in sorted(sim.glob('*/result.json')) if sim.exists() else []:
        r = json.loads(p.read_text())
        if 'rows' in r:
            rows_sb += [dict(x, task=r['task']) for x in r['rows'] if x.get('mode') != 'frontier']
        else:
            rows_sd.append(r)
    if rows_sb:
        sb = pd.DataFrame(rows_sb)
        sb.to_csv(out/'sim_sb.csv', index=False)
        g = sb.groupby(['family', 'mode'])['within_guarantee'].mean().reset_index()
        perf = sb.groupby(['regime', 'family', 'budget_multiple', 'mode'])[['sharpe', 'ann_return', 'rms_vol']].mean().reset_index()
        perf.to_csv(out/'sim_sb_performance.csv', index=False)
        S['sim_sb_guarantee'] = g.to_dict('records')
        md += ['## Simulator S-B with the fixed controller (share of runs within the bound)', g.round(3).to_string(index=False), '']
    if rows_sd:
        sd = pd.DataFrame(rows_sd)
        sd.to_csv(out/'sim_sd2_q6.csv', index=False)
        d2 = sd[sd.task.str.startswith('sim_sd2')]
        if len(d2):
            cells = d2.groupby(['label', 'alpha_sd', 'factor_vol', 'horizon'])[['slope', 'rho_true']].mean().reset_index()
            cells.to_csv(out/'sim_sd2_cells.csv', index=False)
            fits = []
            for lab, g in cells.groupby('label'):
                ok = g.dropna(subset=['slope', 'rho_true'])
                if len(ok) >= 3 and ok.rho_true.std() > 0:
                    b = np.polyfit(ok.rho_true, ok.slope, 1)
                    fits.append(dict(label=lab, cells=len(ok), rho_min=ok.rho_true.min(), rho_max=ok.rho_true.max(),
                                     mean_slope=ok.slope.mean(), mean_rho=ok.rho_true.mean(),
                                     within_label_corr=float(np.corrcoef(ok.rho_true, ok.slope)[0, 1]),
                                     fit_slope=float(b[0]), fit_intercept=float(b[1])))
            fits = pd.DataFrame(fits)
            fits.to_csv(out/'sim_sd2_within_label.csv', index=False)
            S['sim_sd2'] = fits.to_dict('records')
            md += ['## Simulator S-D2: slope vs rho WITHIN each label', fits.round(3).to_string(index=False), '']
        q6 = sd[sd.task.str.startswith('sim_q6')]
        if len(q6):
            g = q6.groupby(['label', 'd_tr', 'd_te', 'dispersion'])[['slope', 'q6_N']].mean().reset_index()
            g.to_csv(out/'sim_q6_cells.csv', index=False)
            match = q6.dropna(subset=['q6_N']).assign(m=lambda x: np.sign(x.q6_N) == np.sign(x.slope)).groupby('label').m.mean()
            dep = g.groupby('label').slope.agg(['std', 'min', 'max'])
            S['sim_q6'] = dict(sign_match=match.to_dict(), slope_spread=dep.to_dict('index'))
            md += ['## Q6 (simulator): sign of the RTG slope vs the hyperbola rule; regime dependence', g.round(4).to_string(index=False),
                   f'sign match: {match.round(3).to_dict()}', '']

    # ------------------------------------------------------------------ Phase 1
    ys = root/'p1yubo'
    if ys.exists():
        q1 = _read_all(ys, 'q1_market_after_states.csv')
        if len(q1):
            q1.to_csv(out/'p1_q1.csv', index=False)
            v = q1[q1.state.isin(['volatile', 'calm', 'all'])].pivot(index='fold', columns='state', values='mean_forward_63d_market')
            S['p1_q1'] = v.reset_index().to_dict('records')
            md += ['## Q1: forward 63-day market return after states (training periods)', v.round(4).to_string(), '']
        q2 = _read_all(ys, 'q2_beta_slopes.csv')
        if len(q2):
            v = q2[q2.state == 'volatile']
            S['p1_q2'] = dict(cells=int(len(v)), share_prediction_holds=float(v.prediction_holds.mean()),
                              mean_beta_slope=float(v.beta_slope_on_goal.mean()))
            md += ['Q2: ' + json.dumps(S['p1_q2']), '']
        q3 = _read_all(ys, 'q3_market_control.csv')
        if len(q3):
            S['p1_q3'] = dict(cells=int(len(q3)), share_shrinks=float(q3.shrinks.mean()),
                              mean_abs_coef=float(q3.coef_request.abs().mean()), mean_abs_coef_with_market=float(q3.coef_request_with_market.abs().mean()))
            md += ['Q3: ' + json.dumps(S['p1_q3']), '']
        q4 = _read_all(ys, 'q4_kappa_by_bucket.csv')
        if len(q4) and 'sign_match' in q4:
            v = q4.dropna(subset=['sign_match', 'realized_effect'])
            c = float(np.corrcoef(v.predicted_gain, v.realized_effect)[0, 1]) if len(v) > 2 else np.nan
            S['p1_q4'] = dict(cells=int(len(v)), sign_match=float(v.sign_match.mean()) if len(v) else np.nan,
                              corr_predicted_realized=c, share_kappa_negative=float((q4.kappa_hat < 0).mean()),
                              median_kappa=float(q4.kappa_hat.median()))
            q4.to_csv(out/'p1_q4.csv', index=False)
            md += ['Q4: ' + json.dumps(S['p1_q4']), '']
        q5 = _read_all(ys, 'q5_effect_by_lambda.csv')
        if len(q5):
            m = q5.groupby('lam').rtg_effect.apply(lambda x: x.abs().mean()).reset_index()
            m = m[m.rtg_effect > 0]
            slope = float(np.polyfit(np.log(m.lam), np.log(m.rtg_effect), 1)[0]) if len(m) >= 3 else np.nan
            S['p1_q5'] = dict(loglog_slope=slope, effect_by_lambda=m.to_dict('records'))
            md += ['Q5: ' + json.dumps(dict(loglog_slope=slope)), '']
    lr = _read_all(root/'p1labels', 'label_reliability.csv')
    if len(lr):
        lr.to_csv(out/'p1_label_reliability.csv', index=False)
        x = lr.groupby('label')[['predicted_slope', 'slope_lo90', 'slope_hi90', 'slope_same_episode', 'slope_next_episode', 'common_share']].mean().reset_index()
        S['p1_labels'] = x.to_dict('records')
        md += ['## Phase 1.2 label reliability (real teacher bank, mean over folds)', x.round(4).to_string(index=False), '']
    if (root/'p1gate'/'decision.json').exists():
        S['p1_gate'] = json.loads((root/'p1gate'/'decision.json').read_text())['decision']
        md += ['Gate: ' + json.dumps({k: v['go'] for k, v in S['p1_gate'].items()}), '']

    # ------------------------------------------------------------------ Phase 2
    tb = []
    for p in sorted((root/'p2bank').glob('*/*/teacher_benchmark.csv')) if (root/'p2bank').exists() else []:
        tb.append(pd.read_csv(p))
    if tb:
        tb = pd.concat(tb)
        tb.to_csv(out/'p2_bank_teachers.csv', index=False)
        mono = []
        for (bank, fold), g in tb.groupby(['bank', 'fold']):
            g = g.sort_values('lam')
            mono.append(dict(bank=bank, fold=fold, vol_monotone=bool((np.diff(g.ann_vol) <= 1e-9).all()),
                             mdd_monotone=bool((np.diff(g.max_drawdown) >= -1e-9).all())))
        S['p2_bank_monotone'] = mono
        md += ['## Phase 2.1/2.2 adjustable-cash teacher banks (test windows)',
               tb.groupby(['bank', 'lam'])[['mean_cash', 'ann_vol', 'max_drawdown', 'sharpe_net5bp']].mean().round(3).to_string(), '']
    # two-fund students
    rows = []
    for p in sorted((root/'evaluations').glob('tf_*/rules.npz')) if (root/'evaluations').exists() else []:
        z = np.load(p)
        name = p.parent.name
        bank, fold = name.split('_')[1], name.split('_')[2]
        rules = list(z['rules'])
        test, val = z['tag'] == 1, z['tag'] == 0
        if test.sum() < 20:
            continue
        prim = config['primary_cost_bps']/1e4
        for k in [rules.index('daily'), rules.index('ema21') if 'ema21' in rules else 0]:
            for g, lam in enumerate(z['lambdas']):
                r = z['ret'][k, g, test].astype(float)
                net = r - prim*z['turnover'][k, g, test]
                w = np.cumprod(1+r)
                rows.append(dict(model=name, bank=bank, fold=fold, rule=rules[k], lam=float(lam),
                                 sharpe_net5bp=_sharpe(net - z['cash_return'][test]), ann_vol=float(r.std()*np.sqrt(252)),
                                 max_drawdown=float((w/np.maximum.accumulate(w)-1).min()),
                                 turnover_per_year=float(z['turnover'][k, g, test].mean()*252),
                                 mean_cash=float(z['mean_cash'][g]) if 'mean_cash' in z else np.nan))
    if rows:
        st = pd.DataFrame(rows)
        st.to_csv(out/'p2_twofund_students.csv', index=False)
        mono = []
        for (m, rule), g in st.groupby(['model', 'rule']):
            g = g.sort_values('lam')
            mono.append(dict(model=m, rule=rule, vol_monotone=bool((np.diff(g.ann_vol) <= 1e-4).all()),
                             mdd_monotone=bool((np.diff(g.max_drawdown) >= -1e-4).all())))
        mono = pd.DataFrame(mono)
        S['p2_student_monotone'] = mono.groupby('rule')[['vol_monotone', 'mdd_monotone']].mean().reset_index().to_dict('records')
        md += ['## Two-fund students (test)', st.groupby(['bank', 'rule', 'lam'])[['sharpe_net5bp', 'ann_vol', 'max_drawdown', 'mean_cash', 'turnover_per_year']].mean().round(3).to_string(),
               'monotone shares: ' + json.dumps(S['p2_student_monotone']), '']
    pc = _read_all(root/'p2ctrl', 'summary.csv')
    if len(pc):
        t = pc[pc.window == 'test']
        pc.to_csv(out/'p2_twofund_controllers.csv', index=False)
        g = t[t.within_guarantee.notna()].groupby(['mode', 'loss'])['within_guarantee'].mean().reset_index()
        perf = t.groupby(['mode', 'loss', 'budget'])[['sharpe_net5bp', 'ann_vol', 'max_drawdown', 'mean_cash']].mean().reset_index()
        perf.to_csv(out/'p2_twofund_controller_performance.csv', index=False)
        S['p2_ctrl_guarantee'] = g.to_dict('records')
        md += ['## Controllers on two-fund models', g.round(3).to_string(index=False), '']
    go = _read_all(root/'p2goals', 'summary.csv')
    if len(go):
        go.to_csv(out/'p2_goals.csv', index=False)
        x = go.groupby(['source_kind', 'design', 'horizon', 'goal'])[['episodes', 'hit_dp_exposure', 'predicted_hit_dp', 'hit_full', 'hit_dp_lambda', 'predicted_hit_dp_lambda']].mean().reset_index()
        cal = []
        for (sk, design), g in go.groupby(['source_kind', 'design']):
            pr, hi = g.predicted_hit_dp.to_numpy(), g.hit_dp_exposure.to_numpy()
            cal.append(dict(source_kind=sk, design=design, mean_predicted=float(np.nanmean(pr)), mean_realized=float(np.nanmean(hi)),
                            brier_like=float(np.nanmean((pr-hi)**2))))
        S['p2_goals_calibration'] = cal
        md += ['## Goals on real data', x.round(3).to_string(index=False), 'calibration: ' + json.dumps(cal), '']
    ep = []
    for p in sorted((root/'evaluations').glob('ret_*/episodes.csv')) if (root/'evaluations').exists() else []:
        e = pd.read_csv(p); e['model'] = p.parent.name; ep.append(e)
    if ep:
        ep = pd.concat(ep)
        sl = []
        for (lab, lam), g in ep.groupby(['label', 'lambda_value']):
            if g.requested.var() > 0:
                sl.append(dict(label=lab, lam=lam, slope_return=float(np.polyfit(g.requested, g.achieved_return, 1)[0]),
                               slope_label=float(np.polyfit(g.requested, g.achieved_label, 1)[0]), episodes=int(len(g))))
        sl = pd.DataFrame(sl)
        sl.to_csv(out/'p2_return_command_slopes.csv', index=False)
        S['p2_return_command'] = sl.to_dict('records')
        md += ['## Return-command students (achieved vs requested)', sl.round(4).to_string(index=False), '']
    h2 = []
    for p in sorted((root/'evaluations').glob('h2s_*/summary.csv')) if (root/'evaluations').exists() else []:
        x = pd.read_csv(p); x['model'] = p.parent.name; x['arm'] = 'dagger' if 'dagger' in p.parent.name else 'smooth'; h2.append(x)
    if h2:
        h2 = pd.concat(h2)
        h2.to_csv(out/'p2_h2_rescue.csv', index=False)
        x = h2.groupby(['arm', 'kind', 'lam', 'kappa'])[['sharpe_net5bp', 'turnover_per_year', 'ann_vol']].mean().reset_index()
        S['p2_h2'] = x.to_dict('records')
        md += ['## H2 rescue (smoothed teachers, DAgger, turnover controller)', x.round(3).to_string(index=False), '']
    hb = _read_all(root/'p2h2'/'h2prep', 'teacher_benchmark.csv')
    if len(hb):
        S['p2_h2_teachers'] = hb.groupby(['lam', 'kappa'])[['turnover_per_year', 'sharpe_net5bp']].mean().reset_index().to_dict('records')

    (out/'summary.json').write_text(json.dumps(S, indent=1, default=lambda v: v.item() if hasattr(v, 'item') else str(v)))
    (out/'report.md').write_text('\n'.join(md))
    print(f'Report written to {out}', flush=True)


if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    from runtime import read
    cfg = read(HERE/(sys.argv[1] if len(sys.argv) > 1 else 'config.json'))
    report(cfg, HERE/'results'/cfg['campaign'])
