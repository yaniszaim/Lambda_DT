"""Simulator report (excluded from the campaign signature so it can be revised after the runs)."""
import json

import numpy as np

from simcore import atomic_json, read


def load(root, prefix):
    rows = []
    for d in sorted((root/'tasks').glob(prefix+'*')):
        f = d/'result.json'
        if f.exists():
            r = read(f)
            rows.extend(r['rows'] if 'rows' in r else [r])
    return rows


def flat(d):
    return {('|'.join(map(str, k)) if isinstance(k, tuple) else str(k)): v for k, v in d.items()}


def report(cfg, root, signature):
    import pandas as pd
    out = root/'report'
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    sd = pd.DataFrame(load(root, 'sd_'))
    if len(sd):
        sd.to_csv(out/'sd_fits.csv', index=False)
        oc = sd.dropna(subset=['rho_true'])
        if len(oc) > 3:
            g = oc.groupby(['label', 'dispersion', 'persistence', 'noise', 'horizon']).agg(
                slope=('slope', 'mean'), rho_true=('rho_true', 'mean'), rho_estimator=('rho_estimator', 'mean')).reset_index()
            g.to_csv(out/'sd_cells.csv', index=False)
            b, a = np.polyfit(g.rho_true, g.slope, 1)
            summary['sd_outcome_slope_on_rho'] = dict(slope=float(b), intercept=float(a), corr=float(np.corrcoef(g.rho_true, g.slope)[0, 1]),
                                                      points=len(g))
            summary['sd_estimator_vs_true'] = {f'persistence_{p}': float(np.corrcoef(h.rho_true, h.rho_estimator)[0, 1]) if len(h) > 2 else None
                                               for p, h in g.groupby('persistence')}
        summary['sd_mean_slope_by_label'] = flat(sd.groupby('label').slope.mean().round(4).to_dict())
    sb = pd.DataFrame([r for r in load(root, 'sb_') if r.get('mode') != 'frontier'])
    if len(sb):
        sb.to_csv(out/'sb.csv', index=False)
        t = sb.groupby(['family', 'regime', 'budget_multiple', 'mode'])[['rms_vol', 'ann_return', 'sharpe']].mean().reset_index()
        t.to_csv(out/'sb_summary.csv', index=False)
        summary['sb_guarantee_all'] = bool(sb[sb['mode'] != 'fixed'].within_guarantee.all())
    sa = pd.DataFrame(load(root, 'sa_'))
    if len(sa):
        sa.to_csv(out/'sa.csv', index=False)
        summary['sa_efficiency'] = flat(sa.groupby(['market', 'arm']).efficiency.mean().round(3).to_dict())
    sf = pd.DataFrame(load(root, 'sf_'))
    if len(sf):
        sf.to_csv(out/'sf.csv', index=False)
        summary['sf_efficiency_with_costs'] = flat(sf[sf.kappa > 0].groupby('arm').efficiency.mean().round(3).to_dict())
        summary['sf_efficiency_frictionless'] = flat(sf[sf.kappa == 0].groupby('arm').efficiency.mean().round(3).to_dict())
    se = pd.DataFrame(load(root, 'se_'))
    if len(se):
        se.to_csv(out/'se.csv', index=False)
        summary['se_spearman'] = {f'{k[0]}|h={k[1]}': v for k, v in se.groupby(['estimator', 'heterogeneity']).spearman.mean().round(3).items()}
    atomic_json(out/'summary.json', dict(signature=signature, **summary))
    print(json.dumps(summary, indent=1, default=str), flush=True)


