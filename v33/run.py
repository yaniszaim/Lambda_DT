#!/usr/bin/env python3
"""V33 (Mac only): Phase 0 corrections, Phase 1 no-training analyses, Phase 2 new training, and the
simulator modules, as ONE campaign. Each worker is a single-threaded CPU process that runs the plan in
order; tasks wait for their inputs; finished tasks are skipped; a stopped worker resumes on restart.

    python run.py plan | status | export
    python run.py worker            (normally started by ./start_local.sh N)
"""
import argparse
import importlib
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback

from runtime import ROOT, Busy, PauseRun, atomic_json, campaign, complete, lock, mark_complete, read, validate_config

SIM = ROOT/'sim'


# ----------------------------------------------------------------------------- plan
def sim_tasks(config):
    s = config['sim']
    out = []
    for regime in ['plus', 'zero', 'minus']:
        for seed in s['seeds_sb']:
            out.append(dict(id=f'sim_sb_{regime}_s{seed}', kind='sim', module='sb', regime=regime, seed=seed, needs=[]))
    g = s['sd2']['grid']
    i = 0
    for a in g['alpha_sd']:
        for fv in g['factor_vol']:
            for h in g['horizon']:
                cell = dict(alpha_sd=a, factor_vol=fv, horizon=h, dispersion='high')
                for label in s['sd2']['labels']:
                    for seed in s['seeds_sd2']:
                        out.append(dict(id=f'sim_sd2_c{i:02d}_{label}_s{seed}', kind='sim', module='sd2', cell=cell, cell_index=i,
                                        label=label, seed=seed, needs=[]))
                i += 1
    q = s['q6']
    j = 0
    for d_tr in q['d_tr']:
        for d_te in q['d_te']:
            for disp in q['dispersion']:
                cell = dict(d_tr=d_tr, d_te=d_te, dispersion=disp, horizon=q['horizon'], alpha_sd=q['alpha_sd'])
                for label in q['labels']:
                    for seed in s['seeds_sd2']:
                        out.append(dict(id=f'sim_q6_c{j:02d}_{label}_s{seed}', kind='sim', module='sd2', cell=cell, cell_index=100+j,
                                        label=label, seed=seed, needs=[]))
                j += 1
    return out


def tasks(config):
    import p0
    p2c = config['p2']
    folds = [f['name'] for f in config['folds']]
    srcs = p0.v32_sources(config)
    plan = [dict(id='p0audit', kind='p0audit', needs=[]), dict(id='p0select', kind='p0select', needs=[])]
    plan += [dict(id='p0audit_ciz', kind='p0audit_ciz', needs=[])]
    plan += [dict(id=f'p1labels_{f}', kind='p1labels', fold=f, needs=[]) for f in folds]
    plan += [dict(id='p1gate', kind='p1gate', needs=[f'p1labels_{f}' for f in folds])]
    plan += [dict(id=f'p2bank_{k}_{f}', kind='p2bank', bank=k, fold=f, needs=[]) for k in p2c['two_fund']['banks'] for f in folds]
    plan += [dict(id=f'h2sprep_{f}', kind='h2sprep', fold=f, needs=[]) for f in p2c['h2']['folds']]
    # Long fits, grouped by fold so a worker reuses its loaded engine.
    fits = []
    for f in folds:
        for k in p2c['two_fund']['banks']:
            for seed in p2c['two_fund']['seeds']:
                fits.append(dict(id=f'tf_{k}_{f}_s{seed}', kind='fit_tf', bank=k, fold=f, seed=seed, needs=[f'p2bank_{k}_{f}'],
                                 architecture='transformer', use_lambda=True, use_rtg=False, loss='imitation'))
    for f in p2c['h2']['folds']:
        for seed in p2c['h2']['seeds']:
            fits.append(dict(id=f'h2s_{f}_smooth_s{seed}', kind='fit_h2s', fold=f, seed=seed, needs=[f'h2sprep_{f}'],
                             architecture='transformer', use_lambda=True, use_rtg=True, use_prev=True, loss='imitation', label='kappa'))
    for f in folds:
        for label in p2c['return_command']['labels']:
            for seed in p2c['return_command']['seeds']:
                fits.append(dict(id=f'ret_{label}_{f}_s{seed}', kind='fit_ret', rlabel=label, fold=f, seed=seed, needs=['p1gate'],
                                 architecture='transformer', use_lambda=True, use_rtg=True, loss='imitation'))
    # Quick analyses and the simulator first (results early, ~5 core-hours), then the long fits.
    plan += [dict(id=f'p1yubo_{f}', kind='p1yubo', fold=f, needs=[]) for f in folds]
    plan += [dict(id=f'p0a1_{s["id"]}', kind='p0a1', src=s, needs=[]) for s in srcs if s['architecture'] == 'transformer']
    plan += sim_tasks(config)
    plan += fits
    for f in p2c['h2']['folds']:
        for seed in p2c['h2']['seeds']:
            plan.append(dict(id=f'h2s_{f}_dagger_s{seed}', kind='dagger', fold=f, seed=seed, base_fit=f'h2s_{f}_smooth_s{seed}',
                             needs=[f'h2s_{f}_smooth_s{seed}'], architecture='transformer', use_lambda=True, use_rtg=True,
                             use_prev=True, loss='imitation', label='kappa'))
    plan += [dict(id=f'p2ctrl_{t["id"]}', kind='p2ctrl', fit_id=t['id'], needs=[t['id']]) for t in fits if t['kind'] == 'fit_tf']
    plan += [dict(id=f'p2goals_{s["id"]}', kind='p2goals', source_id=s['id'], source_kind='v31', needs=[])
             for s in srcs if s['architecture'] == 'transformer']
    plan += [dict(id=f'p2goals_{t["id"]}', kind='p2goals', source_id=t['id'], source_kind='tf', needs=[t['id']])
             for t in fits if t['kind'] == 'fit_tf']
    plan += [dict(id=f'p0b2_{s["id"]}', kind='p0b2', src=s, needs=[]) for s in srcs]
    return plan


def out_dir(root, t):
    k, root = t['kind'], Path(root)
    return {'p0audit': root/'p0audit', 'p0select': root/'p0select', 'p1gate': root/'p1gate',
            'p0a1': root/'p0a1'/t.get('src', {}).get('id', ''), 'p0b2': root/'p0b2'/t.get('src', {}).get('id', ''),
            'p1yubo': root/'p1yubo'/t.get('fold', ''), 'p1labels': root/'p1labels'/t.get('fold', ''),
            'p2bank': root/'p2bank'/t.get('bank', '')/t.get('fold', ''), 'h2sprep': root/'p2h2'/'h2prep'/t.get('fold', ''),
            'p2ctrl': root/'p2ctrl'/t.get('fit_id', ''), 'p2goals': root/'p2goals'/t.get('source_id', ''),
            'sim': root/'sim'/t['id']}.get(k, root/'evaluations'/t['id'])


def task_done(root, t):
    try:
        return complete(out_dir(root, t))
    except RuntimeError:
        return False


def ready(config, t):
    """External inputs that may arrive later (the CBS mirror for the exact V32 controller replays)."""
    if t['kind'] == 'p0b2':
        import p0
        return p0.mirror_ready(config, t['src']['id'])
    if t['kind'] == 'p0audit_ciz':
        return Path(config['audit']['ciz_2024_2025']).exists()
    return True


# ----------------------------------------------------------------------------- execution
class Engines:
    def __init__(self):
        self.key, self.engine = None, None

    def get(self, key, make):
        if key != self.key:
            self.engine = None
            import gc
            gc.collect()
            self.key, self.engine = key, make()
        return self.engine


def clean_json(x):
    """NaN/inf -> None and numpy scalars/arrays -> Python, so results are strict JSON."""
    import math
    import numpy as np
    if isinstance(x, dict):
        return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean_json(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def run_sim(config, t, root, signature):
    if str(SIM) not in sys.path:
        sys.path.insert(0, str(SIM))
    mod = importlib.import_module(t['module'])
    out = Path(root)/'sim'/t['id']
    with lock(out/'run.lock'):
        if complete(out, signature):
            return
        result = clean_json(mod.run(config['sim'], t, t['seed']))
        atomic_json(out/'result.json', result)
        mark_complete(out, signature, [out/'result.json'])


def run_task(t, config, root, signature, device, engines):
    import p0
    import p1
    import p2
    from training import evaluate, fit
    deadline = time.monotonic() + config['runtime']['max_hours']*3600
    k = t['kind']
    if k == 'p0audit':
        return p0.audit(config, root, signature)
    if k == 'p0select':
        return p0.selection(config, root, signature)
    if k == 'p0audit_ciz':
        return p0.audit_ciz(config, root, signature)
    if k == 'p0a1':
        return p0.a1(config, t['src'], root, signature)
    if k == 'p0b2':
        return p0.b2(config, t['src'], root, signature)
    if k == 'p1yubo':
        return p1.yubo(config, t['fold'], root, signature)
    if k == 'p1labels':
        return p1.labels(config, t['fold'], root, signature)
    if k == 'p1gate':
        return p1.gate(config, root, signature)
    if k == 'p2bank':
        return p2.bank(config, t['fold'], t['bank'], root, signature)
    if k == 'h2sprep':
        return p2.h2s_prep(config, t['fold'], root, signature)
    if k == 'p2ctrl':
        return p2.tf_controllers(config, t, root, signature)
    if k == 'p2goals':
        return p2.goals(config, t, root, signature)
    if k == 'dagger':
        return p2.dagger(config, t, root, signature, device)
    if k == 'sim':
        return run_sim(config, t, root, signature)
    if k == 'fit_ret' and not p2.gate_open(root, t['rlabel']):
        out = Path(root)/'evaluations'/t['id']
        atomic_json(out/'skipped.json', dict(reason='Phase 1.2 gate: NO-GO for this label (pre-registered rule).',
                                             decision=read(Path(root)/'p1gate'/'decision.json')))
        mark_complete(out, signature, [out/'skipped.json'], skipped=True)
        print(f'{t["id"]}: skipped by the pre-registered gate.', flush=True)
        return
    if k == 'fit_tf':
        engine = engines.get(('tf', t['bank'], t['fold']), lambda: p2.TwoFundEngine(config, t['fold'], root, t['bank']))
    elif k == 'fit_h2s':
        engine = engines.get(('h2s', t['fold']), lambda: p2.H2SEngine(config, t['fold'], root))
    elif k == 'fit_ret':
        engine = engines.get(('ret', t['rlabel'], t['fold']), lambda: p2.ReturnCommandEngine(config, t['fold'], t['rlabel']))
    else:
        raise ValueError(k)
    if config['runtime'].get('smoke'):
        engine.settings = dict(engine.settings, **config['runtime']['smoke'])
    engine.loss = engine.loss_for(t)
    if not fit(engine, t, root, signature, device, config['runtime']):
        raise PauseRun('Fit reached its time budget or was interrupted; checkpoint saved. Restart the worker.')
    folder = Path(root)/'fits'/t['id']
    evaluate(engine, t, folder, Path(root)/'evaluations'/t['id'], read(folder/'complete.json')['signature'], device, deadline)


def worker(config, root, signature, device, only=None):
    engines = Engines()
    plan = [t for t in tasks(config) if not only or t['id'].startswith(tuple(only))]
    by_id = {t['id']: t for t in tasks(config)}
    failed = set()
    name = os.environ.get('V33_WORKER', socket.gethostname())
    print(f'Worker {name} pid {os.getpid()}: {len(plan)} tasks in plan', flush=True)
    while True:
        ran = False
        pending = False
        for t in plan:
            if t['id'] in failed or task_done(root, t):
                continue
            if any(n in failed for n in t['needs']):
                failed.add(t['id'])
                continue
            if any(not task_done(root, by_id[n]) for n in t['needs']) or not ready(config, t):
                pending = True
                continue
            try:
                with lock(Path(root)/'claims'/f'{t["id"]}.lock'):
                    if task_done(root, t):
                        continue
                    print(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} {name}: claimed {t["id"]}', flush=True)
                    t0 = time.monotonic()
                    run_task(t, config, root, signature, device, engines)
                    print(f'=== {t["id"]} complete in {(time.monotonic()-t0)/60:.1f} min', flush=True)
                    ran = True
            except Busy:
                pending = True
                continue
            except PauseRun:
                raise
            except Exception:
                failed.add(t['id'])
                path = Path(root)/'failures'/f'{t["id"]}_{time.time_ns()}.txt'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(traceback.format_exc())
                print(f'!!! {t["id"]} FAILED; traceback saved to {path}; continuing', flush=True)
                continue
            break
        if ran:
            continue
        # Nothing runnable now. Wait only if some task is running elsewhere or waiting on a task that can
        # still finish; tasks blocked solely on the CBS mirror do not keep workers alive.
        live = False
        for t in plan:
            if t['id'] in failed or task_done(root, t):
                continue
            try:
                with lock(Path(root)/'claims'/f'{t["id"]}.lock'):
                    pass
            except Busy:
                live = True
                break
        if not live:
            break
        time.sleep(60)
    left = [t['id'] for t in plan if not task_done(root, t)]
    blocked = [i for i in left if i.startswith('p0b2_')]
    print(f'Worker {name} exiting. Not complete: {len(left)} (of which waiting for the CBS mirror: {len(blocked)}); '
          f'failed here: {sorted(failed)}', flush=True)
    if not left and not only:
        try:
            with lock(Path(root)/'export.lock'):
                export(config, root, signature)
        except Busy:
            pass
    return 1 if failed else 0


# ----------------------------------------------------------------------------- status / export
def status(config, root):
    plan = tasks(config)
    counts = {}
    for t in plan:
        c = counts.setdefault(t['kind'], [0, 0])
        c[1] += 1
        c[0] += task_done(root, t)
    for k, (d, n) in counts.items():
        print(f'{k:9s} {d:4d}/{n}')
    running = []
    for t in plan:
        if task_done(root, t):
            continue
        try:
            with lock(Path(root)/'claims'/f'{t["id"]}.lock'):
                pass
        except Busy:
            running.append(t['id'])
    done = sum(d for d, _ in counts.values())
    fails = sorted((Path(root)/'failures').glob('*.txt')) if (Path(root)/'failures').exists() else []
    import p0
    mirror = sum(p0.mirror_ready(config, t['src']['id']) for t in plan if t['kind'] == 'p0b2')
    print(f'\n{done}/{len(plan)} tasks complete. Running now: {running}. Failure records: {len(fails)}. '
          f'CBS mirror files present for {mirror}/30 sources.')
    atomic_json(Path(root)/'status_snapshot.json', dict(counts=counts, running=running, failures=[f.name for f in fails]))


EXCLUDE = {'market.npz', 'targets.npz', 'actions.npy', 'actions.tmp.npy', 'consensus_aims.npy', 'progress.json'}


def export(config, root, signature):
    status(config, root)
    try:
        import report_v33
        report_v33.report(config, root)
    except Exception:
        print('Report failed (export continues):\n' + traceback.format_exc(), flush=True)
    directory = ROOT.parent/'lambda-dt-v33-results'/f'{config["campaign"]}_{time.strftime("%Y%m%d_%H%M%S")}'
    directory.mkdir(parents=True)
    for section in ['p0audit', 'p0audit_ciz', 'p0select', 'p0a1', 'p0b2', 'p1yubo', 'p1labels', 'p1gate', 'p2bank', 'p2ctrl', 'p2goals',
                    'p2h2', 'evaluations', 'fits', 'sim', 'failures', 'report']:
        base = Path(root)/section
        if not base.exists():
            continue
        for path in base.rglob('*'):
            if path.is_file() and path.name not in EXCLUDE and path.suffix in {'.json', '.csv', '.npz', '.txt'} \
                    and 'engine_' not in str(path):
                target = directory/section/path.relative_to(base)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    for name in ['protocol.json', 'status_snapshot.json']:
        if (Path(root)/name).exists():
            shutil.copy2(Path(root)/name, directory/name)
    atomic_json(directory/'export_manifest.json', dict(
        campaign_signature=signature,
        privacy='PRIVATE: daily portfolio returns are derived from licensed WRDS/CRSP data. Do not publish.',
        omitted=sorted(EXCLUDE) + ['checkpoints are kept in v33/results only']))
    print(f'Export ready: {directory}', flush=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['plan', 'worker', 'status', 'export', 'task'])
    ap.add_argument('--config', type=Path, default=ROOT/'config.json')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--id')
    args = ap.parse_args()
    config = read(args.config)
    validate_config(config)
    if args.command == 'plan':
        from collections import Counter
        plan = tasks(config)
        for t in plan:
            print(f'{t["id"]:45s} needs={t["needs"]}')
        print('\n', dict(Counter(t['kind'] for t in plan)), f'total {len(plan)}')
        return
    os.environ.setdefault('MPLBACKEND', 'Agg')
    root, signature = campaign(config)
    if args.command == 'status':
        return status(config, root)
    if args.command == 'export':
        return export(config, root, signature)
    from training import device_setup
    device = device_setup('cpu', config['runtime']['threads'])
    if args.command == 'worker':
        raise SystemExit(worker(config, root, signature, device, args.only))
    lookup = {t['id']: t for t in tasks(config)}
    run_task(lookup[args.id], config, root, signature, device, Engines())


if __name__ == '__main__':
    try:
        main()
    except PauseRun as error:
        print(str(error), flush=True)
        raise SystemExit(75)
    except Exception:
        ROOT.joinpath('logs').mkdir(exist_ok=True)
        path = ROOT/'logs'/f'failure_{time.time_ns()}.txt'
        path.write_text(traceback.format_exc())
        print(f'Failure saved to {path}', file=sys.stderr)
        raise
