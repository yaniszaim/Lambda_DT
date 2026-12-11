#!/usr/bin/env python3
"""V32 historical half (CBS). One `worker` per GPU runs the whole plan: H1 execution layer, B2
controllers and A1 goals (on H1 outputs), D2 horizon-21 fits, H2 cost-aware fits (after their
teacher preparation). Tasks wait for their inputs; finished tasks are skipped; all workers on ONE node."""
import argparse
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback

from runtime import ROOT, Busy, PauseRun, atomic_json, campaign, complete, gpu_guard, hardware, lock, read, validate_config, verify_payload


# ----------------------------------------------------------------------------- plan
def tasks(config):
    import hist32 as H
    srcs = H.sources(config)
    folds = [f['name'] for f in config['folds']]
    h1 = [dict(id=f'h1_{s["id"]}', kind='h1', src=s, needs=[], gpu=True) for s in srcs]
    prep = [dict(id=f'h2prep_{f}', kind='h2prep', fold=f, needs=[], gpu=False) for f in folds]
    ordered = []
    for i, t in enumerate(h1):                 # start the CPU-heavy teacher preparations early, in parallel
        ordered.append(t)
        if i % 6 == 2 and prep:
            ordered.append(prep.pop(0))
    ordered += prep
    for seed in config['seeds']:
        for f in folds:
            for arm, spec in config['d2']['arms'].items():
                ordered.append(dict(id=f'd2_{f}_{arm}_s{seed}', kind='d2', fold=f, seed=seed, arm=arm, needs=[], gpu=True,
                                    architecture='transformer', use_lambda=False, use_rtg=True, loss='imitation', **spec))
    for seed in config['seeds']:
        for f in folds:
            for arm, spec in config['h2']['arms'].items():
                ordered.append(dict(id=f'h2_{f}_{arm}_s{seed}', kind='h2', fold=f, seed=seed, arm=arm, needs=[f'h2prep_{f}'],
                                    gpu=True, architecture='transformer', use_lambda=True, use_rtg=True, loss='imitation', **spec))
    ordered += [dict(id=f'b2_{s["id"]}', kind='b2', src=s, needs=[f'h1_{s["id"]}'], gpu=False) for s in srcs]
    ordered += [dict(id=f'a1_{s["id"]}', kind='a1', src=s, needs=[f'h1_{s["id"]}'], gpu=False)
                for s in srcs if s['architecture'] == 'transformer']
    ordered += [dict(id=f'h1bench_{w}', kind='h1bench', window=w, needs=[], gpu=False) for w in ['v30'] + folds]
    ordered += [dict(id=f'd2diag_{f}', kind='d2diag', fold=f, needs=[], gpu=False) for f in folds]
    return ordered


def out_dir(root, task):
    k = task['kind']
    if k in ('d2', 'h2'):
        return Path(root)/'evaluations'/task['id']
    name = task['id'].split('_', 1)[1]
    return Path(root)/k/name


def task_done(root, task):
    try:
        return complete(out_dir(root, task))
    except RuntimeError:
        return False


# ----------------------------------------------------------------------------- execution
class Engines:
    def __init__(self):
        self.key, self.engine = None, None

    def get(self, key, make):
        if key != self.key:
            self.engine = None
            self.key, self.engine = key, make()
        return self.engine


def run_task(task, config, root, signature, device, engines, pilot_updates=None):
    import hist32 as H
    from training import evaluate, fit
    deadline = time.monotonic() + config['runtime']['max_hours']*3600
    k = task['kind']
    if k == 'h1':
        return H.h1(config, task['src'], root, signature, device, deadline)
    if k == 'h1bench':
        return H.h1_bench(config, task['window'], root, signature)
    if k == 'b2':
        return H.b2(config, task['src'], root, signature)
    if k == 'a1':
        return H.a1(config, task['src'], root, signature)
    if k == 'h2prep':
        return H.h2_prep(config, task['fold'], root, signature)
    if k == 'd2diag':
        return H.d2_diag(config, task['fold'], root, signature)
    if k == 'd2':
        engine = engines.get(('d2', task['fold'], task['label']),
                             lambda: H.D2Engine(config, task['fold'], task['label'], config['d2']['horizon']))
    else:
        engine = engines.get(('h2', task['fold'], task['use_prev']),
                             lambda: H.H2Engine(config, task['fold'], root, task['use_prev']))
    engine.loss = engine.loss_for(task)
    if pilot_updates:
        import torch
        if not fit(engine, task, root, signature, device, config['runtime'], pilot_updates=pilot_updates):
            raise PauseRun('Pilot interrupted.')
        folder = Path(root)/'pilots'/task['id']
        policy = engine.policy(task).to(device)
        policy.load_state_dict(torch.load(folder/'best.pt', map_location='cpu', weights_only=False)['model'])
        policy.eval()
        t0 = time.monotonic()
        with torch.no_grad():
            engine.evaluation(policy, device, folder/'evaluation_check', task, max_days=5)
        atomic_json(folder/'evaluation_check'/'timing.json', dict(days=5, seconds=time.monotonic()-t0))
        print(f'Pilot {task["id"]}: OK ({time.monotonic()-t0:.1f}s for 5 evaluation sessions)', flush=True)
        return
    if not fit(engine, task, root, signature, device, config['runtime']):
        raise PauseRun('Fit reached its time budget or was interrupted; checkpoint saved. Restart the worker.')
    folder = Path(root)/'fits'/task['id']
    evaluate(engine, task, folder, Path(root)/'evaluations'/task['id'], read(folder/'complete.json')['signature'], device, deadline)


def worker(config, root, signature, device, only=None):
    engines = Engines()
    plan = [t for t in tasks(config) if not only or t['id'].startswith(tuple(only))]
    by_id = {t['id']: t for t in tasks(config)}
    failed = set()
    name = os.environ.get('V32_WORKER', socket.gethostname())
    print(f'Worker {name} on {socket.gethostname()} pid {os.getpid()}: {len(plan)} tasks in plan', flush=True)
    while True:
        progressed = waiting = remaining = False
        for task in plan:
            if task['id'] in failed or task_done(root, task):
                continue
            remaining = True
            if any(not task_done(root, by_id[n]) for n in task['needs']):
                if any(n in failed for n in task['needs']):
                    failed.add(task['id'])
                waiting = True
                continue
            try:
                with lock(Path(root)/'claims'/f'{task["id"]}.lock'):
                    if task_done(root, task):
                        continue
                    print(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} {name}: claimed {task["id"]}', flush=True)
                    t0 = time.monotonic()
                    run_task(task, config, root, signature, device, engines)
                    print(f'=== {task["id"]} complete in {(time.monotonic()-t0)/60:.1f} min', flush=True)
                    progressed = True
            except Busy:
                waiting = True
                continue
            except PauseRun:
                raise
            except Exception:
                failed.add(task['id'])
                path = Path(root)/'failures'/f'{task["id"]}_{time.time_ns()}.txt'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(traceback.format_exc())
                print(f'!!! {task["id"]} FAILED; traceback saved to {path}; continuing', flush=True)
                continue
            if progressed:
                break
        if not remaining:
            break
        if not progressed:
            if waiting:
                time.sleep(60)
                if not any(not task_done(root, t) and t['id'] not in failed and
                           not any(n in failed for n in t['needs']) for t in plan):
                    break
                # Exit if nothing is claimed by anyone and nothing is runnable (only failed dependencies left).
                claimed = False
                for t in plan:
                    if task_done(root, t) or t['id'] in failed:
                        continue
                    try:
                        with lock(Path(root)/'claims'/f'{t["id"]}.lock'):
                            pass
                    except Busy:
                        claimed = True
                        break
                runnable = any(not task_done(root, t) and t['id'] not in failed and
                               all(task_done(root, by_id[n]) for n in t['needs']) for t in plan)
                if not claimed and not runnable:
                    break
                continue
            break
    left = [t['id'] for t in plan if not task_done(root, t)]
    print(f'Worker {name} exiting. Remaining not complete: {len(left)}; failed here: {sorted(failed)}', flush=True)
    if not left and not only:
        try:
            with lock(Path(root)/'export.lock'):
                export(config, root, signature)
        except Busy:
            print('Another worker is exporting.', flush=True)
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
        print(f'{k:8s} {d:3d}/{n}')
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
    print(f'\n{done}/{len(plan)} tasks complete. Running now: {running}. Failure records: {len(fails)}')
    atomic_json(Path(root)/'status_snapshot.json', dict(counts=counts, running=running, failures=[f.name for f in fails]))


EXCLUDE = {'market.npz', 'targets.npz', 'actions.npy', 'actions.tmp.npy', 'progress.json'}


def export(config, root, signature):
    status(config, root)
    try:
        import report_hist
        report_hist.report(config, root)
    except Exception:
        print('Report failed (export continues):\n' + traceback.format_exc(), flush=True)
    directory = ROOT/'exports'/f'{config["campaign"]}_{time.strftime("%Y%m%d_%H%M%S")}'
    directory.mkdir(parents=True)
    for section in ['h1', 'h1bench', 'b2', 'a1', 'h2prep', 'd2diag', 'evaluations', 'fits', 'pilots', 'failures', 'report']:
        base = Path(root)/section
        if not base.exists():
            continue
        for path in base.rglob('*'):
            if path.is_file() and path.name not in EXCLUDE and path.suffix in {'.json', '.csv', '.npz', '.txt'}:
                target = directory/section/path.relative_to(base)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    for name in ['protocol.json', 'status_snapshot.json']:
        if (Path(root)/name).exists():
            shutil.copy2(Path(root)/name, directory/name)
    atomic_json(directory/'export_manifest.json', dict(
        campaign_signature=signature,
        privacy='PRIVATE: daily portfolio returns are derived from licensed WRDS/CRSP data. Do not publish.',
        omitted=sorted(EXCLUDE) + ['checkpoints (*.pt)', 'prepared market files']))
    size = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())/2**20
    print(f'Compact export ready ({size:.1f} MiB): {directory}', flush=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['plan', 'verify', 'probe', 'pilot', 'task', 'worker', 'status', 'export'])
    ap.add_argument('--config', type=Path, default=ROOT/'config.json')
    ap.add_argument('--id')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    ap.add_argument('--mode', choices=['cpu', 'direct', 'scheduler'], default='cpu')
    ap.add_argument('--pilot-updates', type=int, default=32)
    args = ap.parse_args()
    config = read(args.config)
    validate_config(config)
    if args.command == 'plan':
        plan = tasks(config)
        from collections import Counter
        for t in plan:
            print(f'{t["id"]:40s} {"GPU" if t["gpu"] else "CPU"}  needs={t["needs"]}')
        print('\n', dict(Counter(t['kind'] for t in plan)), f'total {len(plan)}')
        return
    if args.command == 'verify':
        print(f'Verified {len(verify_payload()["files"])} payload files.')
        import hist32 as H
        missing = [s['fit'] for s in H.sources(config) if not (Path(s['fit'])/'best.pt').exists()]
        missing += [s['prepared'] for s in H.sources(config) if not Path(s['prepared']).exists()]
        print('V30/V31 inputs: all present.' if not missing else 'MISSING V30/V31 inputs:\n  ' + '\n  '.join(sorted(set(missing))))
        return
    if args.command == 'probe':
        print(__import__('json').dumps(hardware(), indent=2))
        return
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    if args.command in ['pilot', 'task', 'worker']:
        gpu_guard(args.device, args.mode)
    root, signature = campaign(config)
    if args.command == 'status':
        return status(config, root)
    if args.command == 'export':
        return export(config, root, signature)
    from training import device_setup
    device = device_setup(args.device, config['runtime']['threads'])
    engines = Engines()
    if args.command == 'worker':
        raise SystemExit(worker(config, root, signature, device, args.only))
    lookup = {t['id']: t for t in tasks(config)}
    if args.command == 'pilot':
        # Exercise every GPU code path on the cluster before launching workers (results reused by the batch).
        f0 = config['folds'][0]['name']
        sequence = [lookup[f'h1_{f0}_tf_lambda_s{config["seeds"][0]}'], lookup[f'h2prep_{f0}']]
        for t in sequence:
            print(f'\n--- pilot: {t["id"]}', flush=True)
            run_task(t, config, root, signature, device, engines)
        for tid in [f'd2_{f0}_tf_vol_s{config["seeds"][0]}', f'h2_{f0}_tf_prev_s{config["seeds"][0]}']:
            print(f'\n--- pilot: {tid} ({args.pilot_updates} updates + 5-session evaluation)', flush=True)
            run_task(lookup[tid], config, root, signature, device, engines, pilot_updates=args.pilot_updates)
        print('\nPILOT PASSED: all V32 GPU code paths ran on this node.', flush=True)
        return
    if args.id not in lookup:
        raise ValueError('Use an exact task id from `run.py plan`.')
    run_task(lookup[args.id], config, root, signature, device, engines)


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
