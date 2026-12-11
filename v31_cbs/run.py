#!/usr/bin/env python3
"""V31 Batch 1 entry point. One `worker` process runs task after task from the shared plan,
so a single launch per GPU covers the whole batch. Several workers can share the plan safely
when they run on the SAME node (kernel locks)."""
import argparse
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback

from runtime import (ROOT, Busy, PauseRun, atomic_json, campaign, complete, digest, gpu_guard, hardware,
                     read, tasks, validate_config, verify_payload, lock)


# ----------------------------------------------------------------------------- engines
class Engines:
    """Keep at most the engines of one window (fold or V30) in memory."""

    def __init__(self, config, root, signature):
        self.config, self.root, self.signature = config, root, signature
        self.window_name, self.cache = None, {}

    def get(self, task):
        import historical as h
        name = task['fold']
        if name != self.window_name:
            self.cache.clear()
            self.window_name = name
        key = task['label']
        if key not in self.cache:
            if name == 'v30':
                v30_root, results, prepared = h.v30_paths(self.config)
                if not complete(prepared):
                    raise RuntimeError(f'V30 preparation not found/verified at {prepared}.')
                settings = h.v30_settings(read(v30_root/'config.json'))
                window = (self.config['v30']['test_start'], self.config['v30']['test_end'])
                self.cache[key] = h.Engine(self.config, prepared/'prepared.pt', settings, key, window, 'v30')
            else:
                fold = h.fold_by_name(self.config, name)
                folder = h.prepare_fold(self.config, self.root, self.signature, fold)
                settings = read(folder/'settings.json')
                window = (fold['test_start'], fold['test_end'])
                self.cache[key] = h.Engine(self.config, folder/'prepared.pt', settings, key, window, name)
        return self.cache[key]


def run_task(task, config, root, signature, device, engines, pilot_updates=None):
    import historical as h
    from training import evaluate, fit
    deadline = time.monotonic() + config['runtime']['max_hours']*3600
    engine = engines.get(task)
    if task['kind'] == 'v30eval':
        _, results, _ = h.v30_paths(config)
        h.ensure_v30_diagnostics(config, root, signature, engine)
        fit_folder = results/'fits'/task['v30_fit']
        source = read(fit_folder/'complete.json')['signature']
        evaluate(engine, task, fit_folder, Path(root)/'evaluations'/task['id'],
                 digest([signature, task, source]), device, deadline, v30_fit_signature=source)
        return
    engine.loss = engine.loss_for(task)
    if pilot_updates:
        if not fit(engine, task, root, signature, device, config['runtime'], pilot_updates=pilot_updates):
            raise PauseRun('Pilot interrupted.')
        folder = Path(root)/'pilots'/task['id']
        policy_task = dict(task)
        import torch
        policy = engine.policy(task).to(device)
        state = torch.load(folder/'best.pt', map_location='cpu', weights_only=False)
        policy.load_state_dict(state['model'])
        policy.eval()
        started = time.monotonic()
        with torch.no_grad():
            engine.evaluation(policy, device, folder/'evaluation_check', policy_task, max_days=5)
        seconds = time.monotonic() - started
        atomic_json(folder/'evaluation_check'/'timing.json', dict(days=5, seconds=seconds))
        print(f'Pilot evaluation check: 5 sessions in {seconds:.1f}s. Pilot complete.', flush=True)
        return
    if not fit(engine, task, root, signature, device, config['runtime']):
        raise PauseRun('Fit reached its time budget or was interrupted; checkpoint saved. Restart the worker.')
    fit_folder = Path(root)/'fits'/task['id']
    evaluate(engine, task, fit_folder, Path(root)/'evaluations'/task['id'],
             read(fit_folder/'complete.json')['signature'], device, deadline)


def task_done(root, task):
    try:
        return complete(Path(root)/'evaluations'/task['id'])
    except RuntimeError:
        return False


def worker(config, root, signature, device, only=None):
    engines = Engines(config, root, signature)
    plan = [t for t in tasks(config) if not only or t['id'].startswith(tuple(only))]
    failed = set()
    name = os.environ.get('V31_WORKER', socket.gethostname())
    print(f'Worker {name} on {socket.gethostname()} pid {os.getpid()}: {len(plan)} tasks in plan', flush=True)
    while True:
        progressed = blocked = remaining = False
        for task in plan:
            if task['id'] in failed or task_done(root, task):
                continue
            remaining = True
            try:
                with lock(Path(root)/'claims'/f'{task["id"]}.lock'):
                    if task_done(root, task):
                        continue
                    print(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} {name}: claimed {task["id"]}', flush=True)
                    started = time.monotonic()
                    run_task(task, config, root, signature, device, engines)
                    print(f'=== {task["id"]} complete in {(time.monotonic()-started)/60:.1f} min', flush=True)
                    progressed = True
            except Busy as error:
                # Claimed by another worker, or its fold is being prepared by another worker.
                if 'prepare.lock' in str(error):
                    blocked = True
                    print(f'    deferred {task["id"]}: its fold is being prepared by another worker', flush=True)
                continue
            except PauseRun:
                raise
            except Exception:
                failed.add(task['id'])
                path = Path(root)/'failures'/f'{task["id"]}_{time.time_ns()}.txt'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(traceback.format_exc())
                print(f'!!! {task["id"]} FAILED; traceback saved to {path}; continuing with other tasks', flush=True)
                continue
            if progressed:
                break  # rescan from the top so plan order keeps priority
        if not remaining:
            break
        if not progressed:
            if blocked:
                print('Waiting for another worker to finish preparing a fold...', flush=True)
                time.sleep(60)
                continue
            break
    left = [t['id'] for t in plan if not task_done(root, t)]
    print(f'Worker {name} exiting. Remaining tasks not complete: {len(left)}; failed here: {sorted(failed)}', flush=True)
    if not left and not only:
        try:
            with lock(Path(root)/'export.lock'):
                export(config, root, signature)
        except Busy:
            print('Another worker is exporting.', flush=True)
    return 1 if failed else 0


# ----------------------------------------------------------------------------- status / export
def status(config, root):
    rows = []
    for task in tasks(config):
        fit_dir = Path(root)/'fits'/task['id']
        progress = read(fit_dir/'progress.json') if (fit_dir/'progress.json').exists() else {}
        claim = Path(root)/'claims'/f'{task["id"]}.lock'
        try:
            done = complete(Path(root)/'evaluations'/task['id'])
        except RuntimeError as error:
            done = False
            print(f'  WARNING {task["id"]}: {error}')
        fitted = task['kind'] == 'v30eval' or (fit_dir/'complete.json').exists()
        state = ('complete' if done else 'fitted, evaluation pending' if fitted and task['kind'] == 'fit'
                 else 'checkpointed' if progress else 'not started')
        holder = claim.read_text().strip() if claim.exists() and not done else ''
        rows.append(dict(task=task['id'], state=state, update=progress.get('update'), total=progress.get('total')))
        extra = f'{progress.get("update", 0)}/{progress.get("total", "?")}' if task['kind'] == 'fit' else ''
        print(f'{task["id"]:34s} {state:28s} {extra:12s} {("last claim: " + holder) if holder else ""}')
    done = sum(r['state'] == 'complete' for r in rows)
    failures = sorted((Path(root)/'failures').glob('*.txt')) if (Path(root)/'failures').exists() else []
    print(f'\n{done}/{len(rows)} tasks complete. Failure records: {len(failures)} (see results/<campaign>/failures).')
    print('"last claim" shows the most recent claimant; check `ps` / worker logs to see whether it is alive.')
    atomic_json(Path(root)/'status_snapshot.json', rows)


def export(config, root, signature):
    from analysis import report
    status(config, root)
    report_dir = report(config, root)
    directory = ROOT/'exports'/f'{config["campaign"]}_{time.strftime("%Y%m%d_%H%M%S")}'
    directory.mkdir(parents=True)
    for path in ['protocol.json', 'status_snapshot.json']:
        if (Path(root)/path).exists():
            shutil.copy2(Path(root)/path, directory/path)
    shutil.copytree(report_dir, directory/'report')
    keep = {'.json', '.csv', '.npz', '.txt'}
    for section in ['evaluations', 'fits', 'prepared', 'diagnostics', 'pilots', 'failures']:
        base = Path(root)/section
        if not base.exists():
            continue
        for path in base.rglob('*'):
            if not path.is_file() or path.suffix not in keep or path.name in ['progress.json']:
                continue
            if section == 'prepared' and path.parent.name == 'cache' or 'cache' in path.parts:
                continue
            target = directory/section/path.relative_to(base)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    atomic_json(directory/'export_manifest.json', dict(
        campaign_signature=signature,
        privacy='PRIVATE: daily portfolio returns are derived from licensed WRDS/CRSP data. Do not publish.',
        omitted=['licensed prices and prepared market files', 'checkpoints', 'teacher caches']))
    size = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())/2**20
    print(f'Compact export ready ({size:.1f} MiB): {directory}', flush=True)


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['plan', 'verify', 'probe', 'prepare', 'pilot', 'task', 'worker',
                                            'status', 'report', 'export'])
    parser.add_argument('--config', type=Path, default=ROOT/'config.json')
    parser.add_argument('--id')
    parser.add_argument('--fold', help='prepare: a fold name or "all"')
    parser.add_argument('--only', nargs='*', help='worker: only task ids starting with these prefixes')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--mode', choices=['cpu', 'direct', 'scheduler'], default='cpu')
    parser.add_argument('--pilot-updates', type=int, default=32)
    args = parser.parse_args()
    config = read(args.config)
    validate_config(config)
    if args.command == 'plan':
        plan = tasks(config)
        for t in plan:
            note = 'evaluation only (V30 checkpoint)' if t['kind'] == 'v30eval' else \
                f'{config["historical"]["epochs"]*config["historical"]["batches"]} updates + evaluation'
            print(f'{t["id"]:34s} {note}')
        fits = sum(t['kind'] == 'fit' for t in plan)
        print(f'\n{len(plan)} tasks: {len(plan)-fits} V30 re-evaluations and {fits} new fits.')
        return
    if args.command == 'verify':
        manifest = verify_payload()
        print(f'Verified {len(manifest["files"])} payload files.')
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
        status(config, root)
        return
    if args.command == 'report':
        from analysis import report
        report(config, root)
        return
    if args.command == 'export':
        export(config, root, signature)
        return
    from training import device_setup
    device = device_setup(args.device, config['runtime']['threads'])
    if args.command == 'prepare':
        import historical as h
        names = [f['name'] for f in config['folds']] if args.fold in (None, 'all') else [args.fold]
        for name in names:
            h.prepare_fold(config, root, signature, h.fold_by_name(config, name))
        return
    engines = Engines(config, root, signature)
    if args.command == 'worker':
        raise SystemExit(worker(config, root, signature, device, args.only))
    lookup = {t['id']: t for t in tasks(config)}
    if args.id not in lookup:
        raise ValueError('Use an exact task id from `run.py plan`.')
    task = lookup[args.id]
    if args.command == 'pilot':
        if task['kind'] != 'fit':
            raise ValueError('Pilot a fit task.')
        run_task(task, config, root, signature, device, engines, pilot_updates=args.pilot_updates)
    else:
        run_task(task, config, root, signature, device, engines)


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
