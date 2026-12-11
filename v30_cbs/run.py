#!/usr/bin/env python3
"""Terminal entry point; no notebook state or parent-folder imports required."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import sys
import time
import traceback

from runtime import ROOT, atomic_json, campaign, complete, gpu_guard, hardware, read, tasks, verify_payload, validate_config, PauseRun


def engine_for(domain, config, root, signature):
    if domain == 'historical':
        from historical import Historical
        return Historical(config, root, signature)
    from simulation import Simulation
    return Simulation(config, root, signature)


def render(config, remote):
    folder = ROOT/'jobs'
    folder.mkdir(exist_ok=True)
    remote = str(remote)
    q = shlex.quote
    scripts = {
        'prepare_historical': 'prepare --domain historical',
        'prepare_simulation': 'prepare --domain simulation',
        'pilot': f'pilot --id historical_transformer_joint_s{config["seeds"][0]} --device cuda --mode scheduler',
        'report': 'report',
        'export': 'export',
    }
    scripts.update({task['id']: f'task --id {task["id"]} --device cuda --mode scheduler' for task in tasks(config)})
    for name, arguments in scripts.items():
        gpu = '--device cuda' in arguments
        lines = ['#!/usr/bin/env bash', 'set -euo pipefail', 'umask 077', f'cd {q(remote)}',
                 'export OMP_NUM_THREADS=4', 'export MKL_NUM_THREADS=4',
                 'export CUBLAS_WORKSPACE_CONFIG=:4096:8', 'export MPLBACKEND=Agg']
        if gpu:
            lines.append('source ./allocation.sh')
        lines.append(f'exec .venv/bin/python -u run.py {arguments}')
        path = folder/f'{name}.sh'
        path.write_text('\n'.join(lines)+'\n')
        path.chmod(0o700)
    atomic_json(folder/'plan.json', dict(remote_project=remote, tasks=tasks(config),
        warning='No jobs have been submitted. No array/concurrency assumptions. One task per script.'))
    print(f'Wrote {len(scripts)} scripts into {folder}; no jobs submitted.')


def status(config, root):
    rows = []
    for task in tasks(config):
        fit = root/'fits'/task['id']
        evaluation = root/'evaluations'/task['id']
        progress = read(fit/'progress.json') if (fit/'progress.json').exists() else {}
        fitted = complete(fit)
        evaluated = complete(evaluation)
        state = 'complete' if evaluated else 'evaluation pending/partial' if fitted else 'checkpointed' if progress else 'not started'
        rows.append(dict(task=task['id'], state=state, **{k: progress.get(k) for k in ['update', 'total', 'active_seconds']}))
        print(f'{task["id"]:42s} {state:27s} {progress.get("update", 0)}/{progress.get("total", "?")} updates')
    print('Check qstat and logs separately: a checkpoint does not establish whether a process is currently running.')
    atomic_json(root/'status_snapshot.json', rows)


def export(config, root, signature):
    from evaluation import report
    report_dir = report(config, root, signature)
    directory = ROOT/'exports'/f'{config["campaign"]}_{time.strftime("%Y%m%d_%H%M%S")}'
    directory.mkdir(parents=True)
    for path in ['protocol.json', 'status_snapshot.json']:
        if (root/path).exists():
            shutil.copy2(root/path, directory/path)
    shutil.copytree(report_dir, directory/'report')
    selected = []
    for section in ['fits', 'analysis']:
        for folder in sorted((root/section).glob('*')):
            if not folder.is_dir() or not complete(folder):
                continue
            target = directory/section/folder.name
            target.mkdir(parents=True)
            for path in folder.iterdir():
                if path.suffix in ['.json', '.csv'] and path.name != 'progress.json':
                    shutil.copy2(path, target/path.name)
            selected.append(str(folder.relative_to(root)))
    atomic_json(directory/'export_manifest.json', dict(campaign_signature=signature, included=selected,
        omitted=['licensed prices', 'large paths/weights', 'checkpoints', 'partial fits'],
        note='Original completion manifests reference omitted large files; those are provenance, not locally complete fits.'))
    print(f'Compact export ready: {directory}')


def main():
    launched = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['plan', 'verify', 'render-jobs', 'prepare', 'probe', 'pilot', 'task', 'train', 'evaluate', 'status', 'report', 'export'])
    parser.add_argument('--config', type=Path, default=ROOT/'config.json')
    parser.add_argument('--domain', choices=['historical', 'simulation'])
    parser.add_argument('--id')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--mode', choices=['cpu', 'scheduler', 'direct'], default='cpu')
    parser.add_argument('--pilot-updates', type=int, default=32)
    parser.add_argument('--remote', default='/shared/share_mala/ymz2108/lambda-dt-v30')
    args = parser.parse_args()
    config = read(args.config)
    validate_config(config)
    if args.command == 'plan':
        for task in tasks(config):
            s = config[task['domain']]
            print(task['id'], s['epochs']*s['batches'], 'optimizer updates')
        print('24 fits by default. Grid points and gates do not train additional portfolio models.')
        return
    if args.command == 'render-jobs':
        if args.config.resolve() != (ROOT/'config.json').resolve():
            raise ValueError('Job rendering uses config.json; put a new campaign configuration there before staging.')
        render(config, args.remote)
        return
    if args.command == 'probe':
        print(__import__('json').dumps(hardware(), indent=2))
        return
    if args.command == 'verify':
        manifest = verify_payload()
        print(f'Verified {len(manifest["files"])} payload files. Private data transfer authorization must be checked separately.')
        return
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    if args.command in ['pilot', 'task', 'train', 'evaluate']:
        gpu_guard(args.device, args.mode)
    root, signature = campaign(config)
    if args.command == 'status':
        status(config, root)
        return
    if args.command in ['report', 'export']:
        if args.command == 'report':
            from evaluation import report
            report(config, root, signature)
        else:
            status(config, root)
            export(config, root, signature)
        return
    from training import device_setup, fit, evaluate
    device = device_setup(args.device, config['runtime']['threads'])
    if args.command == 'prepare':
        if args.domain is None:
            raise ValueError('Specify --domain historical or --domain simulation.')
        if args.domain == 'historical':
            from historical import prepare
        else:
            from simulation import prepare
        prepare(config, root, signature)
        return
    lookup = {task['id']: task for task in tasks(config)}
    if args.id not in lookup:
        raise ValueError('Use an exact task ID from run.py plan.')
    task = lookup[args.id]
    engine = engine_for(task['domain'], config, root, signature)
    if args.command in ['pilot', 'train', 'task']:
        finished = fit(engine, task, root, signature, device, config['runtime'],
                       pilot_updates=args.pilot_updates if args.command == 'pilot' else None)
        if not finished:
            raise SystemExit(75)
    if args.command in ['task', 'evaluate']:
        evaluate(engine, task, root, signature, device,
                 deadline=launched+config['runtime']['max_hours']*3600)


if __name__ == '__main__':
    try:
        main()
    except PauseRun as error:
        print(str(error), flush=True)
        raise SystemExit(75)
    except Exception:
        ROOT.joinpath('logs').mkdir(exist_ok=True)
        error = traceback.format_exc()
        path = ROOT/'logs'/f'failure_{time.time_ns()}.txt'
        path.write_text(error)
        print(f'Failure saved to {path}', file=sys.stderr)
        raise
