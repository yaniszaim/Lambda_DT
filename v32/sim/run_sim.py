#!/usr/bin/env python3
"""V32 simulator half: plan / worker / status / report. Each worker runs tasks one by one (1 thread)."""
import argparse
import itertools
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

from simcore import SIM_ROOT, Busy, atomic_json, campaign, done, lock, mark_done, read


def cells(cfg):
    g = cfg['sd']['grid']
    return [dict(dispersion=d, persistence=p, noise=n, horizon=h)
            for d, p, n, h in itertools.product(g['dispersion'], g['persistence'], g['noise'], g['horizon'])]


def tasks(cfg):
    out = []
    for arm in cfg['sf']['arms']:
        for s in cfg['seeds']:
            out.append(dict(id=f'sf_{arm}_s{s}', module='sf', arm=arm, seed=s))
    for regime in ['plus', 'zero', 'minus']:
        for s in cfg['seeds']:
            out.append(dict(id=f'sb_{regime}_s{s}', module='sb', regime=regime, seed=s))
    for market in cfg['sa']['markets']:
        for arm in ['intent', 'hindsight']:
            for s in cfg['seeds']:
                out.append(dict(id=f'sa_{market}_{arm}_s{s}', module='sa', market=market, arm=arm, seed=s))
    for h in cfg['se']['heterogeneity']:
        for s in cfg['seeds']:
            out.append(dict(id=f'se_h{h:g}_s{s}', module='se', heterogeneity=h, seed=s))
    for i, cell in enumerate(cells(cfg)):
        labels = ['lam', 'prt', 'rtg', 'vtg']
        for label in labels:
            for s in cfg['seeds']:
                out.append(dict(id=f'sd_c{i:02d}_{label}_s{s}', module='sd', cell=cell, cell_index=i, label=label, seed=s))
    return out


def execute(cfg, task):
    import importlib
    mod = importlib.import_module(task['module'])
    return mod.run(cfg, task, task['seed'])


def worker(cfg, root, signature, name):
    plan = tasks(cfg)
    failed = set()
    print(f'[{name}] {len(plan)} tasks', flush=True)
    while True:
        progressed = remaining = False
        for t in plan:
            if t['id'] in failed or done(root, t['id'], signature):
                continue
            remaining = True
            try:
                with lock(root/'claims'/f'{t["id"]}.lock'):
                    if done(root, t['id'], signature):
                        continue
                    start = time.time()
                    print(f'[{name}] {time.strftime("%H:%M:%S")} start {t["id"]}', flush=True)
                    result = execute(cfg, t)
                    atomic_json(root/'tasks'/t['id']/'result.json', result)
                    mark_done(root, t['id'], signature, seconds=time.time()-start)
                    print(f'[{name}] done {t["id"]} in {time.time()-start:.0f}s', flush=True)
                    progressed = True
            except Busy:
                continue
            except Exception:
                failed.add(t['id'])
                path = root/'failures'/f'{t["id"]}_{time.time_ns()}.txt'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(traceback.format_exc())
                print(f'[{name}] FAILED {t["id"]} -> {path}', flush=True)
                continue
            if progressed:
                break
        if not remaining or not progressed:
            break
    left = [t['id'] for t in plan if not done(root, t['id'], signature)]
    print(f'[{name}] exiting; {len(left)} tasks not complete; failed here: {sorted(failed)}', flush=True)
    if not left:
        try:
            with lock(root/'report.lock'):
                from report_sim import report
                report(cfg, root, signature)
        except Busy:
            pass


def status(cfg, root, signature):
    plan = tasks(cfg)
    by = {}
    for t in plan:
        by.setdefault(t['module'], [0, 0])
        by[t['module']][1] += 1
        by[t['module']][0] += done(root, t['id'], signature)
    total = sum(v[0] for v in by.values())
    for k, (d, n) in by.items():
        print(f'{k}: {d}/{n}')
    fails = list((root/'failures').glob('*.txt')) if (root/'failures').exists() else []
    print(f'{total}/{len(plan)} simulator tasks complete; failure records: {len(fails)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['plan', 'worker', 'status', 'report'])
    ap.add_argument('--config', type=Path, default=SIM_ROOT/'config.json')
    ap.add_argument('--only', nargs='*')
    args = ap.parse_args()
    cfg = read(args.config)
    if args.command == 'plan':
        plan = tasks(cfg)
        from collections import Counter
        print(Counter(t['module'] for t in plan), len(plan))
        return
    root, signature = campaign(cfg)
    if args.command == 'worker':
        os.environ.setdefault('OMP_NUM_THREADS', '1')
        worker(cfg, root, signature, os.environ.get('SIM_WORKER', str(os.getpid())))
    elif args.command == 'status':
        status(cfg, root, signature)
    else:
        from report_sim import report
        report(cfg, root, signature)


if __name__ == '__main__':
    main()
