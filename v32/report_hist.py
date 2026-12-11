"""V32 historical report: gathers per-task summaries into report/*.csv (excluded from the campaign
signature, so it can be revised after the runs; the full analysis is done locally after download)."""
from pathlib import Path

import pandas as pd


def _gather(root, section, pattern='summary.csv', **tags):
    frames = []
    for f in sorted((Path(root)/section).glob(f'*/{pattern}')):
        try:
            d = pd.read_csv(f)
        except Exception:
            continue
        d.insert(0, 'task', f.parent.name)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def report(config, root):
    out = Path(root)/'report'
    out.mkdir(parents=True, exist_ok=True)
    tables = {'h1_summary': ('h1', 'summary.csv'), 'h1bench_summary': ('h1bench', 'summary.csv'),
              'b2_summary': ('b2', 'summary.csv'), 'a1_summary': ('a1', 'summary.csv'),
              'h2_teacher_benchmark': ('h2prep', 'teacher_benchmark.csv'), 'd2_rho': ('d2diag', 'rho.csv'),
              'evaluation_summary': ('evaluations', 'summary.csv'), 'evaluation_episodes': ('evaluations', 'episodes.csv')}
    lines = []
    for name, (section, pattern) in tables.items():
        d = _gather(root, section, pattern)
        if len(d):
            d.to_csv(out/f'{name}.csv', index=False)
        lines.append(f'{name}: {len(d)} rows')
    (out/'README.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)
    return out
