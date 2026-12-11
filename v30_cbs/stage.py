"""Create a portable, checksummed snapshot; never modify the parent project."""
import argparse
import ast
from pathlib import Path
import shutil
import subprocess

from runtime import ROOT, atomic_json, lock, read, sha


def stage(source, raw=False):
    source = Path(source).resolve()
    target = ROOT/'payload'
    with lock(ROOT/'stage.lock'):
        if target.exists():
            raise RuntimeError('payload already exists; use a separate V30 folder to change its source/data.')
        temporary = ROOT/'payload.staging'
        temporary.mkdir(exist_ok=True)
        pending = ['lambda_rtg_v27', 'rtg_evaluation_v26', 'joint_evaluation_v27']
        copied = set()
        while pending:
            module = pending.pop()
            if module in copied or not (source/f'{module}.py').is_file():
                continue
            path = source/f'{module}.py'
            text = path.read_text()
            for node in ast.walk(ast.parse(text)):
                names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                         else [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
                pending.extend(n.split('.')[0] for n in names)
            destination = temporary/'legacy'/path.name
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(path, destination)
            copied.add(module)
        shutil.copy2(source/'v26_base_config.json', temporary/'legacy/v26_base_config.json')
        if raw:
            inputs = ['MSP500LIST.csv', 'data/raw/wrds_sp500_daily_membership_long.csv']
        else:
            base = 'data/processed/full_universe_masked/wrds_sp500_full_masked_compact_20120101_20241231'
            inputs = [base+'.npz', base+'_metadata.json']
            meta = read(source/inputs[1])
            if len(meta['permnos']) <= 500:
                raise RuntimeError('Need the unselected full-universe cache, not a later-selected 500-stock matrix.')
        for name in inputs:
            path = source/name
            with path.open('rb') as stream:
                if stream.read(100).startswith(b'version https://git-lfs.github.com/spec'):
                    raise RuntimeError(f'Materialize Git LFS data first: {name}')
            destination = temporary/'inputs'/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        git = ['git', '-c', 'filter.lfs.process=', '-c', 'filter.lfs.required=false', '-C', str(source)]
        commit = subprocess.run(git+['rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(git+['status', '--short'], capture_output=True, text=True).stdout
        files = {str(p.relative_to(temporary)): sha(p) for p in temporary.rglob('*') if p.is_file()}
        atomic_json(temporary/'manifest.json', dict(files=files, source_commit=commit,
            source_worktree_status=dirty, input_mode='raw' if raw else 'full_universe_cache',
            limitation='Prepared cache inherits earlier missing/delisting-return handling; no new data-quality claim.',
            license='Private research data. Verify WRDS/CBS storage authorization before transfer.'))
        temporary.rename(target)
        print(f'Staged {len(files)} files, {sum(p.stat().st_size for p in target.rglob("*") if p.is_file())/2**20:.1f} MiB')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=ROOT.parent)
    parser.add_argument('--raw', action='store_true', help='Transfer 1.3 GB raw data instead of the ~46 MB cache.')
    args = parser.parse_args()
    stage(args.source, args.raw)
