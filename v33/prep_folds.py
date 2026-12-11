#!/usr/bin/env python3
"""Rebuild V31's walk-forward prepared folds on this Mac (no CBS).

Uses the SAME code (v32/historical.prepare_fold, a copy of V31's) and the SAME payload data cache
(v32/payload) and V31's own config, so the universe and the 120 teachers match V31. Output goes to
v33/results/prep/<fold>/ (licensed-data derived, gitignored). Usage: python prep_folds.py f2017 [f2019 ...]"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V32 = HERE.parent/'v32'
sys.path.insert(0, str(V32))

from runtime import digest, read  # noqa: E402  (v32 modules, used read-only)
import historical as h31  # noqa: E402

config = read(HERE.parent/'v31_cbs'/'config.json')
signature = digest(dict(config=config, code=hashlib.sha256((V32/'historical.py').read_bytes()).hexdigest(),
                        payload=read(V32/'payload'/'manifest.json')))
root = HERE/'results'/'prep'
for name in sys.argv[1:]:
    out = h31.prepare_fold(config, root, signature, h31.fold_by_name(config, name))
    print(json.dumps(dict(fold=name, out=str(out), signature=signature)), flush=True)
