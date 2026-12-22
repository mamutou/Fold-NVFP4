#!/usr/bin/env python3
import csv, glob, os, re, subprocess, sys
from pathlib import Path

ROOT = Path('.')
DOCKQ_DIR = Path('/tmp/dockq-2.1.3/src/DockQ')
PY = '/tmp/dockq-venv/bin/python'
REF = ROOT / 'data/v2/refs/9P6J.cif'
ARMS = {
    'trunk_a4': ROOT / 'results/boltz1_a4_trunk20/9P6J/boltz_results_9P6J/predictions/9P6J',
    'diffusion_a4': ROOT / 'results/boltz1_modules9p6j/diffusion_only/boltz_results_9P6J/predictions/9P6J',
    'all_struct_a4': ROOT / 'results/boltz1_modules9p6j/all_struct/boltz_results_9P6J/predictions/9P6J',
}
out = []
for arm, d in ARMS.items():
    files = sorted(glob.glob(str(d / '*_model_*.cif')))
    for f in files:
        p = subprocess.run(
            [PY, 'DockQ.py', f, str(REF), '--short'],
            cwd=str(DOCKQ_DIR), text=True, capture_output=True
        )
        if p.returncode != 0:
            out.append({'arm': arm, 'sample': os.path.basename(f), 'dockq': '', 'status': 'error'})
            continue
        lines = [l for l in p.stdout.splitlines() if l.startswith('DockQ ')]
        if not lines:
            out.append({'arm': arm, 'sample': os.path.basename(f), 'dockq': '', 'status': 'no_line'})
            continue
        m = re.search(r'DockQ\s+([0-9.]+)', lines[-1])
        out.append({'arm': arm, 'sample': os.path.basename(f),
                    'dockq': m.group(1) if m else '', 'status': 'ok'})
with open(ROOT / 'tables/table192_dockq_9p6j_modules.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['arm', 'sample', 'dockq', 'status'])
    w.writeheader(); w.writerows(out)
print('rows', len(out))
