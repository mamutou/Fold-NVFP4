#!/usr/bin/env python3
"""Contact retention for trunk-only vs BF16, generic target/path pairs."""
import sys, pathlib
import numpy as np
sys.path.insert(0, './analysis')
from metrics import load_chains

BASE = pathlib.Path('.')


def contacts(path):
    ch = load_chains(path)
    names = sorted(ch, key=lambda c: len(ch[c]['seq']), reverse=True)[:2]
    if len(names) < 2:
        return None
    ca1, ca2 = ch[names[0]]['ca'], ch[names[1]]['ca']
    d = np.linalg.norm(ca1[:, None, :] - ca2[None, :, :], axis=2)
    ii, jj = np.where(d < 8.0)
    return set(zip(ii.tolist(), jj.tolist()))


def cifs(d):
    return sorted(pathlib.Path(d).glob('*.cif'))


def run(target, bf16_dir, trunk_dir):
    ref_sets = [s for p in cifs(bf16_dir) if (s := contacts(p))]
    if not ref_sets:
        return {'target': target, 'n_bf16': 0, 'n_trunk': 0, 'median_retention': None}
    # consensus: contacts in at least 50% of BF16 samples
    allc = {}
    for s in ref_sets:
        for c in s:
            allc[c] = allc.get(c, 0) + 1
    ref = {c for c, n in allc.items() if n >= 0.5 * len(ref_sets)}
    vals = []
    for p in cifs(trunk_dir):
        s = contacts(p)
        if s:
            vals.append(len(s & ref) / len(ref) if ref else float('nan'))
    return {'target': target, 'n_bf16': len(ref_sets), 'n_ref': len(ref),
            'n_trunk': len(vals), 'median_retention': float(np.median(vals)) if vals else None,
            'q1': float(np.percentile(vals, 25)) if vals else None,
            'q3': float(np.percentile(vals, 75)) if vals else None}


pairs = [
    ('9P6J', 'results/interaction_9p6j_20s/bf16/boltz_results_9P6J/predictions/9P6J',
     'results/trunk_only20/9P6J/boltz_results_9P6J/predictions/9P6J'),
]
for t in ['12VU', '27HH', '28WR', '9SLT', '9UWB']:
    pairs.append((t, f'results/external20/bf16/{t}/boltz_results_{t}/predictions/{t}',
                  f'results/external_trunk20/{t}/boltz_results_{t}/predictions/{t}'))
rows = []
for t, b, tr in pairs:
    r = run(t, BASE / b, BASE / tr)
    rows.append(r); print(r, flush=True)
import csv
with open(BASE / 'tables/table182_contact_retention_trunk.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print('wrote table182')
