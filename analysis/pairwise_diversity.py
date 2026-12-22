#!/usr/bin/env python3
"""Pairwise CA-RMSD diversity for a 20-sample arm."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, './analysis')
from metrics import load_chains, kabsch

root = Path(sys.argv[1])
cifs = sorted(root.glob('*_model_*.cif'), key=lambda p: int(p.stem.split('_')[-1]))
coords = []
for p in cifs:
    ch = load_chains(p)
    # concatenate chains in deterministic order
    names = sorted(ch)
    coords.append(np.concatenate([ch[n]['ca'] for n in names], axis=0))
n = len(coords)
D = np.zeros((n, n), dtype=float)
for i in range(n):
    for j in range(i + 1, n):
        D[i, j] = D[j, i] = kabsch(coords[i], coords[j])
vals = D[np.triu_indices(n, 1)]

# single-linkage clusters at 2 A
parent = list(range(n))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a,b):
    ra, rb = find(a), find(b)
    if ra != rb: parent[rb] = ra
for i in range(n):
    for j in range(i+1, n):
        if D[i,j] <= 2.0: union(i,j)
clusters = {}
for i in range(n): clusters.setdefault(find(i), []).append(i)
sizes = sorted((len(v) for v in clusters.values()), reverse=True)
print(json.dumps({
    'n': n, 'median_pairwise': float(np.median(vals)), 'q25': float(np.percentile(vals,25)),
    'q75': float(np.percentile(vals,75)), 'max_pairwise': float(vals.max()),
    'n_clusters_2A': len(sizes), 'largest_cluster_frac': float(sizes[0]/n) if sizes else None,
    'cluster_sizes': sizes,
}, indent=1))
