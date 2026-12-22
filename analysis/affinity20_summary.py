#!/usr/bin/env python3
"""Summarize the 20-compound affinity panel: 3 targets x 6 seed/arm cells x 20 compounds."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path('.')
pairs = pd.read_csv(ROOT / 'data/affinity/pairs20.csv')
rows = []
for uid, g in pairs.groupby('uid'):
    for seed in (42, 43, 44):
        for cond in ('bf16', 'nvfp4'):
            vals, ys, probs = [], [], []
            for r in g.itertuples():
                stem = f'{uid}_{r.chembl}'
                p = ROOT / 'results/affinity20' / cond / f's{seed}' / stem / f'boltz_results_{stem}' / 'predictions' / stem / f'affinity_{stem}.json'
                if not p.exists():
                    continue
                d = json.load(open(p))
                vals.append(float(d['affinity_pred_value']))
                probs.append(float(d['affinity_probability_binary']))
                ys.append(float(r.pchembl))
            if len(vals) < 3:
                rows.append(dict(target=uid, seed=seed, arm=cond, n=len(vals), status='incomplete'))
                continue
            vals = np.asarray(vals); ys = np.asarray(ys)
            rho = spearmanr(ys, -vals).correlation
            rows.append(dict(
                target=uid, seed=seed, arm=cond, n=len(vals), status='ok',
                rho=float(rho), mae=float(np.mean(np.abs((6 - vals) - ys))),
                prob_mean=float(np.mean(probs)),
            ))
df = pd.DataFrame(rows)
out = ROOT / 'tables/table144_affinity20.csv'
df.to_csv(out, index=False)
print(df.round(3).to_string(index=False))
print('\nMEAN BY ARM/SEED')
print(df[df.status == 'ok'].groupby(['arm', 'seed'])[['rho', 'mae', 'prob_mean']].mean().round(4).to_string())
print('WROTE', out)
