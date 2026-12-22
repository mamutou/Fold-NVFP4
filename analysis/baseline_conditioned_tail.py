#!/usr/bin/env python3
"""Baseline-conditioned global assembly-tail analysis (80 targets, 15 samples/arm).

Question: does NVFP4 create new >10 Å samples, or only amplify targets that
already have >10 Å samples under BF16?
"""
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
d = pd.read_csv(BASE / 'results/v2main_samples.csv')
g = (d.groupby(['id', 'kind', 'cond'])
       .agg(n=('whole_rmsd', 'size'),
            bad=('whole_rmsd', lambda x: int((x > 10).sum())))
       .reset_index())
p = g.pivot(index=['id', 'kind'], columns='cond', values='bad').dropna().reset_index()
p['delta_bad'] = p.nvfp4 - p.bf16
p.to_csv(BASE / 'tables/table154_baseline_conditioned_tail.csv', index=False)

print('targets:', len(p))
print('BF16 bad samples:', int(p.bf16.sum()), '/', int((p.bf16 + (15 - p.bf16)).sum()))
print('NVFP4 bad samples:', int(p.nvfp4.sum()))
print('identical bad count:', int((p.delta_bad == 0).sum()))
print('NVFP4 > BF16:', int((p.delta_bad > 0).sum()), 'NVFP4 < BF16:', int((p.delta_bad < 0).sum()))
print('baseline-safe -> quantized-bad:',
      int(((p.bf16 == 0) & (p.nvfp4 > 0)).sum()))
print('baseline-bad -> quantized-bad:',
      int(((p.bf16 > 0) & (p.nvfp4 > 0)).sum()), '/', int((p.bf16 > 0).sum()))
print('Pearson/Spearman:',
      round(p[['bf16', 'nvfp4']].corr().iloc[0, 1], 3),
      round(p[['bf16', 'nvfp4']].corr(method='spearman').iloc[0, 1], 3))
print('\nTargets that increase by >=3 bad samples:')
print(p[p.delta_bad >= 3].sort_values('delta_bad', ascending=False).to_string(index=False))
print('\nIntermediate baseline targets:')
print(p[(p.bf16 > 0) & (p.bf16 < 15)].sort_values('bf16', ascending=False).to_string(index=False))
