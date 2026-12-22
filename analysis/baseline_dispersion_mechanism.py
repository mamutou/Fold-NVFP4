#!/usr/bin/env python3
"""Test baseline dispersion as a candidate amplification mechanism.

The test is deliberately negative/boundary: dispersion can correlate with
amplification inside the 80-target Boltz-2 panel, but it is not a universal
predictor once external targets and models are included.
"""
import pandas as pd
from pathlib import Path

BASE = Path('.')
s = pd.read_csv(BASE / 'results/v2main_samples.csv')
b = s[s.cond == 'bf16']
q = s[s.cond == 'nvfp4']
g = b.groupby('id').agg(
    kind=('kind', 'first'),
    bf_bad=('whole_rmsd', lambda x: int((x > 10).sum())),
    bf_med=('whole_rmsd', 'median'),
    bf_std=('whole_rmsd', 'std'),
    n_res=('n_res', 'first'),
    interface_n=('interface_n', 'first'),
)
qg = q.groupby('id').agg(q_bad=('whole_rmsd', lambda x: int((x > 10).sum())))
t = g.join(qg)
t['delta_bad'] = t.q_bad - t.bf_bad

# External 20-sample anchor values from the manuscript's audited tables
# (9P6J table100; 9X23 table145; 25YD table S3).
ext = pd.DataFrame([
    dict(target='9P6J', model='Boltz-2', bf16_bad=6, nvfp4_bad=15, bf16_std=8.69, note='80-panel target; 20-sample audit'),
    dict(target='9X23', model='Boltz-2', bf16_bad=0, nvfp4_bad=20, bf16_std=0.54, note='external; 20-sample audit'),
    dict(target='25YD', model='Boltz-2', bf16_bad=0, nvfp4_bad=18, bf16_std=float('nan'), note='external; 5-sample std not comparable'),
])
rows = []
for kind, d in [('all', t), ('dimer', t[t.kind == 'dimer']), ('dimer_no_9P6J', t[(t.kind == 'dimer') & (t.index != '9P6J')])]:
    rows.append(dict(scope=kind, n=len(d),
                     spearman_std_delta=round(float(d.bf_std.rank().corr(d.delta_bad.rank())), 3),
                     pearson_std_delta=round(float(d.bf_std.corr(d.delta_bad)), 3),
                     spearman_badcount_delta=round(float(d.bf_bad.rank().corr(d.delta_bad.rank())), 3)))
out = pd.DataFrame(rows)
out.to_csv(BASE / 'tables/table161_baseline_dispersion_mechanism.csv', index=False)
ext.to_csv(BASE / 'tables/table162_external_dispersion_anchor.csv', index=False)
print(out.to_string(index=False))
print(ext.to_string(index=False))
