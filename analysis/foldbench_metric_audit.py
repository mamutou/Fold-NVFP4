#!/usr/bin/env python3
"""Independent FoldBench interface-metric audit.

Source: Nature Communications 2025, doi:10.1038/s41467-025-67127-3,
Source Data (MOESM4), Supplementary Tables 3 and 4.
The audit asks whether a high local lDDT can coexist with a failed DockQ
interface; it is a metric-discordance audit, not a new prediction run.
"""
from pathlib import Path
import pandas as pd

BASE = Path('.')
SRC = BASE / 'data/external/foldbench_MOESM4_source.xlsx'
OUT = BASE / 'tables'
MODELS = ['af3', 'AF3', 'Boltz-1', 'Boltz-2', 'Chai-1', 'HF3', 'Protenix']

rows = []
for sheet in ['Supplementary Table 3', 'Supplementary Table 4']:
    raw = pd.read_excel(SRC, sheet_name=sheet, header=None)
    d = raw.iloc[2:, :8].copy()
    d.columns = ['pdb', 'c1', 'c2', 'model', 'dockq', 'irmsd', 'lrmsd', 'lddt']
    d = d[d.model.isin(MODELS)]
    for c in ['dockq', 'irmsd', 'lrmsd', 'lddt']:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    d = d[d.dockq.notna() & d.lddt.notna()].copy()
    d['sheet'] = sheet
    d['model'] = d.model.replace({'af3': 'AF3'})
    rows.append(d)

d = pd.concat(rows, ignore_index=True)
d['dockq_fail'] = d.dockq < 0.23
d['local_high80'] = d.lddt >= 0.80
d['local_high85'] = d.lddt >= 0.85
d['local_high90'] = d.lddt >= 0.90
d['reverse'] = (d.dockq >= 0.23) & (d.lddt < 0.60)

def summarize(x):
    n = len(x)
    return pd.Series({
        'n_rows': n,
        'n_pdb': x.pdb.nunique(),
        'n_models': x.model.nunique(),
        'dockq_fail_lddt80': int((x.dockq_fail & x.local_high80).sum()),
        'frac_fail_lddt80': round(float((x.dockq_fail & x.local_high80).mean()), 4) if n else None,
        'dockq_fail_lddt85': int((x.dockq_fail & x.local_high85).sum()),
        'frac_fail_lddt85': round(float((x.dockq_fail & x.local_high85).mean()), 4) if n else None,
        'dockq_fail_lddt90': int((x.dockq_fail & x.local_high90).sum()),
        'frac_fail_lddt90': round(float((x.dockq_fail & x.local_high90).mean()), 4) if n else None,
        'reverse_dockq_ok_lddt_low': int(x.reverse.sum()),
    })

summary = summarize(d).to_frame().T
summary.insert(0, 'scope', 'FoldBench Tables 3+4')
summary.to_csv(OUT / 'table158_foldbench_metric_audit.csv', index=False)
by_model = pd.DataFrame([{'model': m, **summarize(g).to_dict()} for m, g in d.groupby('model')])
by_model.to_csv(OUT / 'table159_foldbench_metric_audit_by_model.csv', index=False)
d[['pdb', 'model', 'dockq', 'irmsd', 'lrmsd', 'lddt', 'sheet',
   'dockq_fail', 'local_high80', 'local_high85', 'local_high90', 'reverse']].to_csv(
    OUT / 'table160_foldbench_metric_rows.csv', index=False)
print(summary.to_string(index=False))
print('\nBy model:')
print(by_model[['model', 'n_rows', 'dockq_fail_lddt80', 'frac_fail_lddt80']].to_string(index=False))
