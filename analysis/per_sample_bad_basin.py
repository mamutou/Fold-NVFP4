#!/usr/bin/env python3
"""Per-sample bad-basin risk model with leave-one-target-out validation.

Uses only features available without the reference structure: pLDDT, pTM,
ipTM, within-target confidence ranks/dispersion and the precision condition.
The label is a bad basin (whole-complex RMSD > 10 A).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import LeaveOneGroupOut

BASE = Path('.')
RNG = np.random.default_rng(42)


def build(df, source):
    d = df.copy()
    if source == 'v2':
        d = d.rename(columns={'id': 'target', 'cond': 'condition', 'plddt_mean': 'plddt'})
        d['rmsd'] = d['whole_rmsd']
        d['y'] = (d['rmsd'] > 10).astype(int)
    else:
        d['plddt'] = d['plddt']
        d['rmsd'] = d['rmsd']
        d['y'] = (d['rmsd'] > 10).astype(int)
    d['ptm'] = d['ptm'].astype(float)
    d['iptm'] = d['iptm'].fillna(0).astype(float)
    d['is_dimer'] = d['target'].isin(d.loc[d.get('kind', '') == 'dimer', 'target']).astype(int) if 'kind' in d else 0
    g = d.groupby(['target', 'condition'], sort=False)
    d['plddt_c'] = d['plddt'] - g['plddt'].transform('median')
    d['iptm_c'] = d['iptm'] - g['iptm'].transform('median')
    d['plddt_rank'] = g['plddt'].rank(pct=True)
    d['iptm_rank'] = g['iptm'].rank(pct=True)
    d['plddt_std'] = g['plddt'].transform('std').fillna(0)
    d['iptm_std'] = g['iptm'].transform('std').fillna(0)
    for c in ['bf16', 'fp8', 'nvfp4']:
        d[f'cond_{c}'] = (d['condition'] == c).astype(int)
    return d


def features(d):
    return [
        'plddt', 'ptm', 'iptm',
        'plddt_c', 'iptm_c', 'plddt_rank', 'iptm_rank',
        'plddt_std', 'iptm_std',
        'cond_bf16', 'cond_fp8', 'cond_nvfp4',
    ]


def make_model():
    return HistGradientBoostingClassifier(
        max_iter=160, learning_rate=0.06, max_leaf_nodes=7,
        min_samples_leaf=20, l2_regularization=1.0,
        class_weight='balanced', random_state=42,
    )


def oof_predict(X, y, groups):
    pred = np.full(len(y), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        m = make_model().fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    return pred


def within_target_auc(y, pred, groups):
    vals = []
    for g in np.unique(groups):
        m = groups == g
        if len(np.unique(y[m])) < 2:
            continue
        vals.append(roc_auc_score(y[m], pred[m]))
    return (float(np.mean(vals)) if vals else float('nan'), len(vals))


def top_capture(y, risk, frac=0.10):
    n = max(1, int(round(len(y) * frac)))
    idx = np.argsort(-risk)[:n]
    return float(y[idx].mean()), n


def boot_auc(y, risk, groups, n=400):
    vals = []
    ug = np.unique(groups)
    for _ in range(n):
        pick = RNG.choice(ug, len(ug), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], risk[idx]))
    if not vals:
        return (float('nan'), float('nan'))
    return tuple(np.quantile(vals, [0.025, 0.975]))


def metrics(y, risk, groups):
    auc = roc_auc_score(y, risk)
    ap = average_precision_score(y, risk)
    w_auc, n_w = within_target_auc(y, risk, groups)
    top10, n10 = top_capture(y, risk, 0.10)
    top20, n20 = top_capture(y, risk, 0.20)
    # threshold at 90% specificity on low-risk controls
    thr = np.quantile(risk[y == 0], 0.90)
    sens90 = float((risk[y == 1] >= thr).mean())
    lo, hi = boot_auc(y, risk, groups)
    return {
        'auc': auc, 'auc_lo': lo, 'auc_hi': hi, 'ap': ap,
        'within_target_auc': w_auc, 'n_within_targets': n_w,
        'top10_bad_frac': top10, 'top20_bad_frac': top20,
        'sens_at_spec90': sens90, 'threshold_spec90': thr,
        'n': len(y), 'bad': int(y.sum()), 'prevalence': float(y.mean()),
    }


v2 = build(pd.read_csv(BASE / 'results/v2main_samples.csv'), 'v2')
ext = build(pd.read_csv(BASE / 'tables/table61_global_metric_samples.csv'), 'ext')
# ext has no kind column; all external20 targets are dimers/monomers already
# embedded in their reference labels, but do not add a target-derived feature.
if 'kind' not in ext.columns:
    ext['is_dimer'] = np.nan
F = features(v2)
F_rel = ['plddt_c', 'iptm_c', 'plddt_rank', 'iptm_rank', 'plddt_std', 'iptm_std',
         'cond_bf16', 'cond_fp8', 'cond_nvfp4']
assert all(f in ext.columns for f in F)
X = v2[F].to_numpy(float)
X_rel = v2[F_rel].to_numpy(float)
y = v2['y'].to_numpy(int)
groups = v2['target'].to_numpy()
Xe = ext[F].to_numpy(float)
ye = ext['y'].to_numpy(int)
ge = ext['target'].to_numpy()

# OOF model and two univariate baselines
risk = oof_predict(X, y, groups)
risk_relative = oof_predict(X_rel, y, groups)
risk_plddt = -v2['plddt'].to_numpy(float)
risk_iptm = -v2['iptm'].to_numpy(float)

# External holdout: fit on all 80 targets, test on 20 external targets
m = make_model().fit(X, y)
risk_e = m.predict_proba(Xe)[:, 1]
risk_e_plddt = -ext['plddt'].to_numpy(float)

rows = []
for name, r, yy, gg in [
    ('80-target OOF pLDDT only', risk_plddt, y, groups),
    ('80-target OOF ipTM only', risk_iptm, y, groups),
    ('80-target OOF relative-only model', risk_relative, y, groups),
    ('80-target OOF context model', risk, y, groups),
]:
    rows.append({'evaluation': name, **metrics(yy, r, gg)})
for name, r, yy, gg in [
    ('external20 pLDDT only', risk_e_plddt, ye, ge),
    ('external20 context model', risk_e, ye, ge),
]:
    rows.append({'evaluation': name, **metrics(yy, r, gg)})
summary = pd.DataFrame(rows)
summary.to_csv(BASE / 'tables/table87_persample_bad_basin_summary.csv', index=False)

out = v2[['target', 'condition', 'sample', 'kind', 'rmsd', 'plddt', 'ptm', 'iptm', 'y']].copy()
out['risk_context'] = risk
out['risk_relative'] = risk_relative
out['risk_plddt'] = risk_plddt
out['risk_iptm'] = risk_iptm
out.to_csv(BASE / 'tables/table86_persample_bad_basin_oof.csv', index=False)

# risk deciles
dec = out.copy()
dec['bin'] = pd.qcut(dec['risk_context'], 10, labels=False, duplicates='drop') + 1
bins = dec.groupby('bin').agg(n=('y', 'size'), bad=('y', 'sum'), bad_frac=('y', 'mean'),
                              median_rmsd=('rmsd', 'median')).reset_index()
bins.to_csv(BASE / 'tables/table88_persample_risk_bins.csv', index=False)

ext_out = ext[['cohort', 'target', 'condition', 'sample', 'rmsd', 'plddt', 'ptm', 'iptm', 'y']].copy()
ext_out['risk_context'] = risk_e
ext_out['risk_plddt'] = risk_e_plddt
ext_out.to_csv(BASE / 'tables/table89_persample_external_predictions.csv', index=False)

print(summary.to_string(index=False))
print('\nTop-risk bins:')
print(bins.to_string(index=False))
