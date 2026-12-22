#!/usr/bin/env python3
"""Target-disjoint empirical sample-level risk control (pilot; clustered samples)."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "tables/table86_persample_bad_basin_oof.csv")
targets = sorted(df.target.unique())
# deterministic 5-fold target split
folds = {t: i % 5 for i, t in enumerate(targets)}
df["fold"] = df.target.map(folds)


def choose_threshold(risk: np.ndarray, y: np.ndarray, alpha: float):
    """Largest coverage threshold whose +1-corrected bad-pass rate <= alpha."""
    order = np.argsort(risk)
    best = None
    for k in range(1, len(risk) + 1):
        t = risk[order[k - 1]]
        passed = risk <= t
        n = int(passed.sum())
        bad = int((y[passed] == 1).sum())
        rate = (bad + 1) / (n + 1)
        if rate <= alpha:
            best = (float(t), n, bad, float(rate))
    return best


def evaluate(score_col: str, increasing: bool = True):
    rows = []
    for alpha in (0.05, 0.10, 0.20):
        all_pass, all_bad = 0, 0
        target_cov = []
        for f in range(5):
            cal = df[df.fold != f]
            test = df[df.fold == f]
            s_cal = cal[score_col].to_numpy(float)
            if not increasing:
                s_cal = -s_cal
            y_cal = cal.y.to_numpy(int)
            ch = choose_threshold(s_cal, y_cal, alpha)
            if ch is None:
                target_cov.append(0.0)
                continue
            t = ch[0]
            s_test = test[score_col].to_numpy(float)
            if not increasing:
                s_test = -s_test
            passed = s_test <= t
            all_pass += int(passed.sum())
            all_bad += int((test.y.to_numpy(int)[passed] == 1).sum())
            target_cov.append(float(passed.mean()))
        coverage = all_pass / len(df)
        bad_rate = all_bad / max(all_pass, 1)
        rows.append({
            "score": score_col,
            "alpha": alpha,
            "coverage": coverage,
            "bad_pass": all_bad,
            "bad_rate": bad_rate,
            "mean_target_coverage": float(np.mean(target_cov)),
        })
    return rows

rows = []
rows += evaluate("risk_context", True)
rows += evaluate("plddt", False)
out = ROOT / "tables/table142_sample_conformal.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(pd.DataFrame(rows).to_string(index=False))
