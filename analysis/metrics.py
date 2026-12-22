"""Fold-NVFP4 metrics: CA lDDT, RMSD, pLDDT calibration from Boltz-2 outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import gemmi
import numpy as np
from scipy.stats import spearmanr, linregress


def load_chains(path: Path):
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    model = st[0]
    out = {}
    for chain in model:
        poly = chain.get_polymer()
        seq, ca = [], []
        for res in poly:
            info = gemmi.find_tabulated_residue(res.name)
            if info is None or not info.is_amino_acid():
                continue
            atom = None
            for a in res:
                if a.name == "CA":
                    atom = a
                    break
            if atom is None:
                continue
            seq.append(info.one_letter_code)
            ca.append([atom.pos.x, atom.pos.y, atom.pos.z])
        if len(ca) >= 3:
            out[chain.name] = {"seq": "".join(seq), "ca": np.asarray(ca, dtype=np.float64)}
    return out


def seq_identity(a: str, b: str) -> float:
    # simple global identity via difflib-free DP (needleman-wunsch, match=1, gap=-1)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0
    # band-free full DP is fine for <= 900 aa
    prev = np.zeros(m + 1, dtype=np.int16)
    for i in range(1, n + 1):
        cur = np.empty(m + 1, dtype=np.int16)
        cur[0] = -i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = max(prev[j - 1] + (1 if ai == b[j - 1] else 0),
                         prev[j] - 1, cur[j - 1] - 1)
        prev = cur
    return max(0.0, float(prev[m]) / max(n, m))


def kabsch(P, Q):
    """Rotate/translate P onto Q; return RMSD."""
    Pc = P - P.mean(0)
    Qc = Q - Q.mean(0)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    Pr = Pc @ R.T
    return float(np.sqrt(((Pr - Qc) ** 2).sum(1).mean()))


def lddt_ca(ref: np.ndarray, mod: np.ndarray, cutoff=15.0, radii=(0.5, 1.0, 2.0, 4.0)):
    L = len(ref)
    dref = np.linalg.norm(ref[:, None, :] - ref[None, :, :], axis=-1)
    dmod = np.linalg.norm(mod[:, None, :] - mod[None, :, :], axis=-1)
    mask = (dref < cutoff) & (~np.eye(L, dtype=bool))
    n = mask.sum(1)
    diff = np.abs(dref - dmod)
    hits = np.zeros((len(radii), L), dtype=np.float64)
    for k, r in enumerate(radii):
        hits[k] = ((diff < r) & mask).sum(1)
    per_res = hits.sum(0) / np.maximum(len(radii) * n, 1)
    return float(per_res.mean()), per_res


def calibration(plddt: np.ndarray, obs: np.ndarray):
    p = np.asarray(plddt, dtype=np.float64).reshape(-1)
    o = np.asarray(obs, dtype=np.float64).reshape(-1)
    n = min(len(p), len(o))
    p, o = p[:n], o[:n]
    if n < 10:
        return {}
    rho = spearmanr(p, o).correlation
    slope = linregress(p, o).slope
    # ECE over 10 pLDDT bins
    bins = np.clip((p / 10).astype(int), 0, 9)
    ece = 0.0
    for b in range(10):
        m = bins == b
        if m.sum():
            ece += (m.sum() / n) * abs(o[m].mean() - p[m].mean() / 100.0)
    conf_wrong = float(((p > 70) & (o < 0.5)).mean())
    return {"calib_spearman": float(rho), "calib_slope": float(slope),
            "ece": float(ece), "conf_wrong": conf_wrong}


def align_pairs(a: str, b: str):
    """Global alignment; return matched (i, j) index pairs."""
    n, m = len(a), len(b)
    dp = np.zeros((n + 1, m + 1), dtype=np.int16)
    dp[:, 0] = -np.arange(n + 1)
    dp[0, :] = -np.arange(m + 1)
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            dp[i, j] = max(
                dp[i - 1, j - 1] + (1 if ai == b[j - 1] else -1),
                dp[i - 1, j] - 1,
                dp[i, j - 1] - 1,
            )
    i, j, pairs = n, m, []
    while i > 0 and j > 0:
        if dp[i, j] == dp[i - 1, j - 1] + (1 if a[i - 1] == b[j - 1] else -1):
            if a[i - 1] == b[j - 1]:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i, j] == dp[i - 1, j] - 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def match_chains(ref, pred):
    used, pairs = set(), []
    for pc, pv in pred.items():
        best, best_id = None, -1.0
        for rc, rv in ref.items():
            if rc in used:
                continue
            ident = seq_identity(pv["seq"], rv["seq"])
            if ident > best_id:
                best, best_id = rc, ident
        if best is not None and best_id >= 0.35:
            used.add(best)
            pairs.append((pc, best, best_id))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ref_dir, pred_dir = Path(args.ref), Path(args.pred)
    rows = []
    with open(args.targets) as f:
        targets = list(csv.DictReader(f))

    for t in targets:
        tid = t["id"]
        struct_dir = pred_dir / tid
        cif = struct_dir / f"{tid}_model_0.cif"
        conf = struct_dir / f"confidence_{tid}_model_0.json"
        plddt_npz = struct_dir / f"plddt_{tid}_model_0.npz"
        if not cif.exists():
            print(f"[skip] {tid}: no prediction {cif}")
            continue
        try:
            ref = load_chains(ref_dir / f"{tid}.cif")
            pred = load_chains(cif)
        except Exception as exc:
            print(f"[skip] {tid}: parse error {exc}")
            continue
        pairs = match_chains(ref, pred)
        if not pairs:
            print(f"[skip] {tid}: no chain match")
            continue

        plddt = None
        if plddt_npz.exists():
            plddt = np.load(plddt_npz)["plddt"].reshape(-1)

        # per-chain offsets into the global pLDDT vector (input chain order)
        offsets, acc = {}, 0
        for name, val in pred.items():
            offsets[name] = acc
            acc += len(val["seq"])

        ref_parts, pred_parts, plddt_parts = [], [], []
        for pc, rc, ident in pairs:
            pv, rv = pred[pc], ref[rc]
            aln = align_pairs(pv["seq"], rv["seq"])
            if len(aln) < 10:
                continue
            pi = np.array([x[0] for x in aln])
            ri = np.array([x[1] for x in aln])
            ref_parts.append(rv["ca"][ri])
            pred_parts.append(pv["ca"][pi])
            if plddt is not None and len(plddt) == acc:
                plddt_parts.append(plddt[offsets[pc] + pi])
        if not ref_parts:
            print(f"[skip] {tid}: alignment too short")
            continue
        ref_ca = np.concatenate(ref_parts)
        pred_ca = np.concatenate(pred_parts)
        rmsd = kabsch(pred_ca, ref_ca)
        lddt, per_res = lddt_ca(ref_ca, pred_ca)

        row = {"id": tid, "kind": t.get("kind", ""), "length": t.get("length", ""),
               "n_res": len(ref_ca), "rmsd_ca": rmsd, "lddt_ca": lddt}
        if conf.exists():
            c = json.loads(conf.read_text())
            for k in ["ptm", "iptm", "complex_plddt", "complex_iplddt", "confidence_score"]:
                if k in c:
                    row[k] = c[k]
        if plddt is not None:
            row["plddt_mean"] = float(plddt.mean())
        if plddt_parts and sum(len(x) for x in plddt_parts) == len(per_res):
            row.update(calibration(np.concatenate(plddt_parts), per_res))
        rows.append(row)

    if not rows:
        raise SystemExit("no rows")
    keys = sorted({k for r in rows for k in r})
    order = ["id", "kind", "length", "n_res", "lddt_ca", "rmsd_ca", "plddt_mean",
             "ptm", "iptm", "complex_plddt", "complex_iplddt", "confidence_score",
             "calib_spearman", "calib_slope", "ece", "conf_wrong"]
    keys = [k for k in order if k in keys] + [k for k in keys if k not in order]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
