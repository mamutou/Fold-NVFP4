import sys, numpy as np
from pathlib import Path
sys.path.insert(0, "./analysis")
from metrics import load_chains, match_chains, align_pairs, lddt_ca
import gemmi


def load_chains_bf(path: Path):
    st = gemmi.read_structure(str(path)); st.setup_entities(); model = st[0]; out = {}
    for chain in model:
        poly = chain.get_polymer(); seq, ca, bf = [], [], []
        for res in poly:
            info = gemmi.find_tabulated_residue(res.name)
            if info is None or not info.is_amino_acid(): continue
            atom = next((a for a in res if a.name == "CA"), None)
            if atom is None: continue
            seq.append(info.one_letter_code); ca.append([atom.pos.x, atom.pos.y, atom.pos.z]); bf.append(float(atom.b_iso))
        if len(ca) >= 3: out[chain.name] = {"seq": "".join(seq), "ca": np.asarray(ca), "bf": np.asarray(bf) / 100.0}
    return out


def collect(ref_path, pred_path):
    ref = load_chains(ref_path); pred = load_chains_bf(pred_path); ps, ys = [], []
    for pc, rc, _ in match_chains(ref, pred):
        aln = align_pairs(pred[pc]["seq"], ref[rc]["seq"])
        if len(aln) < 10: continue
        pi = [x[0] for x in aln]; ri = [x[1] for x in aln]
        _, per_res = lddt_ca(ref[rc]["ca"][ri], pred[pc]["ca"][pi])
        ps.extend(pred[pc]["bf"][pi].tolist()); ys.extend(per_res.tolist())
    return np.asarray(ps), np.asarray(ys)


def pava(x, y):
    order = np.argsort(x); xs = x[order]; yv = y[order]; w = np.ones_like(xs)
    sw = w.copy(); sy = yv * w; sx = xs * w; i = 0
    while i < len(sy) - 1:
        if sy[i] / sw[i] > sy[i + 1] / sw[i + 1] + 1e-15:
            sw[i] += sw[i + 1]; sy[i] += sy[i + 1]; sx[i] += sx[i + 1]
            sw = np.delete(sw, i + 1); sy = np.delete(sy, i + 1); sx = np.delete(sx, i + 1)
            if i > 0: i -= 1
        else: i += 1
    return sx / sw, sy / sw


def apply_map(x, xm, ym): return np.interp(x, xm, ym, left=ym[0], right=ym[-1])
def ece(p, y, bins=10):
    idx = np.clip((p * bins).astype(int), 0, bins - 1); out = 0.; n = len(p)
    for b in range(bins):
        m = idx == b
        if m.sum(): out += (m.sum() / n) * abs(p[m].mean() - y[m].mean())
    return float(out)
def brier(p, y): return float(np.mean((p - y) ** 2))

BASE = Path(".")
held = ["9P6J", "10OK", "33AU", "9UV0", "24KU"]
data = {}
for t in held:
    cif = next((BASE / f"results/calib_conf_nvfp4/{t}_s42").rglob(f"{t}_model_0.cif"))
    data[t] = collect(BASE / f"data/v2/refs/{t}.cif", cif)
    print("loaded", t, len(data[t][0]))

rows = []
for t in held:
    fit = [u for u in held if u != t]
    X = np.concatenate([data[u][0] for u in fit]); Y = np.concatenate([data[u][1] for u in fit])
    xm, ym = pava(X, Y)
    p, y = data[t]; pc = apply_map(p, xm, ym)
    rows.append(dict(target=t, n=len(p), plddt_mean=float(p.mean()), lddt_mean=float(y.mean()),
                     ece_before=ece(p, y), ece_after=ece(pc, y),
                     brier_before=brier(p, y), brier_after=brier(pc, y),
                     pass88_before=int((p >= .88).sum()), pass88_after=int((pc >= .88).sum()),
                     pass_mean_lddt_before=float(y[p >= .88].mean()) if (p >= .88).any() else float("nan"),
                     pass_mean_lddt_after=float(y[pc >= .88].mean()) if (pc >= .88).any() else float("nan")))
    print(rows[-1])

cols = ["target","n","plddt_mean","lddt_mean","ece_before","ece_after","brier_before","brier_after","pass88_before","pass88_after","pass_mean_lddt_before","pass_mean_lddt_after"]
out = BASE / "tables/table31_posthoc_calibration.csv"
out.write_text(",".join(cols) + "\n" + "\n".join(",".join(str(r[k]) for k in cols) for r in rows) + "\n")
print("wrote", out)
