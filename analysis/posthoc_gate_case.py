import sys, numpy as np
from pathlib import Path
sys.path.insert(0, "./analysis")
from metrics import load_chains, match_chains, align_pairs, lddt_ca
import gemmi

def load_bf(path):
    st=gemmi.read_structure(str(path)); st.setup_entities(); out={}
    for ch in st[0]:
        seq=[]; ca=[]; bf=[]
        for res in ch.get_polymer():
            info=gemmi.find_tabulated_residue(res.name)
            if info is None or not info.is_amino_acid(): continue
            a=next((x for x in res if x.name=="CA"),None)
            if a is None: continue
            seq.append(info.one_letter_code); ca.append([a.pos.x,a.pos.y,a.pos.z]); bf.append(a.b_iso/100.)
        if len(ca)>=3: out[ch.name]={"seq":"".join(seq),"ca":np.asarray(ca),"bf":np.asarray(bf)}
    return out

def collect(refp,predp):
    ref=load_chains(refp); pred=load_bf(predp); ps=[]; ys=[]
    for pc,rc,_ in match_chains(ref,pred):
        aln=align_pairs(pred[pc]["seq"],ref[rc]["seq"])
        if len(aln)<10: continue
        pi=[x[0] for x in aln]; ri=[x[1] for x in aln]
        _,per=lddt_ca(ref[rc]["ca"][ri],pred[pc]["ca"][pi])
        ps.extend(pred[pc]["bf"][pi].tolist()); ys.extend(per.tolist())
    return np.asarray(ps),np.asarray(ys)

def pava(x,y):
    o=np.argsort(x); xs=x[o]; yv=y[o]; sw=np.ones_like(xs); sy=yv.copy(); sx=xs.copy(); i=0
    while i<len(sy)-1:
        if sy[i]/sw[i] > sy[i+1]/sw[i+1]+1e-15:
            sw[i]+=sw[i+1]; sy[i]+=sy[i+1]; sx[i]+=sx[i+1]
            sw=np.delete(sw,i+1); sy=np.delete(sy,i+1); sx=np.delete(sx,i+1)
            if i>0: i-=1
        else: i+=1
    return sx/sw,sy/sw

def ece(p,y,bins=10):
    idx=np.clip((p*bins).astype(int),0,bins-1); n=len(p); o=0.
    for b in range(bins):
        m=idx==b
        if m.sum(): o+=(m.sum()/n)*abs(p[m].mean()-y[m].mean())
    return float(o)

BASE=Path(".")
official=["10OK","24KU","26AO","33AU","35WL","9PIR","9UV0","9V62","9Z0O"]
xs=[];ys=[]
for t in official:
    cif=next((BASE/f"results/lesion10/official/{t}").rglob(f"{t}_model_0.cif"))
    p,y=collect(BASE/f"data/v2/refs/{t}.cif",cif); xs.append(p); ys.append(y)
X=np.concatenate(xs); Y=np.concatenate(ys); xm,ym=pava(X,Y)
cif=next((BASE/"results/calib_all_nvfp4/9P6J_s42").rglob("9P6J_model_0.cif"))
p,y=collect(BASE/"data/v2/refs/9P6J.cif",cif); pc=np.interp(p,xm,ym,left=ym[0],right=ym[-1])
print(dict(n=len(p),plddt_mean=float(p.mean()),lddt_mean=float(y.mean()),ece_before=ece(p,y),ece_after=ece(pc,y),brier_before=float(np.mean((p-y)**2)),brier_after=float(np.mean((pc-y)**2)),pass88_before=int((p>=.88).sum()),pass88_after=int((pc>=.88).sum()),pass_lddt_before=float(y[p>=.88].mean()),pass_lddt_after=float(y[pc>=.88].mean())))
