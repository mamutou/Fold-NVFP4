import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, "./analysis")
from metrics import load_chains, match_chains, align_pairs, lddt_ca, kabsch
BASE=Path('.'); rows=[]
base=pd.read_csv(BASE/'tables/table14_confidence_gap.csv')[['id','rmsd_bf16','lddt_bf16']].rename(columns={'id':'target','rmsd_bf16':'bf16_rmsd','lddt_bf16':'bf16_lddt'})
for target in ['9PIR','28SQ','9ZXY','9X87','12FC','25XZ']:
 ref=load_chains(BASE/f'data/v2/refs/{target}.cif')
 for cond in ['trunk_only','diffusion_only','token_only']:
  od=BASE/f'results/interaction_law/{cond}/{target}_s42'; vals=[]
  for s in range(5):
   fs=list(od.rglob(f'{target}_model_{s}.cif'))
   if not fs: continue
   pred=load_chains(fs[0]); ra=[]; pa=[]
   for pc,rc,_ in match_chains(ref,pred):
    aln=align_pairs(pred[pc]['seq'],ref[rc]['seq'])
    if len(aln)>10: ra.append(ref[rc]['ca'][[x[1] for x in aln]]); pa.append(pred[pc]['ca'][[x[0] for x in aln]])
   if not ra: continue
   r=np.concatenate(ra); p=np.concatenate(pa); vals.append((lddt_ca(r,p)[0],kabsch(p,r)))
  if vals:
   a=np.asarray(vals); rows.append(dict(target=target,condition=cond,n=len(a),rmsd=float(np.median(a[:,1])),lddt=float(np.median(a[:,0]))))
# existing controls and 9P6J
m=pd.read_csv(BASE/'tables/table48_module_matrix.csv')
for target in ['9P6J','12FC','25XZ']:
 for _,r in m[m.target==target].iterrows():
  if r.condition in ['trunk_only','diffusion_only','token_only']:
   rows.append(dict(target=target,condition=r.condition,n=int(r.n),rmsd=float(r.rmsd),lddt=float(r.lddt)))
d=pd.DataFrame(rows).drop_duplicates(['target','condition']).merge(base,on='target',how='left')
d['delta_vs_bf16']=d.rmsd-d.bf16_rmsd
d=d.sort_values(['target','condition']); print(d.round(3).to_string(index=False)); d.to_csv(BASE/'tables/table54_interaction_law.csv',index=False)
