import pandas as pd, numpy as np
from pathlib import Path
BASE=Path('.')
files=list((BASE/'results/v2main_metrics').glob('*.csv'))
d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
d=d[d.cond.isin(['bf16','fp8','nvfp4'])]
rows=[]
for (tid,kind,cond),g in d.groupby(['id','kind','cond']):
    n=len(g); p1=float((g.whole_rmsd>1).mean()); p2=float((g.whole_rmsd>2).mean()); p5=float((g.whole_rmsd>5).mean())
    rows.append(dict(target=tid,kind=kind,condition=cond,n=n,p_tail_1A=p1,p_tail_2A=p2,p_tail_5A=p5,median=float(g.whole_rmsd.median())))
out=pd.DataFrame(rows).sort_values(['kind','target','condition'])
out.to_csv(BASE/'tables/table39_tail_occupancy.csv',index=False)
print(out.groupby(['kind','condition'])[['p_tail_1A','p_tail_2A','p_tail_5A']].mean().round(3).to_string())
print('rows',len(out),'wrote table39')
