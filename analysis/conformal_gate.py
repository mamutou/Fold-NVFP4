import pandas as pd, numpy as np
from pathlib import Path
BASE=Path('.')
d=pd.read_csv(BASE/'results/v2main_samples.csv'); d=d[d.cond=='nvfp4'].copy()
g=d.groupby(['id','kind','seed']).agg(plddt=('plddt_mean','median'),lddt=('lddt','median')).reset_index()
g['bad']=(g.lddt<=0.85).astype(int)
targets=sorted(g.id.unique()); test_targets=set(targets[::2])
cal=g[~g.id.isin(test_targets)&g.seed.isin([42,43])].copy()
test=g[g.id.isin(test_targets)&(g.seed==44)].copy()
# split conformal risk control: loss = bad & pass; Hoeffding UCB
def ucb(k,n,delta=0.1):
    from scipy.stats import beta
    return float(beta.ppf(1-delta, k+1, n-k))

rows=[]
for alpha in [0.05,0.10,0.15]:
 best=None
 for lam in np.arange(0.50,0.991,0.01):
  p=cal.plddt>=lam; k=int((cal.bad.values & p.values).sum()); n=len(cal)
  u=ucb(k,n)
  cov=float(p.mean())
  if u<=alpha and (best is None or cov>best[0]): best=(cov,float(lam),k,n,u)
 if best is None:
  rows.append(dict(alpha=alpha,method='conformal',lambda_=np.nan,cal_cov=0,cal_bad_pass=0,cal_ucb=0,test_pass=0,test_bad_pass=0,test_false_pass=np.nan,test_coverage=0))
 else:
  cov,lam,k,n,u=best; p=test.plddt>=lam; bad=int((test.bad.values & p.values).sum()); npass=int(p.sum())
  rows.append(dict(alpha=alpha,method='conformal',lambda_=lam,cal_cov=cov,cal_bad_pass=k,cal_ucb=u,test_pass=npass,test_bad_pass=bad,test_false_pass=bad/max(npass,1),test_coverage=npass/len(test)))
# fixed pLDDT baseline
for alpha in [0.05,0.10,0.15]:
 p=test.plddt>=0.88; bad=int((test.bad.values & p.values).sum()); npass=int(p.sum())
 rows.append(dict(alpha=alpha,method='pLDDT_0.88',lambda_=0.88,cal_cov=np.nan,cal_bad_pass=np.nan,cal_ucb=np.nan,test_pass=npass,test_bad_pass=bad,test_false_pass=bad/max(npass,1),test_coverage=npass/len(test)))
out=pd.DataFrame(rows); print(out.round(3).to_string(index=False)); out.to_csv(BASE/'tables/table51_conformal_gate.csv',index=False)
print('cal n',len(cal),'test n',len(test),'bad cal',int(cal.bad.sum()),'bad test',int(test.bad.sum()))
