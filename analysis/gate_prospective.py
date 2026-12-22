import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from pathlib import Path
BASE=Path('.')
d=pd.read_csv(BASE/'results/v2main_samples.csv'); d=d[d.cond=='nvfp4'].copy()
g=d.groupby(['id','seed']).agg(plddt=('plddt_mean','median'),ptm=('ptm','median'),lddt=('lddt','median')).reset_index()
g['y']=(g.lddt<=0.85).astype(int)
targets=sorted(g.id.unique()); val=set(targets[::2]); train=g[~g.id.isin(val)]; test=g[g.id.isin(val)&(g.seed==44)].copy()
sc=StandardScaler().fit(train[['plddt','ptm']]); m=LogisticRegression(max_iter=2000,C=0.5).fit(sc.transform(train[['plddt','ptm']]),train.y)
test['pred']=m.predict_proba(sc.transform(test[['plddt','ptm']]))[:,1]
rows=[]
for name, prob, pred, th in [
    ('pLDDT', 1-test.plddt, test.plddt>=0.88, 0.88),
    ('logistic_plddt_ptm', test.pred, test.pred>=np.quantile(test.pred,1-29/len(test)), float(np.quantile(test.pred,1-29/len(test)))),
]:
    bad=((test.y==1)&pred).sum(); npass=pred.sum()
    rows.append(dict(model=name,auc=roc_auc_score(test.y,prob),threshold=th,n=len(test),bad_total=int(test.y.sum()),pass_n=int(npass),bad_pass=int(bad),false_pass_rate=bad/max(npass,1)))
print(pd.DataFrame(rows).round(3).to_string(index=False))
pd.DataFrame(rows).to_csv(BASE/'tables/table46_gate_prospective.csv',index=False)
print('wrote table46')
