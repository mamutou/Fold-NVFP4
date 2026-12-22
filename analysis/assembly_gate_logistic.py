import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_auc_score
BASE='.'
a=pd.read_csv(f'{BASE}/tables/table14_confidence_gap.csv')
b=pd.read_csv(f'{BASE}/tables/table10_80target_precision.csv')[['id','nvfp4_ptm','bf16_ptm']]
d=a.merge(b,on='id',how='left')
d['y']=(d.lddt_nvfp4<=0.85).astype(int)
for feats,name in [(['plddt_nvfp4'],'plddt'),(['plddt_nvfp4','nvfp4_ptm'],'plddt+ptm'),(['plddt_nvfp4','nvfp4_ptm','plddt_bf16'],'plddt+ptm+bf16')]:
 X=d[feats].fillna(d[feats].mean()).values; y=d.y.values
 pred=np.zeros(len(y))
 for tr,te in LeaveOneOut().split(X):
  sc=StandardScaler().fit(X[tr]); m=LogisticRegression(max_iter=2000,C=0.5).fit(sc.transform(X[tr]),y[tr])
  pred[te]=m.predict_proba(sc.transform(X[te]))[:,1]
 print(name,'AUC',round(roc_auc_score(y,pred),3),'n',len(y),'bad',y.sum())
 d[name+'_pred']=pred
d.to_csv(f'{BASE}/tables/table42_assembly_gate_logistic.csv',index=False)
print('wrote table42')
