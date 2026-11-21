import sys, json, time, numpy as np, pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
import ehr as E
def load(cohort):
    df=pd.read_csv(E.F, na_values=['?'], low_memory=False)
    df['y']=(df['readmitted']=='<30').astype(int)
    if cohort=='repeat':
        vc=df['patient_nbr'].value_counts(); df=df[df['patient_nbr'].isin(vc[vc>=2].index)].copy()
    for c in E.CAT: df[c]=df[c].astype('category').cat.codes
    X=df[E.NUM+E.CAT].apply(pd.to_numeric,errors='coerce').to_numpy()
    return X, df['y'].to_numpy(), df['patient_nbr'].to_numpy()
def run(regime,seed,X,y,g):
    sp=(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y) if regime=='naive'
        else StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,groups=g))
    yv=[];pv=[]
    for tr,te in sp:
        m=HistGradientBoostingClassifier(max_iter=200,max_depth=6,learning_rate=0.06,random_state=seed).fit(X[tr],y[tr])
        p=m.predict_proba(X[te])[:,1]; yv.append(y[te]);pv.append(p)
    y2=np.concatenate(yv);p2=np.concatenate(pv); return roc_auc_score(y2,p2),brier_score_loss(y2,p2)
cohort=sys.argv[1]; regime=sys.argv[2]; seed=int(sys.argv[3])
X,y,g=load(cohort); t=time.time(); auc,br=run(regime,seed,X,y,g)
cf=Path(f"/tmp/ehr/cache_{cohort}.json"); C=json.load(open(cf)) if cf.exists() else {}
C.setdefault(regime,{})[str(seed)]={"auc":round(auc,4),"brier":round(br,4)}
json.dump(C,open(cf,"w"),indent=2)
print(f"{cohort}/{regime} seed{seed}: AUC={auc:.4f} ({time.time()-t:.1f}s)")
