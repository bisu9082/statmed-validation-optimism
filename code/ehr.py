import sys, json, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
F="/sessions/optimistic-eloquent-pascal/mnt/claude_research/antipandemic/ehr/diabetic_data.csv"
NUM=['time_in_hospital','num_lab_procedures','num_procedures','num_medications',
     'number_outpatient','number_emergency','number_inpatient','number_diagnoses']
CAT=['race','gender','age','admission_type_id','discharge_disposition_id','admission_source_id',
     'max_glu_serum','A1Cresult','insulin','change','diabetesMed','metformin','medical_specialty']
def load():
    df=pd.read_csv(F, na_values=['?'])
    df['y']=(df['readmitted']=='<30').astype(int)
    for c in CAT: df[c]=df[c].astype('category').cat.codes  # -1 for NaN
    X=df[NUM+CAT].apply(pd.to_numeric, errors='coerce')
    return X.to_numpy(), df['y'].to_numpy(), df['patient_nbr'].to_numpy()
def model(seed): return HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, random_state=seed)
def run(regime, seed, X, y, g):
    if regime=='naive': sp=StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)
    else: sp=StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,groups=g)
    yv=[];pv=[]
    for tr,te in sp:
        m=model(seed).fit(X[tr],y[tr]); p=m.predict_proba(X[te])[:,1]; yv.append(y[te]);pv.append(p)
    y2=np.concatenate(yv);p2=np.concatenate(pv)
    return roc_auc_score(y2,p2), brier_score_loss(y2,p2)
if __name__=="__main__":
    regime=sys.argv[1]; seed=int(sys.argv[2])
    X,y,g=load(); t=time.time(); auc,br=run(regime,seed,X,y,g)
    from pathlib import Path
    cf=Path("/tmp/ehr/cache_ehr.json"); C=json.load(open(cf)) if cf.exists() else {}
    C.setdefault(regime,{})[str(seed)]={"auc":round(auc,4),"brier":round(br,4)}
    json.dump(C,open(cf,"w"),indent=2)
    print(f"{regime} seed{seed}: AUC={auc:.4f} Brier={br:.4f} ({time.time()-t:.1f}s)")

def repeat_and_icc():
    import pandas as pd, numpy as np
    df=pd.read_csv(F, na_values=['?'], low_memory=False)
    df['y']=(df['readmitted']=='<30').astype(int)
    vc=df['patient_nbr'].value_counts(); rep=vc[vc>=2].index
    sub=df[df['patient_nbr'].isin(rep)].copy()
    # ICC of numeric features by patient (repeat cohort), ANOVA ICC(1)
    def icc1(x, cl):
        cl=np.asarray(cl); x=np.asarray(x,float); ok=~np.isnan(x); x,cl=x[ok],cl[ok]
        cs=np.unique(cl); k=len(cs); N=len(x); grand=x.mean()
        ni=np.array([np.sum(cl==c) for c in cs]); mi=np.array([x[cl==c].mean() for c in cs])
        MSB=np.sum(ni*(mi-grand)**2)/(k-1); MSW=np.sum([np.sum((x[cl==c]-x[cl==c].mean())**2) for c in cs])/(N-k)
        n0=(N-np.sum(ni**2)/N)/(k-1); return max((MSB-MSW)/(MSB+(n0-1)*MSW+1e-12),0.0)
    iccs={c:round(icc1(sub[c].values, sub['patient_nbr'].values),3) for c in NUM}
    return len(sub), sub['y'].mean(), iccs
if __name__=="__main__" and len(sys.argv)>1 and sys.argv[1]=="info":
    n,prev,iccs=repeat_and_icc()
    print("repeat-cohort rows:",n,"prev:",round(prev,4))
    print("feature ICC(1) by patient:",iccs)
    print("mean numeric ICC:",round(np.mean(list(iccs.values())),3))
