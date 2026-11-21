import sys, json, time, numpy as np
from pathlib import Path
sys.path.insert(0,"/tmp/sim"); import sim as S
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
SEEDS=[1,2,3]
def mk(name,seed):
    if name=="logit": return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.06, random_state=seed)
def cell(name, sigma_a, delta):
    nv=[];gp=[];tp=[]
    for s in SEEDS:
        X,yy,cl,tm=S.gen(sigma_a,delta,s)
        skf=StratifiedKFold(4,shuffle=True,random_state=s);yv=[];pv=[]
        for tr,te in skf.split(X,yy):
            m=mk(name,s).fit(X[tr],yy[tr]);a,b=S.agg(cl[te],yy[te],m.predict_proba(X[te])[:,1]);yv.append(a);pv.append(b)
        nv.append(roc_auc_score(np.concatenate(yv),np.concatenate(pv)))
        sgk=StratifiedGroupKFold(4,shuffle=True,random_state=s);yv=[];pv=[]
        for tr,te in sgk.split(X,yy,groups=cl):
            m=mk(name,s).fit(X[tr],yy[tr]);a,b=S.agg(cl[te],yy[te],m.predict_proba(X[te])[:,1]);yv.append(a);pv.append(b)
        gp.append(roc_auc_score(np.concatenate(yv),np.concatenate(pv)))
        tr=tm<0.7;te=tm>=0.7;m=mk(name,s).fit(X[tr],yy[tr]);a,b=S.agg(cl[te],yy[te],m.predict_proba(X[te])[:,1]);tp.append(roc_auc_score(a,b))
    return float(np.mean(nv)),float(np.mean(gp)),float(np.mean(tp))
if __name__=="__main__":
    name=sys.argv[1]; slice_=sys.argv[2]; idxs=[int(x) for x in sys.argv[3].split(",")]
    LEV=[0.0,1.5,4.0]  # low, mid, high (3 points suffice for robustness)
    cf=Path("/tmp/sim/cache_robust.json");C=json.load(open(cf)) if cf.exists() else {}
    for i in idxs:
        if slice_=="A": sa,dl=LEV[i],0.0
        else: sa,dl=1.5,LEV[i]
        t=time.time();n,g,tp=cell(name,sa,dl)
        C[f"{name}_{slice_}_{i}"]={"model":name,"slice":slice_,"sigma_a":sa,"delta":dl,"naive":round(n,4),"grouped":round(g,4),"temporal":round(tp,4)}
        print(f"{name} {slice_}[{i}] sa={sa} d={dl}: n{n:.3f} g{g:.3f} t{tp:.3f} ({time.time()-t:.1f}s)")
    json.dump(C,open(cf,"w"),indent=2)
