import sys, json, time
import numpy as np
from pathlib import Path
sys.path.insert(0,"/tmp/sim")
import sim as S
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
GS=[1,2,3]  # grid seeds
LEV=[0.0,0.75,1.5,2.5,4.0]

def cell(sigma_a, delta):
    naive=[];grp=[];tmp=[]
    for s in GS:
        X,yy,cl,tm=S.gen(sigma_a,delta,s)
        skf=StratifiedKFold(4,shuffle=True,random_state=s);yv=[];pv=[]
        for tr,te in skf.split(X,yy):
            m=S.rf(s).fit(X[tr],yy[tr]);p=m.predict_proba(X[te])[:,1]
            a,b=S.agg(cl[te],yy[te],p);yv.append(a);pv.append(b)
        naive.append(roc_auc_score(np.concatenate(yv),np.concatenate(pv)))
        sgk=StratifiedGroupKFold(4,shuffle=True,random_state=s);yv=[];pv=[]
        for tr,te in sgk.split(X,yy,groups=cl):
            m=S.rf(s).fit(X[tr],yy[tr]);p=m.predict_proba(X[te])[:,1]
            a,b=S.agg(cl[te],yy[te],p);yv.append(a);pv.append(b)
        grp.append(roc_auc_score(np.concatenate(yv),np.concatenate(pv)))
        tr=tm<0.7;te=tm>=0.7
        m=S.rf(s).fit(X[tr],yy[tr]);p=m.predict_proba(X[te])[:,1]
        a,b=S.agg(cl[te],yy[te],p);tmp.append(roc_auc_score(a,b))
    return float(np.mean(naive)),float(np.mean(grp)),float(np.mean(tmp))

def measure_icc(sigma_a):
    # standard one-way random-effects ICC(1), averaged over nuisance features
    X,yy,cl,tm=S.gen(sigma_a,0.0,7)
    nu=X[:,4:]
    import numpy as np
    clusters=np.unique(cl); k=len(clusters); N=len(cl)
    iccs=[]
    for kk in range(nu.shape[1]):
        x=nu[:,kk]; grand=x.mean()
        ni=np.array([np.sum(cl==c) for c in clusters])
        mi=np.array([x[cl==c].mean() for c in clusters])
        SSB=np.sum(ni*(mi-grand)**2); MSB=SSB/(k-1)
        SSW=np.sum([(x[cl==c]-x[cl==c].mean())**2 .sum() if False else np.sum((x[cl==c]-x[cl==c].mean())**2) for c in clusters]); MSW=SSW/(N-k)
        n0=(N-np.sum(ni**2)/N)/(k-1)
        icc=(MSB-MSW)/(MSB+(n0-1)*MSW+1e-12)
        iccs.append(max(icc,0.0))
    return float(np.mean(iccs))

if __name__=="__main__":
    which=sys.argv[1]
    cf=Path("/tmp/sim/cache_grid.json"); C=json.load(open(cf)) if cf.exists() else {}
    if which=="icc":
        C.setdefault("icc",{})
        for sa in LEV: C["icc"][str(sa)]=round(measure_icc(sa),3)
        json.dump(C,open(cf,"w"),indent=2); print("ICC:",C["icc"])
    else:
        idxs=[int(x) for x in sys.argv[2].split(",")]  # flat cell indices 0..24
        C.setdefault("grid",{})
        for idx in idxs:
            i,j=divmod(idx,5); sa,dl=LEV[i],LEV[j]; t=time.time()
            n,g,tp=cell(sa,dl); C["grid"][f"{i}_{j}"]={"sigma_a":sa,"delta":dl,"naive":round(n,4),"grouped":round(g,4),"temporal":round(tp,4)}
            print(f"[{idx}] sa={sa} d={dl}: naive {n:.3f} grp {g:.3f} tmp {tp:.3f} ({time.time()-t:.1f}s)")
        json.dump(C,open(cf,"w"),indent=2)
