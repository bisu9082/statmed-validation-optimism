import sys, json, time, numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
NC=300; K=8; SEEDS=[1,2,3,4]
def gen(rho_y, sigma_a, seed):
    rng=np.random.default_rng(seed)
    Z=rng.normal(0,1,(NC,4)); b0=rng.normal(0,1,4); b0/=np.linalg.norm(b0)
    pc=1/(1+np.exp(-(2.2*(Z@b0)))); yc=rng.binomial(1,pc); prev=yc.mean()
    a=rng.normal(0,sigma_a,NC); w=rng.normal(0,1,K); rows=[]
    for c in range(NC):
        for _ in range(1+rng.poisson(1.5)):
            yr=yc[c] if rng.random()<rho_y else rng.binomial(1,prev)
            rows.append((c,yr,np.concatenate([Z[c]+rng.normal(0,0.3,4), a[c]*w+rng.normal(0,0.3,K)])))
    cl=np.array([r[0] for r in rows]);yy=np.array([r[1] for r in rows]);X=np.vstack([r[2] for r in rows])
    return X,yy,cl
def oicc(yy,cl):
    cs=np.unique(cl);k=len(cs);N=len(yy);g=yy.mean()
    ni=np.array([np.sum(cl==c) for c in cs]);mi=np.array([yy[cl==c].mean() for c in cs])
    MSB=np.sum(ni*(mi-g)**2)/(k-1);MSW=np.sum([np.sum((yy[cl==c]-yy[cl==c].mean())**2) for c in cs])/(N-k)
    n0=(N-np.sum(ni**2)/N)/(k-1);return max((MSB-MSW)/(MSB+(n0-1)*MSW+1e-12),0.0)
def cell(rho):
    nv=[];gp=[];ic=[]
    for s in SEEDS:
        X,yy,cl=gen(rho,1.5,s);ic.append(oicc(yy,cl))
        for split,store in [(StratifiedKFold(4,shuffle=True,random_state=s).split(X,yy),nv),
                            (StratifiedGroupKFold(4,shuffle=True,random_state=s).split(X,yy,groups=cl),gp)]:
            yv=[];pv=[]
            for tr,te in split:
                m=RandomForestClassifier(80,max_depth=12,n_jobs=-1,random_state=s).fit(X[tr],yy[tr])
                yv.append(yy[te]);pv.append(m.predict_proba(X[te])[:,1])
            store.append(roc_auc_score(np.concatenate(yv),np.concatenate(pv)))
    return float(np.mean(nv)),float(np.mean(gp)),float(np.mean(ic))
if __name__=="__main__":
    RHO=[0.0,0.25,0.5,0.75,1.0];cf=Path("/tmp/sim/cache_conc.json");C=json.load(open(cf)) if cf.exists() else {}
    for i in [int(x) for x in sys.argv[1].split(",")]:
        r=RHO[i];t=time.time();n,g,icc=cell(r)
        C[f"{r}"]={"rho_y":r,"naive":round(n,4),"grouped":round(g,4),"outcome_icc":round(icc,3),"gap_pp":round(100*(n-g),2)}
        print(f"rho_y={r}: outICC={icc:.3f} naive={n:.3f} grouped={g:.3f} gap={100*(n-g):.2f}pp ({time.time()-t:.1f}s)")
    json.dump(C,open(cf,"w"),indent=2)
