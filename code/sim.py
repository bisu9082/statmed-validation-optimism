import sys, json, time
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

NC=300; K=8; SEEDS=[1,2,3,4]; NTREE=80
def gen(sigma_a, delta, seed):
    rng=np.random.default_rng(seed)
    PSIG=4
    tC=rng.uniform(0,1,NC)
    Z=rng.normal(0,1,(NC,PSIG))                  # signal latents
    b0=rng.normal(0,1,PSIG); b0/=np.linalg.norm(b0)
    bp=rng.normal(0,1,PSIG); bp-=bp.dot(b0)*b0; bp/=np.linalg.norm(bp)  # orthogonal
    theta=delta*(tC-0.5)                          # concept rotation over time
    bt=np.cos(theta)[:,None]*b0[None,:]+np.sin(theta)[:,None]*bp[None,:]
    logit=2.2*np.sum(bt*Z,axis=1)
    p=1/(1+np.exp(-logit)); y=rng.binomial(1,p)
    a=rng.normal(0,sigma_a,NC); w=rng.normal(0,1,K)
    rows=[]
    for c in range(NC):
        m=1+rng.poisson(1.5)
        for _ in range(m):
            xsig=Z[c]+rng.normal(0,0.3,PSIG)
            xnu =a[c]*w+rng.normal(0,0.3,K)
            rows.append((c,tC[c],y[c],np.concatenate([xsig,xnu])))
    cl=np.array([r[0] for r in rows]);tm=np.array([r[1] for r in rows])
    yy=np.array([r[2] for r in rows]);X=np.vstack([r[3] for r in rows])
    return X,yy,cl,tm

def agg(cl_te, yy_te, prob):
    # report/cluster-level: mean prob, label = cluster label
    out={}
    for c in np.unique(cl_te):
        mask=cl_te==c; out[c]=(yy_te[mask][0], prob[mask].mean())
    yv=np.array([v[0] for v in out.values()]); pv=np.array([v[1] for v in out.values()])
    return yv,pv

def rf(seed): return RandomForestClassifier(n_estimators=NTREE,max_depth=12,n_jobs=-1,random_state=seed)

def one_cell(sigma_a, delta):
    naive=[];grouped=[];temporal=[]
    for s in SEEDS:
        X,yy,cl,tm=gen(sigma_a,delta,s)
        # naive row CV
        skf=StratifiedKFold(4,shuffle=True,random_state=s); yv=[];pv=[]
        for tr,te in skf.split(X,yy):
            m=rf(s).fit(X[tr],yy[tr]); p=m.predict_proba(X[te])[:,1]
            a1,a2=agg(cl[te],yy[te],p); yv.append(a1);pv.append(a2)
        naive.append(roc_auc_score(np.concatenate(yv),np.concatenate(pv)))
        # grouped CV
        sgk=StratifiedGroupKFold(4,shuffle=True,random_state=s); yv=[];pv=[]
        for tr,te in sgk.split(X,yy,groups=cl):
            m=rf(s).fit(X[tr],yy[tr]); p=m.predict_proba(X[te])[:,1]
            a1,a2=agg(cl[te],yy[te],p); yv.append(a1);pv.append(a2)
        grouped.append(roc_auc_score(np.concatenate(yv),np.concatenate(pv)))
        # temporal holdout
        tr=tm<0.7; te=tm>=0.7
        m=rf(s).fit(X[tr],yy[tr]); p=m.predict_proba(X[te])[:,1]
        a1,a2=agg(cl[te],yy[te],p); temporal.append(roc_auc_score(a1,a2))
    f=lambda a:(float(np.mean(a)),float(np.std(a,ddof=1)))
    return {"naive":f(naive),"grouped":f(grouped),"temporal":f(temporal)}

if __name__=="__main__":
    sl=sys.argv[1]; idx=int(sys.argv[2])
    LEAK=[0.0,0.75,1.5,2.5,4.0]; DRIFT=[0.0,0.75,1.5,2.5,4.0]
    if sl=="A": sigma_a=LEAK[idx]; delta=0.0; key=f"A_{sigma_a}"
    else:       sigma_a=1.5; delta=DRIFT[idx]; key=f"B_{delta}"
    t=time.time(); r=one_cell(sigma_a,delta); r["sec"]=round(time.time()-t,1)
    cf=Path("/tmp/sim/cache_sim.json"); C=json.load(open(cf)) if cf.exists() else {}
    C[key]={"sigma_a":sigma_a,"delta":delta,**r}; json.dump(C,open(cf,"w"),indent=2)
    print(key, "naive %.3f grouped %.3f temporal %.3f (%.1fs)"%(r["naive"][0],r["grouped"][0],r["temporal"][0],r["sec"]))
