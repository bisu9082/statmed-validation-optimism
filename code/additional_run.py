from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score

CODE = "/sessions/optimistic-eloquent-pascal/work/code"
sys.path.insert(0, CODE)
import validate_and_reanalyse as base  # staged, n_jobs=1
OUT = Path("/sessions/optimistic-eloquent-pascal/work/verified_results")

def metrics(y, p, t=0.5):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {"n":int(len(y)),"positive_n":int(y.sum()),"auc":float(roc_auc_score(y,p)),
            "brier":float(brier_score_loss(y,p)),"sensitivity":float(tp/(tp+fn)),
            "specificity":float(tn/(tn+fp)),"ppv":float(tp/(tp+fp)) if tp+fp else None,
            "tp":int(tp),"fp":int(fp),"tn":int(tn),"fn":int(fn)}

def calibration_summary(y, p):
    eps=1e-6; pc=np.clip(p,eps,1-eps); lp=logit(pc).reshape(-1,1)
    cal=LogisticRegression(penalty=None,solver="lbfgs",max_iter=1000); cal.fit(lp,y)
    obs=float(y.mean()); exp=float(p.mean())
    return {"calibration_intercept":float(cal.intercept_[0]),"calibration_slope":float(cal.coef_[0][0]),
            "observed_over_expected":float(obs/exp) if exp else None,
            "observed_prevalence":obs,"mean_predicted_risk":exp}

def net_benefit(y,p,thr):
    rows={}; n=len(y); prev=y.mean()
    for pt in thr:
        w=pt/(1-pt); pred=(p>=pt).astype(int)
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        rows[round(float(pt),2)]=float(tp/n - fp/n*w)
    return rows

def prepare_variant(case_strategy):
    train=base.prepare(base.RAW_TRAIN,"training"); ext=base.prepare(base.RAW_EXT,"external")
    if case_strategy=="median_indicator":
        med=float(train.loc[train["cases_missing"]==0,"cases"].median())
        for df in (train,ext):
            df.loc[df["cases_missing"]==1,"cases"]=med; df["log_cases"]=np.log1p(df["cases"])
    train,ext=base.add_causal_gci(train,ext); return train,ext

def external_for_features(train,ext,features):
    probs=[base.fit_predict(train,ext,features,s) for s in base.SEEDS]
    return base.aggregate_reports(ext,np.mean(probs,axis=0))

def missingness_sensitivity():
    variants={"Zero imputation":("zero",base.BASE_FEATURES),
              "Zero + missing indicator":("zero",base.BASE_FEATURES+["cases_missing"]),
              "Median + missing indicator":("median_indicator",base.BASE_FEATURES+["cases_missing"])}
    out={}
    for name,(cs,feats) in variants.items():
        tr,ex=prepare_variant(cs); rep=external_for_features(tr,ex,feats)
        out[name]=metrics(rep["label"].to_numpy(int),rep["prob"].to_numpy(float))
    return out

def temporal_block_iecv():
    train0=base.prepare(base.RAW_TRAIN,"training"); empty=train0.iloc[0:0].copy()
    train,_=base.add_causal_gci(train0,empty)
    blocks={"1996-2004":(1996,2004),"2005-2009":(2005,2009),"2010-2014":(2010,2014),"2015-2019":(2015,2019)}
    out={}
    for blk,(lo,hi) in blocks.items():
        te=train[(train["Year"]>=lo)&(train["Year"]<=hi)].copy()
        tr=train[~((train["Year"]>=lo)&(train["Year"]<=hi))].copy()
        if te["label"].nunique()<2: continue
        bo={}
        for mn,feats in {"M-SS":base.BASE_FEATURES,"M-Year":base.YEAR_FEATURES}.items():
            aucs=[]
            for s in base.SEEDS:
                prob=base.fit_predict(tr,te,feats,s); rep=base.aggregate_reports(te,prob)
                aucs.append(roc_auc_score(rep["label"].to_numpy(int),rep["prob"].to_numpy(float)))
            bo[mn]={"auc_mean":float(np.mean(aucs)),"auc_sd":float(np.std(aucs,ddof=1))}
        out[blk]=bo
    return out

pred=pd.read_csv(OUT/"external_predictions_verified.csv")
y=pred["label"].to_numpy(int)
cal={m:(metrics(y,pred[c].to_numpy(float))|calibration_summary(y,pred[c].to_numpy(float)))
     for m,c in {"M-SS":"prob_mss","M-Year":"prob_year"}.items()}
thr=np.arange(0.05,0.61,0.05)
res={"calibration":cal,
     "net_benefit_MSS":net_benefit(y,pred["prob_mss"].to_numpy(float),thr),
     "missingness":missingness_sensitivity(),
     "temporal_block":temporal_block_iecv()}
(OUT/"additional_verified.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
print(json.dumps({"calibration":{m:{"slope":round(cal[m]["calibration_slope"],4),
    "mean_pred":round(cal[m]["mean_predicted_risk"],4),"obs":round(cal[m]["observed_prevalence"],4),
    "o_e":round(cal[m]["observed_over_expected"],4)} for m in cal},
    "net_benefit":{k:round(v,4) for k,v in res["net_benefit_MSS"].items() if k in (0.1,0.2,0.5)},
    "missingness":{k:{"auc":round(v["auc"],4),"sens":round(v["sensitivity"],4),"spec":round(v["specificity"],4),"ppv":round(v["ppv"],4)} for k,v in res["missingness"].items()},
    "temporal_block":{b:{m:round(res["temporal_block"][b][m]["auc_mean"],4) for m in res["temporal_block"][b]} for b in res["temporal_block"]}},indent=2))
