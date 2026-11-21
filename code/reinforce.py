import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0,"/sessions/optimistic-eloquent-pascal/work/code")
import validate_and_reanalyse as base
OUT=Path("/sessions/optimistic-eloquent-pascal/work/verified_results")
SIM="/sessions/optimistic-eloquent-pascal/mnt/claude_research/antipandemic/sim"

def icc1(x, cl):
    x=np.asarray(x,float); cl=np.asarray(cl)
    df=pd.DataFrame({"x":x,"g":cl}); g=df.groupby("g")["x"]
    k=g.count().values; a=len(k); n=len(x); grand=x.mean()
    if a<2 or n<=a: return float("nan")
    kbar=(n-(k**2).sum()/n)/(a-1)
    msb=(k*(g.mean().values-grand)**2).sum()/(a-1)
    msw=((df["x"].values-g.transform("mean").values)**2).sum()/(n-a)
    denom=msb+(kbar-1)*msw
    return float((msb-msw)/denom) if denom else float("nan")

# ---- DON training data with features ----
train=base.prepare(base.RAW_TRAIN,"training")
empty=train.iloc[0:0].copy()
train,_=base.add_causal_gci(train,empty)
feats=base.BASE_FEATURES
icc_feats=[f for f in feats if f in train.columns]
fx=float(np.nanmean([icc1(train[f].to_numpy(float),train["DONid"].to_numpy()) for f in icc_feats]))
print("feature ICC computed over:",icc_feats)
# Category A label ICC by report
yA=train["label"].to_numpy(float)
fyA=icc1(yA,train["DONid"].to_numpy())
# Category A naive row-level 5-fold CV gap vs grouped 0.937
naive=[]
for seed in base.SEEDS:
    skf=StratifiedKFold(5,shuffle=True,random_state=seed)
    reps=[]
    for tr,te in skf.split(train,train["label"]):
        prob=base.fit_predict(train.iloc[tr],train.iloc[te],feats,seed)
        reps.append(base.aggregate_reports(train.iloc[te],prob))
    r=pd.concat(reps,ignore_index=True)
    naive.append(roc_auc_score(r["label"].to_numpy(int),r["prob"].to_numpy(float)))
naiveA=float(np.mean(naive)); gapA=100*(naiveA-0.9367)

# ---- Escalation outcome ----
WIN=np.timedelta64(90,"D")
rep=train.groupby("DONid").agg(date=("ReportDate","min"),disease=("DiseaseLevel1","first")).reset_index()
esc={}
for _,g in rep.groupby("disease",sort=False):
    g=g.sort_values("date"); dts=g["date"].to_numpy("datetime64[ns]"); ids=g["DONid"].to_numpy()
    for i in range(len(ids)): esc[ids[i]]=int(((dts>dts[i])&(dts<=dts[i]+WIN)).any())
tr_e=train.copy(); tr_e["label"]=tr_e["DONid"].map(esc).astype(float)
cutoff=tr_e["ReportDate"].max()-WIN; tr_e=tr_e[tr_e["ReportDate"]<=cutoff]
fyE=icc1(tr_e["label"].to_numpy(float),tr_e["DONid"].to_numpy())
# escalation gap from cached canonical: naive 0.8319 - grouped 0.8081
gapE=100*(0.8319-0.8081)

print(f"DON feature ICC={fx:.3f}  CatA label ICC={fyA:.3f}  CatA naiveCV={naiveA:.4f} gap={gapA:.2f}pp")
print(f"escalation label ICC={fyE:.3f}  gap={gapE:.2f}pp")

# ---- assemble points: (rhoX, rhoY, observed_gap_pp, source) ----
pts=[]
# simulation leakage sweep (sigma_a; rhoY~1 cluster labels) from sim_summary
ss=json.load(open(f"{SIM}/sim_summary.json"))
icc_map=json.load(open(f"{SIM}/sim_grid_summary.json"))["icc_mapping_sigma_a_to_ICC"]
for sa,rec in ss["sliceA_leakage_vs_ICC"].items():
    pts.append([icc_map[sa],1.0,rec["leakage_gap_pp"],"sim-featICC"])
# conc sweep (rhoX fixed 0.688, rhoY varies)
for rec in json.load(open(f"{SIM}/conc_summary.json"))["simulation"]:
    pts.append([0.688,max(rec["outcome_icc"],0.0),rec["gap_pp"],"sim-labelICC"])
# real points
pts.append([0.37,0.0,0.07,"EHR-readmit-full"])
pts.append([0.37,0.0,0.06,"EHR-readmit-repeat"])
pts.append([fx,max(fyA,0.0),gapA,"DON-CategoryA"])
pts.append([fx,max(fyE,0.0),gapE,"DON-escalation"])
df=pd.DataFrame(pts,columns=["rhoX","rhoY","gap","source"])
df["prod"]=df["rhoX"]*df["rhoY"]
# fit gap = Kf * prod (no intercept)
Kf=float((df["gap"]*df["prod"]).sum()/(df["prod"]**2).sum())
df["pred"]=Kf*df["prod"]
ss_res=((df["gap"]-df["pred"])**2).sum(); ss_tot=((df["gap"]-df["gap"].mean())**2).sum()
R2=1-ss_res/ss_tot
# correlation observed vs product
r=np.corrcoef(df["prod"],df["gap"])[0,1]
print(f"\nK_f={Kf:.2f}  R2(no-intercept)={R2:.3f}  corr(prod,gap)={r:.3f}  n={len(df)}")
print(df.round(3).to_string(index=False))
df.to_csv(OUT/"decomposition_validation.csv",index=False)
json.dump({"Kf":Kf,"R2":R2,"corr":r,"n":int(len(df)),"DON_featICC":fx,"CatA_labelICC":fyA,"esc_labelICC":fyE,"CatA_naiveCV":naiveA,"CatA_gap":gapA},open(OUT/"decomposition_validation.json","w"),indent=2)
print("saved decomposition_validation.{csv,json}")
