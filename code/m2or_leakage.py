import json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

F="/sessions/optimistic-eloquent-pascal/mnt/claude_research/biglongold/data/m2or/pairs.csv"
OUT="/sessions/optimistic-eloquent-pascal/work/verified_results"
df=pd.read_csv(F, sep=";", low_memory=False)
df=df.dropna(subset=["smiles","responsive","main_compounds_id"]).copy()
df["responsive"]=df["responsive"].astype(int)

# ---- compound descriptors from SMILES (string-based, no RDKit) ----
def smi_feats(s):
    s=str(s)
    return [len(s), s.count("C")+s.count("c"), s.count("N")+s.count("n"), s.count("O")+s.count("o"),
            s.count("S")+s.count("s"), s.count("c"), s.count("="), s.count("#"), s.count("("),
            sum(ch.isdigit() for ch in s), s.count("+")+s.count("-"), s.count("F")+s.count("Cl")+s.count("Br")]
SF=np.array([smi_feats(s) for s in df["smiles"]],float)
smi_cols=[f"smi{i}" for i in range(SF.shape[1])]

# ---- receptor descriptors from sequence (amino-acid composition) ----
AA="ACDEFGHIKLMNPQRSTVWY"
seqcol="mutated_sequence" if "mutated_sequence" in df.columns else None
def seq_feats(s):
    s=str(s); n=max(len(s),1)
    return [len(s)]+[s.count(a)/n for a in AA]
RF=np.array([seq_feats(s) for s in df[seqcol]],float) if seqcol else np.zeros((len(df),0))
seq_cols=["seqlen"]+[f"aa_{a}" for a in AA]

X=np.hstack([SF,RF]); y=df["responsive"].to_numpy(int)
groups=df["main_compounds_id"].to_numpy()
cols=smi_cols+seq_cols

# ---- ICCs by compound ----
def icc1(x, cl):
    x=np.asarray(x,float); cl=np.asarray(cl)
    d=pd.DataFrame({"x":x,"g":cl}); g=d.groupby("g")["x"]
    k=g.count().values; a=len(k); N=len(x); grand=x.mean()
    if a<2 or N<=a: return np.nan
    kbar=(N-(k**2).sum()/N)/(a-1)
    msb=(k*(g.mean().values-grand)**2).sum()/(a-1)
    msw=((d["x"].values-g.transform("mean").values)**2).sum()/(N-a)
    den=msb+(kbar-1)*msw
    return max((msb-msw)/den,0.0) if den else np.nan
feat_icc=float(np.nanmean([icc1(X[:,j],groups) for j in range(X.shape[1])]))
label_icc=float(icc1(y,groups))
vc=pd.Series(groups).value_counts(); rep_frac=float(vc[vc>=2].sum()/vc.sum())
print(f"n={len(y)} pos={y.sum()} ({y.mean():.3f})  compounds={len(vc)}")
print(f"feature ICC={feat_icc:.3f}  label ICC={label_icc:.3f}  repeated fraction={rep_frac:.3f}")

# ---- naive row-level vs compound-grouped CV ----
def cv(regime, seed):
    if regime=="naive": sp=StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)
    else: sp=StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,groups=groups)
    yv=[];pv=[]
    for tr,te in sp:
        m=HistGradientBoostingClassifier(max_iter=200,max_depth=6,learning_rate=0.06,random_state=seed).fit(X[tr],y[tr])
        yv.append(y[te]); pv.append(m.predict_proba(X[te])[:,1])
    return roc_auc_score(np.concatenate(yv),np.concatenate(pv))
SEEDS=[1,2,3]
naive=float(np.mean([cv("naive",s) for s in SEEDS]))
grouped=float(np.mean([cv("grouped",s) for s in SEEDS]))
gap=100*(naive-grouped)
print(f"naive row-level AUC={naive:.4f}  compound-grouped AUC={grouped:.4f}  leakage gap={gap:.2f} pp")
res={"dataset":"M2OR (molecule-receptor bioactivity)","n":int(len(y)),"positive_rate":float(y.mean()),
 "n_compounds":int(len(vc)),"feature_ICC":round(feat_icc,3),"label_ICC":round(label_icc,3),
 "repeated_cluster_fraction":round(rep_frac,3),"naive_auc":round(naive,4),"grouped_auc":round(grouped,4),
 "leakage_gap_pp":round(gap,2)}
json.dump(res,open(OUT+"/m2or_leakage.json","w"),indent=2)
print("saved m2or_leakage.json")
