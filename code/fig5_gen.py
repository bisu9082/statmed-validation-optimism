import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix

W=Path("/sessions/optimistic-eloquent-pascal/work")
OUTDIR=W/"figs"
pred=pd.read_csv(W/"verified_results"/"external_predictions_verified.csv")
j=json.load(open(W/"verified_results"/"additional_verified.json"))
add={"missingness_sensitivity":j["missingness"],"temporal_block_iecv":j["temporal_block"]}

def reliability_bins(y,p,n_bins=6):
    df=pd.DataFrame({"y":y,"p":p}); df["bin"]=pd.qcut(df["p"],q=n_bins,duplicates="drop")
    return df.groupby("bin",observed=False).agg(mean_pred=("p","mean"),observed=("y","mean"),n=("y","size")).reset_index(drop=True)

def net_benefit(y,p,thresholds):
    rows=[]; n=len(y); prevalence=y.mean()
    for pt in thresholds:
        w=pt/(1-pt); all_nb=prevalence-(1-prevalence)*w
        for name,predv in {"M-SS":(p>=pt).astype(int),"Review all":np.ones_like(y),"Review none":np.zeros_like(y)}.items():
            tn,fp,fn,tp=confusion_matrix(y,predv,labels=[0,1]).ravel()
            rows.append({"threshold":float(pt),"strategy":name,"net_benefit":float(tp/n-fp/n*w)})
        rows.append({"threshold":float(pt),"strategy":"Review all (formula)","net_benefit":float(all_nb)})
    return pd.DataFrame(rows)

y=pred["label"].to_numpy(int)
p_mss=pred["prob_mss"].to_numpy(float); p_year=pred["prob_year"].to_numpy(float)
thresholds=np.arange(0.05,0.61,0.05)
nb_mss=net_benefit(y,p_mss,thresholds); nb_year=net_benefit(y,p_year,thresholds)
nb_year["strategy"]=nb_year["strategy"].replace({"M-SS":"M-Year"})
nb=pd.concat([nb_mss,nb_year[nb_year["strategy"]=="M-Year"]],ignore_index=True)

fig,axes=plt.subplots(2,2,figsize=(11,8),dpi=220)
ax=axes[0,0]
for p,label_,color in [(p_mss,"M-SS","#3d9395"),(p_year,"M-Year","#e5962b")]:
    rb=reliability_bins(y,p); ax.plot(rb["mean_pred"],rb["observed"],marker="o",label=label_,color=color)
ax.plot([0,1],[0,1],"--",color="0.55",lw=1); ax.set_title("Calibration, 2020-2024")
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed proportion"); ax.legend(frameon=False)

ax=axes[0,1]
for strategy,color in [("M-SS","#3d9395"),("M-Year","#e5962b"),("Review all","0.4"),("Review none","0.15")]:
    sub=nb[nb["strategy"]==strategy]; ax.plot(sub["threshold"],sub["net_benefit"],label=strategy,color=color)
ax.axhline(0,color="0.2",lw=0.8); ax.set_title("Decision-curve illustration")
ax.set_xlabel("Risk threshold"); ax.set_ylabel("Net benefit"); ax.legend(frameon=False,fontsize=8)

ax=axes[1,0]
ms=pd.DataFrame(add["missingness_sensitivity"]).T
x=np.arange(len(ms))
ax.bar(x-0.22,ms["auc"],0.22,label="AUC",color="#3d9395")
ax.bar(x,ms["sensitivity"],0.22,label="Sensitivity",color="#e5962b")
ax.bar(x+0.22,ms["specificity"],0.22,label="Specificity",color="#8b8b8b")
ax.set_ylim(0,1); ax.set_xticks(x); ax.set_xticklabels(ms.index,rotation=20,ha="right")
ax.set_title("Case-count missingness sensitivity"); ax.legend(frameon=False,fontsize=8)

ax=axes[1,1]
iecv=add["temporal_block_iecv"]; blocks=list(iecv.keys()); x=np.arange(len(blocks))
for offset,model,color in [(-0.16,"M-SS","#3d9395"),(0.16,"M-Year","#e5962b")]:
    vals=[iecv[b][model]["auc_mean"] for b in blocks]; err=[iecv[b][model]["auc_sd"] for b in blocks]
    ax.bar(x+offset,vals,0.3,yerr=err,label=model,color=color,capsize=3)
ax.set_ylim(0.45,1.0); ax.set_xticks(x); ax.set_xticklabels(blocks,rotation=20,ha="right")
ax.set_title("Temporal-block internal-external validation"); ax.set_ylabel("AUROC"); ax.legend(frameon=False,fontsize=8)

for label_,ax in zip("abcd",axes.ravel()):
    ax.text(-0.12,1.08,label_,transform=ax.transAxes,fontsize=16,fontweight="bold",va="top"); ax.grid(alpha=0.22)
fig.tight_layout(); fig.savefig(OUTDIR/"Fig5_MethodologicalStressTests.png",bbox_inches="tight")
print("Fig5 saved")
