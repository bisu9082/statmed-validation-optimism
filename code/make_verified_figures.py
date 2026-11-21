from pathlib import Path
import json
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "verified_figures"
OUT.mkdir(exist_ok=True)
R = json.load(open(ROOT / "verified_results" / "verified_results.json", encoding="utf-8"))
P = pd.read_csv(ROOT / "verified_results" / "external_predictions_verified.csv")

TEAL = "#009E73"
BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GRAY = "#666666"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def label(ax, letter):
    ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=450, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig1():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    models = ["M-SS", "M-Year"]
    x = np.arange(2)
    width = 0.34
    cv = [R["grouped_cv"][m]["mean_auc"] for m in models]
    cv_sd = [R["grouped_cv"][m]["sd_auc"] for m in models]
    ho = [R["temporal_holdout"][m]["mean_auc"] for m in models]
    ho_sd = [R["temporal_holdout"][m]["sd_auc"] for m in models]
    ax = axes[0]
    ax.bar(x - width/2, cv, width, yerr=cv_sd, color=[TEAL, ORANGE], alpha=0.95, capsize=3)
    ax.bar(x + width/2, ho, width, yerr=ho_sd, color=[TEAL, ORANGE], alpha=0.42, capsize=3, hatch="//")
    ax.set_xticks(x, models)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Area under the ROC curve")
    ax.set_title("Grouped internal vs temporal validation")
    ax.legend(["Grouped CV", "2015-2019 holdout"], frameon=False, loc="lower right")
    for i, (a, b) in enumerate(zip(cv, ho)):
        ax.text(i-width/2, a+0.018, f"{a:.3f}", ha="center")
        ax.text(i+width/2, b+0.018, f"{b:.3f}", ha="center")
    label(ax, "a")

    ax = axes[1]
    gap = np.array(cv) - np.array(ho)
    bars = ax.bar(models, gap * 100, color=[TEAL, ORANGE], width=0.55)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("CV - temporal AUC (percentage points)")
    ax.set_title("Optimism depends on model specification")
    for bar, val in zip(bars, gap*100):
        ax.text(bar.get_x()+bar.get_width()/2, val+1, f"{val:.1f}", ha="center")
    label(ax, "b")
    save(fig, "Fig1_LeakageAwareValidation.png")


def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    pathogens = [x for x in R["strict_lopo"]["M-SS"] if x != "macro_mean"]
    mss = [R["strict_lopo"]["M-SS"][x]["detection_mean"]*100 for x in pathogens]
    my = [R["strict_lopo"]["M-Year"][x]["detection_mean"]*100 for x in pathogens]
    y = np.arange(len(pathogens))
    ax = axes[0]
    ax.barh(y+0.18, mss, 0.34, color=TEAL, label="M-SS")
    ax.barh(y-0.18, my, 0.34, color=ORANGE, label="M-Year")
    ax.set_yticks(y, [p.replace(" virus", "") for p in pathogens])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Strict leave-one-pathogen-out detection (%)")
    ax.invert_yaxis()
    ax.legend(frameon=False)
    label(ax, "a")

    ax = axes[1]
    macro = [R["strict_lopo"]["M-SS"]["macro_mean"]*100, R["strict_lopo"]["M-Year"]["macro_mean"]*100]
    bars = ax.bar(["M-SS", "M-Year"], macro, color=[TEAL, ORANGE], width=0.55)
    ax.set_ylim(0, 70)
    ax.set_ylabel("Macro-average detection (%)")
    ax.set_title("Cross-pathogen transfer is modest")
    for bar, val in zip(bars, macro):
        ax.text(bar.get_x()+bar.get_width()/2, val+1.5, f"{val:.1f}%", ha="center")
    label(ax, "b")
    save(fig, "Fig2_StrictLOPO.png")


def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    y = P["label"].to_numpy()
    ax = axes[0]
    for col, name, color in [("prob_mss", "M-SS", TEAL), ("prob_year", "M-Year", ORANGE)]:
        fpr, tpr, _ = roc_curve(y, P[col])
        auc = R["external_validation"]["models"][name]["auc"]
        ax.plot(fpr, tpr, color=color, lw=1.8, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=GRAY, lw=0.8)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_title("Temporal validation, 2020-2024")
    ax.legend(frameon=False, loc="lower right")
    label(ax, "a")

    ax = axes[1]
    metrics = ["sensitivity", "specificity", "ppv"]
    labels = ["Sensitivity", "Specificity", "PPV"]
    x = np.arange(3)
    width = 0.34
    for j, (name, color) in enumerate([("M-SS", TEAL), ("M-Year", ORANGE)]):
        vals = [R["external_validation"]["models"][name][m]*100 for m in metrics]
        ax.bar(x+(j-0.5)*width, vals, width, color=color, label=name)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percent")
    ax.set_title("Threshold performance (P >= 0.50)")
    ax.legend(frameon=False)
    ax.text(0.98, 0.96, "Sensitivity McNemar p=0.344\nAll-report correctness p=0.780", transform=ax.transAxes, color=GRAY, ha="right", va="top")
    label(ax, "b")
    save(fig, "Fig3_ExternalPerformance.png")


def fig4():
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    scenarios = ["S0", "S1", "S2"]
    x = np.arange(3)
    width = 0.25
    for j, (metric, title, color) in enumerate([
        ("sensitivity", "Sensitivity", TEAL),
        ("specificity", "Specificity", BLUE),
        ("ppv", "PPV", ORANGE),
    ]):
        vals = [R["cascade"][s][metric]*100 for s in scenarios]
        ax.bar(x+(j-1)*width, vals, width, color=color, label=title)
    ax.set_xticks(x, ["S0\nNo cascade", "S1\n30-day cascade", "S2\nCascade + taxonomy"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percent")
    ax.set_title("Cascade increases sensitivity at a specificity cost")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.text(0.5, 0.72, "False positives: 81 (S0) -> 93 (S1/S2)", transform=ax.transAxes, ha="center", color=RED)
    label(ax, "a")
    save(fig, "Fig4_CascadeTradeoff.png")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
