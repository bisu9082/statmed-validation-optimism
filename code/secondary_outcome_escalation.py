#!/usr/bin/env python3
"""
Phase 2 (JCE reviewer response): a SECOND, genuinely-predictive outcome.

WHY
---
The primary outcome (CDC Category A) is a *deterministic function of the reported
disease name* and is used only as a methodological test-bed. A domain reviewer may
object that this is "not a prediction task". To show the leakage-aware validation
lessons transfer to a REAL forecasting problem, we define a non-deterministic
outcome and re-run the identical validation ladder.

OUTCOME
-------
"Report escalation": for each WHO DON report of a disease, label = 1 if the SAME
disease produces at least one further (distinct) DON report within the next
WINDOW_DAYS days. This depends on outbreak dynamics, NOT on the disease name, so it
is a genuine prediction target. The label uses FUTURE reporting only to DEFINE the
outcome (allowed); FEATURES remain past-only (causal GCI, fold-fitted SMA). Reports
without a full follow-up window inside the corpus are censored out.

VALIDATION LADDER (identical M-SS feature set)
----------------------------------------------
  1) Naive row-level CV      (random KFold on rows  -> leakage across report rows)
  2) Report-grouped CV       (StratifiedGroupKFold by DONid, leakage-aware)
  3) Temporal holdout        (train <=2014, test 2015-2019)
If the internal->temporal optimism pattern reproduces on this genuine outcome, the
checklist is transportable beyond the deterministic proxy.

HOW TO RUN
----------
Place this file next to `jce_additional_analyses.py` (i.e., one level above
`Step8/antipandemic_verified/`, which contains `code/validate_and_reanalyse.py`
and `data/raw/`). Then:

    python secondary_outcome_escalation.py

Outputs (written next to this script):
    secondary_outcome_escalation.json   # all numbers
    FigS_SecondaryOutcome.png           # 3-bar AUROC figure
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# --- locate the existing pipeline (same convention as jce_additional_analyses.py) ---
ROOT = Path(__file__).resolve().parents[1] / "Step8" / "antipandemic_verified"
sys.path.insert(0, str(ROOT / "code"))
import validate_and_reanalyse as base  # noqa: E402

OUT = Path(__file__).resolve().parent
WINDOW_DAYS = 90          # escalation follow-up window
MSS = "#3E8E91"; MYEAR = "#E0922F"; BAD = "#C0544A"


def build_escalation(df: pd.DataFrame) -> pd.DataFrame:
    """Replace df['label'] with the escalation outcome; censor for follow-up."""
    rep = (
        df.groupby("DONid")
        .agg(date=("ReportDate", "min"), disease=("DiseaseLevel1", "first"))
        .reset_index()
    )
    w = np.timedelta64(WINDOW_DAYS, "D")
    esc: dict = {}
    for _, g in rep.groupby("disease", sort=False):
        g = g.sort_values("date")
        dates = g["date"].to_numpy("datetime64[ns]")
        ids = g["DONid"].to_numpy()
        for i in range(len(ids)):
            fut = (dates > dates[i]) & (dates <= dates[i] + w)
            esc[ids[i]] = int(fut.any())
    df = df.copy()
    df["label"] = df["DONid"].map(esc).astype(int)
    cutoff = df["ReportDate"].max() - w          # censor reports lacking full follow-up
    return df[df["ReportDate"] <= cutoff].reset_index(drop=True)


def naive_row_cv(df: pd.DataFrame, features: list) -> dict:
    """Random row-level 5-fold CV (NOT grouped by report) -> illustrates leakage."""
    per = []
    for seed in base.SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        fold_reports = []
        for tr_idx, te_idx in skf.split(df, df["label"]):
            tr, te = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
            prob = base.fit_predict(tr, te, features, seed)
            fold_reports.append(base.aggregate_reports(te, prob))
        reports = pd.concat(fold_reports, ignore_index=True)
        per.append(base.metric_dict(reports["label"].to_numpy(), reports["prob"].to_numpy()))
    return {
        "mean_auc": float(np.mean([x["auc"] for x in per])),
        "sd_auc": float(np.std([x["auc"] for x in per], ddof=1)),
    }


def main() -> None:
    train = base.prepare(base.RAW_TRAIN, "training")
    ext = base.prepare(base.RAW_EXT, "external")
    train, _ = base.add_causal_gci(train, ext)        # past-only GCI on 1996-2019
    dfe = build_escalation(train)

    res = {
        "outcome": f"report escalation within {WINDOW_DAYS} days "
                   f"(same disease, subsequent distinct DON report)",
        "feature_set": "M-SS (no calendar year): " + ", ".join(base.BASE_FEATURES),
        "n_reports": int(dfe["DONid"].nunique()),
        "positive_report_prevalence": float(dfe.groupby("DONid")["label"].max().mean()),
        "naive_row_cv": naive_row_cv(dfe, base.BASE_FEATURES),
        "grouped_cv": base.grouped_cv(dfe, base.BASE_FEATURES),
        "temporal_holdout": base.temporal_holdout(dfe, base.BASE_FEATURES),
    }
    res["optimism_gap_grouped_vs_temporal_pp"] = round(
        100 * (res["grouped_cv"]["mean_auc"] - res["temporal_holdout"]["mean_auc"]), 1
    )
    res["leakage_gap_naive_vs_grouped_pp"] = round(
        100 * (res["naive_row_cv"]["mean_auc"] - res["grouped_cv"]["mean_auc"]), 1
    )
    (OUT / "secondary_outcome_escalation.json").write_text(json.dumps(res, indent=2))

    labels = ["Naive\nrow-level CV", "Report-\ngrouped CV", "Temporal holdout\n(2015-2019)"]
    aucs = [res["naive_row_cv"]["mean_auc"], res["grouped_cv"]["mean_auc"], res["temporal_holdout"]["mean_auc"]]
    errs = [res["naive_row_cv"]["sd_auc"], res["grouped_cv"]["sd_auc"], res["temporal_holdout"]["sd_auc"]]
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    ax.bar(range(3), aucs, yerr=errs, capsize=4, color=[BAD, MYEAR, MSS], edgecolor="white")
    for i, v in enumerate(aucs):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontweight="bold")
    ax.axhline(0.5, color="#999", ls="--", lw=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.4, 1.0); ax.set_ylabel("AUROC (report-escalation outcome)")
    ax.set_title("Genuinely-predictive outcome: the same optimism pattern")
    fig.tight_layout(); fig.savefig(OUT / "FigS_SecondaryOutcome.png", dpi=200)

    print(json.dumps(res, indent=2))
    print("\nSaved: secondary_outcome_escalation.json, FigS_SecondaryOutcome.png")


if __name__ == "__main__":
    main()
