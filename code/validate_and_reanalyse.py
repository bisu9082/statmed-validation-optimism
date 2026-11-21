from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]
RAW_TRAIN = ROOT / "data" / "raw" / "DONdatabase.csv"
RAW_EXT = ROOT / "data" / "raw" / "DON_2020_2024.csv"
OUT = ROOT / "verified_results"
OUT.mkdir(exist_ok=True)

SEEDS = [42, 123, 456, 789, 2024]
CAT_A = {
    "Ebola virus",
    "Marburg fever",
    "Lassa fever",
    "Plague",
    "Anthrax",
    "Tularemia",
    "Botulism",
    "Smallpox",
}
LOPO_PATHOGENS = [
    "Ebola virus",
    "Marburg fever",
    "Lassa fever",
    "Plague",
    "Anthrax",
    "Tularemia",
]
BASE_FEATURES = ["log_cases", "Month", "DayOfYear", "GCI", "SMA", "GCI_SMA"]
YEAR_FEATURES = BASE_FEATURES + ["Year"]


def prepare(path: Path, source: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False).copy()
    df["ReportDate"] = pd.to_datetime(df["ReportDate"], errors="coerce")
    df = df.dropna(subset=["ReportDate", "DiseaseLevel1"]).copy()
    df["DONid"] = df["DONid"].astype(str)
    df["DiseaseLevel1"] = df["DiseaseLevel1"].astype(str).str.strip()
    df["Country"] = df["Country"].fillna("Unknown").astype(str).str.strip()
    raw_cases = pd.to_numeric(df.get("CasesTotal", np.nan), errors="coerce")
    df["cases_missing"] = raw_cases.isna().astype(int)
    df["cases"] = raw_cases.fillna(0).clip(lower=0)
    df["log_cases"] = np.log1p(df["cases"])
    df["Year"] = df["ReportDate"].dt.year.astype(int)
    df["Month"] = df["ReportDate"].dt.month.astype(int)
    df["DayOfYear"] = df["ReportDate"].dt.dayofyear.astype(int)
    df["label"] = df["DiseaseLevel1"].isin(CAT_A).astype(int)
    df["source"] = source
    df = df.sort_values(["ReportDate", "DONid", "Country"]).reset_index(drop=True)
    return df


def causal_gci(df: pd.DataFrame) -> pd.Series:
    """Same-day and preceding 30 days only; no future records.
    Window defined purely by date (all same-day rows included), so the
    result is independent of row order and of whether later-period rows
    are appended before computation."""
    out = pd.Series(index=df.index, dtype=float)
    w = np.timedelta64(30, "D")
    for _, idx in df.groupby("DiseaseLevel1", sort=False).groups.items():
        sub = df.loc[idx]
        dates = sub["ReportDate"].to_numpy(dtype="datetime64[ns]")
        countries = sub["Country"].to_numpy()
        vals = []
        for date in dates:
            mask = (dates >= date - w) & (dates <= date)
            vals.append(1.0 / max(len(set(countries[mask])), 1))
        out.loc[sub.index] = vals
    return out.astype(float)


def add_causal_gci(train: pd.DataFrame, ext: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    both = pd.concat([train.assign(_part="train"), ext.assign(_part="ext")], ignore_index=True)
    both = both.sort_values(["ReportDate", "DONid", "Country"]).reset_index(drop=True)
    both["GCI"] = causal_gci(both)
    tr = both[both["_part"] == "train"].drop(columns="_part").copy()
    ex = both[both["_part"] == "ext"].drop(columns="_part").copy()
    return tr.reset_index(drop=True), ex.reset_index(drop=True)


def fit_sma_reference(df: pd.DataFrame) -> dict:
    disease = df.groupby(["DiseaseLevel1", "Month"])["log_cases"].agg(["count", "mean", "std"])
    month = df.groupby("Month")["log_cases"].agg(["count", "mean", "std"])
    global_mean = float(df["log_cases"].mean())
    global_std = float(df["log_cases"].std())
    return {
        "disease": disease,
        "month": month,
        "global_mean": global_mean,
        "global_std": global_std if np.isfinite(global_std) and global_std > 0 else 1.0,
    }


def apply_sma(df: pd.DataFrame, ref: dict) -> pd.DataFrame:
    out = df.copy()
    values = []
    disease_ref = ref["disease"]
    month_ref = ref["month"]
    for row in out.itertuples():
        key = (row.DiseaseLevel1, row.Month)
        if key in disease_ref.index and disease_ref.loc[key, "count"] >= 5:
            mu = float(disease_ref.loc[key, "mean"])
            sd = float(disease_ref.loc[key, "std"])
        elif row.Month in month_ref.index and month_ref.loc[row.Month, "count"] >= 5:
            mu = float(month_ref.loc[row.Month, "mean"])
            sd = float(month_ref.loc[row.Month, "std"])
        else:
            mu, sd = ref["global_mean"], ref["global_std"]
        if not np.isfinite(sd) or sd <= 1e-6:
            sd = ref["global_std"]
        z = (float(row.log_cases) - mu) / sd
        values.append((np.clip(z, -3, 3) + 3) / 6)
    out["SMA"] = values
    out["GCI_SMA"] = out["GCI"] * out["SMA"]
    return out


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str], seed: int) -> np.ndarray:
    ref = fit_sma_reference(train)
    train = apply_sma(train, ref)
    test = apply_sma(test, ref)
    xtr = train[features].to_numpy(float)
    xte = test[features].to_numpy(float)
    ytr = train["label"].to_numpy(int)
    contamination = min(max(float(ytr.mean()), 0.01), 0.49)
    iso = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=seed,
        bootstrap=False,
        n_jobs=1,
    ).fit(xtr)
    xtr2 = np.column_stack([xtr, -iso.score_samples(xtr)])
    xte2 = np.column_stack([xte, -iso.score_samples(xte)])
    spw = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=spw,
        random_state=seed,
        n_jobs=1,
        tree_method="hist",
        eval_metric="logloss",
    )
    model.fit(xtr2, ytr)
    return model.predict_proba(xte2)[:, 1]


def aggregate_reports(df: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    z = df[["DONid", "ReportDate", "DiseaseLevel1", "label", "source"]].copy()
    z["prob"] = probs
    return (
        z.groupby("DONid", as_index=False)
        .agg(
            ReportDate=("ReportDate", "min"),
            DiseaseLevel1=("DiseaseLevel1", "first"),
            label=("label", "max"),
            source=("source", "first"),
            prob=("prob", "max"),
        )
        .sort_values("ReportDate")
        .reset_index(drop=True)
    )


def metric_dict(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "positive_n": int(y.sum()),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "brier": float(brier_score_loss(y, p)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "ppv": float(tp / (tp + fp)) if tp + fp else None,
        "npv": float(tn / (tn + fn)) if tn + fn else None,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def exact_mcnemar(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray) -> dict:
    correct_a = pred_a == y
    correct_b = pred_b == y
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    p = float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue) if b + c else 1.0
    return {"a_only_correct": b, "b_only_correct": c, "p_exact": p}


def grouped_cv(df: pd.DataFrame, features: list[str]) -> dict:
    per_seed = []
    for seed in SEEDS:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        fold_reports = []
        for tr_idx, te_idx in splitter.split(df, df["label"], groups=df["DONid"]):
            tr, te = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
            prob = fit_predict(tr, te, features, seed)
            fold_reports.append(aggregate_reports(te, prob))
        reports = pd.concat(fold_reports, ignore_index=True)
        per_seed.append(metric_dict(reports["label"].to_numpy(), reports["prob"].to_numpy()))
    return {
        "per_seed": per_seed,
        "mean_auc": float(np.mean([x["auc"] for x in per_seed])),
        "sd_auc": float(np.std([x["auc"] for x in per_seed], ddof=1)),
        "mean_sensitivity": float(np.mean([x["sensitivity"] for x in per_seed])),
        "mean_specificity": float(np.mean([x["specificity"] for x in per_seed])),
    }


def temporal_holdout(df: pd.DataFrame, features: list[str]) -> dict:
    tr = df[df["Year"] <= 2014].copy()
    te = df[(df["Year"] >= 2015) & (df["Year"] <= 2019)].copy()
    seed_metrics = []
    for seed in SEEDS:
        prob = fit_predict(tr, te, features, seed)
        reports = aggregate_reports(te, prob)
        seed_metrics.append(metric_dict(reports["label"].to_numpy(), reports["prob"].to_numpy()))
    return {
        "train_records": int(len(tr)),
        "test_records": int(len(te)),
        "per_seed": seed_metrics,
        "mean_auc": float(np.mean([x["auc"] for x in seed_metrics])),
        "sd_auc": float(np.std([x["auc"] for x in seed_metrics], ddof=1)),
        "mean_sensitivity": float(np.mean([x["sensitivity"] for x in seed_metrics])),
        "mean_specificity": float(np.mean([x["specificity"] for x in seed_metrics])),
    }


def strict_lopo(df: pd.DataFrame, features: list[str]) -> dict:
    result = {}
    for pathogen in LOPO_PATHOGENS:
        tr = df[df["DiseaseLevel1"] != pathogen].copy()
        te = df[df["DiseaseLevel1"] == pathogen].copy()
        if te.empty:
            continue
        det = []
        report_ns = []
        for seed in SEEDS:
            prob = fit_predict(tr, te, features, seed)
            reports = aggregate_reports(te, prob)
            det.append(float((reports["prob"] >= 0.5).mean()))
            report_ns.append(len(reports))
        result[pathogen] = {
            "n_records": int(len(te)),
            "n_reports": int(report_ns[0]),
            "detection_mean": float(np.mean(det)),
            "detection_sd": float(np.std(det, ddof=1)),
        }
    result["macro_mean"] = float(np.mean([v["detection_mean"] for v in result.values()]))
    return result


def external_validation(train: pd.DataFrame, ext: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    reports_by_model = {}
    out = {"models": {}}
    for name, features in {"M-SS": BASE_FEATURES, "M-Year": YEAR_FEATURES}.items():
        seed_probs = []
        for seed in SEEDS:
            seed_probs.append(fit_predict(train, ext, features, seed))
        mean_prob = np.mean(seed_probs, axis=0)
        reports = aggregate_reports(ext, mean_prob)
        reports_by_model[name] = reports
        out["models"][name] = metric_dict(reports["label"].to_numpy(), reports["prob"].to_numpy())
    a = reports_by_model["M-SS"].rename(columns={"prob": "prob_mss"})
    b = reports_by_model["M-Year"][["DONid", "prob"]].rename(columns={"prob": "prob_year"})
    merged = a.merge(b, on="DONid", how="inner")
    y = merged["label"].to_numpy(int)
    pa = (merged["prob_mss"].to_numpy() >= 0.5).astype(int)
    pb = (merged["prob_year"].to_numpy() >= 0.5).astype(int)
    out["mcnemar_all_reports"] = exact_mcnemar(pa, pb, y)
    pos = y == 1
    out["mcnemar_positive_reports"] = exact_mcnemar(pa[pos], pb[pos], y[pos])
    return out, merged


def apply_cascade(reports: pd.DataFrame, prob_col: str, normalize: bool) -> np.ndarray:
    z = reports.sort_values("ReportDate").copy()
    disease = z["DiseaseLevel1"].astype(str).copy()
    if normalize:
        disease = disease.replace(
            {
                "Pneumonia of unknown cause": "COVID-19",
                "Ebola haemorrhagic fever": "Ebola virus",
                "Marburg haemorrhagic fever": "Marburg fever",
            }
        )
    base = (z[prob_col].to_numpy() >= 0.5).astype(int)
    alerted = base.copy()
    for d in disease.unique():
        idx = np.where(disease.to_numpy() == d)[0]
        dates = z.iloc[idx]["ReportDate"].to_numpy(dtype="datetime64[ns]")
        trigger_dates = dates[base[idx] == 1]
        for j, date in zip(idx, dates):
            if np.any((trigger_dates <= date) & ((date - trigger_dates) <= np.timedelta64(30, "D"))):
                alerted[j] = 1
    reverse = pd.Series(alerted, index=z.index).reindex(reports.index).to_numpy(int)
    return reverse


def cascade_metrics(merged: pd.DataFrame) -> dict:
    y = merged["label"].to_numpy(int)
    result = {}
    for scenario, normalize in {"S0": None, "S1": False, "S2": True}.items():
        if scenario == "S0":
            pred = (merged["prob_mss"].to_numpy() >= 0.5).astype(int)
        else:
            pred = apply_cascade(merged, "prob_mss", normalize=bool(normalize))
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        result[scenario] = {
            "sensitivity": float(tp / (tp + fn)),
            "specificity": float(tn / (tn + fp)),
            "ppv": float(tp / (tp + fp)) if tp + fp else None,
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        }
    return result


def data_audit(train: pd.DataFrame, ext: pd.DataFrame) -> dict:
    def one(df: pd.DataFrame) -> dict:
        return {
            "records": int(len(df)),
            "unique_donids": int(df["DONid"].nunique()),
            "duplicate_donid_rows": int(df.duplicated("DONid", keep=False).sum()),
            "exact_duplicate_rows": int(df.duplicated().sum()),
            "catA_records": int(df["label"].sum()),
            "catA_reports": int(df.groupby("DONid")["label"].max().sum()),
            "cases_missing_n": int(df["cases_missing"].sum()),
            "cases_missing_pct": float(df["cases_missing"].mean()),
            "date_min": str(df["ReportDate"].min().date()),
            "date_max": str(df["ReportDate"].max().date()),
            "disease_counts": {str(k): int(v) for k, v in df["DiseaseLevel1"].value_counts().items()},
        }
    return {"training": one(train), "external": one(ext)}


def main() -> None:
    train0 = prepare(RAW_TRAIN, "training")
    ext0 = prepare(RAW_EXT, "external")
    train, ext = add_causal_gci(train0, ext0)

    audit = data_audit(train, ext)
    print("Data audit:", json.dumps({k: {x: y for x, y in v.items() if x != "disease_counts"} for k, v in audit.items()}, indent=2))

    results = {
        "analysis_definition": {
            "unit": "DON report; multi-country rows aggregated by maximum predicted probability",
            "GCI": "same-day and preceding 30 days only",
            "SMA": "fit within each training fold; disease-month n<5 uses training month fallback",
            "CV": "5-fold StratifiedGroupKFold grouped by DONid, five seeds",
            "LOPO": "all records of each pathogen removed from training",
        },
        "data_audit": audit,
        "grouped_cv": {},
        "temporal_holdout": {},
        "strict_lopo": {},
    }
    for name, features in {"M-SS": BASE_FEATURES, "M-Year": YEAR_FEATURES}.items():
        print(f"Running grouped CV: {name}")
        results["grouped_cv"][name] = grouped_cv(train, features)
        print(f"Running temporal holdout: {name}")
        results["temporal_holdout"][name] = temporal_holdout(train, features)
        print(f"Running strict LOPO: {name}")
        results["strict_lopo"][name] = strict_lopo(train, features)

    print("Running external validation")
    external, predictions = external_validation(train, ext)
    results["external_validation"] = external
    results["cascade"] = cascade_metrics(predictions)

    predictions.to_csv(OUT / "external_predictions_verified.csv", index=False)
    with open(OUT / "verified_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
