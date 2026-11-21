import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "verified_results" / "external_predictions_verified.csv", parse_dates=["ReportDate"])


def add_clusters(df):
    z = df.sort_values(["DiseaseLevel1", "ReportDate"]).copy()
    ids = pd.Series(index=z.index, dtype=object)
    for disease, g in z.groupby("DiseaseLevel1"):
        k = 0
        previous = None
        for idx, row in g.iterrows():
            if previous is None or (row.ReportDate - previous).days > 90:
                k += 1
            ids.loc[idx] = f"{disease}::{k}"
            previous = row.ReportDate
    df = df.copy()
    df["cluster"] = ids.reindex(df.index)
    return df


def metrics(y, p):
    pred = p >= 0.5
    pos = y == 1
    neg = ~pos
    return np.array([
        roc_auc_score(y, p),
        pred[pos].mean(),
        (~pred[neg]).mean(),
        y[pred].mean() if pred.any() else np.nan,
    ])


P = add_clusters(P)
clusters = P.cluster.unique()
rng = np.random.default_rng(20260620)
draws = {"M-SS": [], "M-Year": [], "difference": []}
for _ in range(1000):
    sampled = rng.choice(clusters, size=len(clusters), replace=True)
    parts = [P[P.cluster == c] for c in sampled]
    d = pd.concat(parts, ignore_index=True)
    if d.label.nunique() < 2:
        continue
    a = metrics(d.label.to_numpy(), d.prob_mss.to_numpy())
    b = metrics(d.label.to_numpy(), d.prob_year.to_numpy())
    draws["M-SS"].append(a)
    draws["M-Year"].append(b)
    draws["difference"].append(a-b)

names = ["auc", "sensitivity", "specificity", "ppv"]
out = {"n_clusters": int(len(clusters)), "n_bootstrap": int(len(draws["M-SS"]))}
for model, values in draws.items():
    arr = np.asarray(values)
    out[model] = {
        name: {
            "median": float(np.nanmedian(arr[:, i])),
            "ci95": [float(x) for x in np.nanpercentile(arr[:, i], [2.5, 97.5])],
        }
        for i, name in enumerate(names)
    }

(ROOT / "verified_results" / "external_cluster_bootstrap.json").write_text(
    json.dumps(out, indent=2), encoding="utf-8"
)
print(json.dumps(out, indent=2))
