#!/usr/bin/env python3
"""
leakage_diagnostic.py -- a small, dependency-light diagnostic that turns the
paper's framework into an actionable pre-modelling check.

Given a table with a cluster id, an optional time column, feature columns, and a
binary label, it estimates the three data properties that govern how optimistic
conventional validation will be:

  1. within-cluster FEATURE correlation  (mean ICC(1) of numeric features)
  2. within-cluster OUTCOME concordance   (ICC(1) of the label)
  3. temporal DRIFT                        (label rate difference, early vs late)

and prints a qualitative expectation for the two gaps established in the paper:
  - leakage gap (naive vs grouped CV): grows with feature ICC AND label ICC,
    and is realised mainly by flexible learners (tree ensembles), not linear ones;
  - optimism gap (internal vs temporal): grows with drift, for any model family.

Usage:
    from leakage_diagnostic import diagnose
    diagnose(df, cluster="patient_nbr", label="y",
             features=["age","n_meds",...], time="admit_date")
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def icc1(x: np.ndarray, cluster: np.ndarray) -> float:
    """One-way random-effects ICC(1); 0 = independent, 1 = fully clustered."""
    x = np.asarray(x, float); cluster = np.asarray(cluster)
    ok = ~np.isnan(x); x, cluster = x[ok], cluster[ok]
    cs = np.unique(cluster); k = len(cs); N = len(x)
    if k < 2 or N - k < 1:
        return float("nan")
    grand = x.mean()
    ni = np.array([np.sum(cluster == c) for c in cs])
    mi = np.array([x[cluster == c].mean() for c in cs])
    MSB = np.sum(ni * (mi - grand) ** 2) / (k - 1)
    MSW = np.sum([np.sum((x[cluster == c] - x[cluster == c].mean()) ** 2) for c in cs]) / (N - k)
    n0 = (N - np.sum(ni ** 2) / N) / (k - 1)
    return max((MSB - MSW) / (MSB + (n0 - 1) * MSW + 1e-12), 0.0)


def diagnose(df: pd.DataFrame, cluster: str, label: str,
             features: list[str], time: str | None = None) -> dict:
    cl = df[cluster].to_numpy()
    feat_icc = float(np.nanmean([icc1(df[f].to_numpy(float), cl) for f in features]))
    label_icc = icc1(df[label].to_numpy(float), cl)
    # third, structural condition: how much of the data actually recurs within clusters.
    # Row-level leakage can be realised only through clusters with >1 observation, so an
    # archive dominated by singleton clusters shows little leakage even when the ICCs are high.
    cs, counts = np.unique(cl, return_counts=True)
    repeated_fraction = float(np.sum(counts[counts >= 2]) / counts.sum())
    drift = None
    if time is not None:
        t = pd.to_datetime(df[time], errors="coerce")
        cut = t.quantile(0.7)
        early = df.loc[t <= cut, label].mean(); late = df.loc[t > cut, label].mean()
        drift = float(abs(late - early))
    def band(v):  # crude qualitative banding
        return "low" if v < 0.1 else ("moderate" if v < 0.4 else "high")
    out = {
        "feature_ICC": round(feat_icc, 3),
        "label_ICC": round(label_icc, 3),
        "repeated_cluster_fraction": round(repeated_fraction, 3),
        "temporal_label_shift": None if drift is None else round(drift, 3),
        "expected_leakage_gap": (
            "negligible (clusters rarely recur): grouped CV optional"
            if repeated_fraction < 0.1 else
            "negligible (label barely clustered): grouped CV optional"
            if label_icc < 0.1 else
            f"material for flexible models (label ICC {band(label_icc)}, "
            f"feature ICC {band(feat_icc)}, repeated fraction {round(repeated_fraction,2)}): use cluster-grouped CV"),
        "expected_temporal_optimism": (
            "unknown (no time column supplied)" if drift is None else
            ("small: internal CV a reasonable proxy" if drift < 0.05 else
             "material: report a temporal holdout, not only internal CV")),
    }
    return out


if __name__ == "__main__":
    # tiny self-test on synthetic data
    rng = np.random.default_rng(0)
    n_cl = 200
    rows = []
    for c in range(n_cl):
        yc = rng.integers(0, 2)  # cluster-level label -> high label ICC
        for _ in range(1 + rng.poisson(1.5)):
            rows.append((c, yc, yc + rng.normal(0, 0.3)))
    d = pd.DataFrame(rows, columns=["cid", "y", "x1"])
    print(diagnose(d, cluster="cid", label="y", features=["x1"]))
