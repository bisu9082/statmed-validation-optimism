# Predicting Validation Optimism Before Training

A leakage-aware diagnostic for clustered longitudinal health data. Reproducibility
package for the manuscript submitted to *IEEE Journal of Biomedical and Health
Informatics*.

Authors: Jin Yoo, Doo-Hee Lee (co-first), Jeongyun Kim, Ku Kang (corresponding).

## What this is

A pre-training diagnostic that predicts, from measurable data properties (feature
ICC, label ICC, repeated-cluster fraction, and temporal drift), when and by how much
conventional validation will be optimistic on clustered longitudinal data, plus the
leakage-aware validation audit demonstrated on a 24-year WHO Disease Outbreak News
archive and on hospital readmission, and generalised to a molecule-receptor
bioactivity dataset.

## Layout

- `latex/` — manuscript (`main_ieee.tex`), supplementary (`SI.tex`), cover letter,
  `IEEEtran.cls`, figures, and compiled PDFs.
- `code/` — analysis and figure scripts (see below).
- `results/` — machine-readable canonical results (`CANONICAL_v2.json`), the exact
  version-pinned environment (`ENV_PINS.txt`), and the provenance JSONs for the
  decomposition-validation, nonlinear-simulation, equivalence/power, and
  molecule-receptor analyses.
- `data/` — WHO DON raw snapshots (1996-2019 and 2020-2024).

## Key scripts

- `validate_and_reanalyse.py` — data audit, causal GCI, fold-fitted SMA, grouped CV,
  temporal holdout, strict LOPO, later-period validation, cascade.
- `bootstrap_external.py` — disease-time cluster bootstrap.
- `additional_run.py` — calibration, decision-curve, missingness, temporal-block.
- `leakage_diagnostic.py` — released pre-modelling diagnostic (feature ICC, label ICC,
  repeated-cluster fraction, temporal label shift → expected leakage/optimism regimes).
- `reinforce.py`, `m2or_leakage.py` — external decomposition validation across datasets.
- `sim.py`, `grid.py`, `conc.py`, `robust.py` — controlled simulations.
- `make_verified_figures.py`, `fig5_gen.py` — figures.

## Reproducibility

All reported values were regenerated in a single version-pinned environment; the exact
releases are in `results/ENV_PINS.txt`. All models are run single-threaded
(`n_jobs=1`, `OMP_NUM_THREADS=1`) under five prespecified seeds, so results are
deterministic across reruns.

```
pip install -r requirements.txt   # use the pinned versions in results/ENV_PINS.txt
```

## External datasets (not redistributed here; public)

- Diabetes 130-US-hospitals (hospital readmission): UCI Machine Learning Repository,
  Strack et al. 2014 (doi:10.1155/2014/781670).
- M2OR molecule-receptor bioactivity: the public M2OR database; used only as a
  general-clustered-data demonstration of the decomposition.

The WHO DON snapshots under `data/` originate from the CGHSS/Georgetown DON repository
and the WHO DON API; public release preserves WHO source attribution.
