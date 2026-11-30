# Revision analyses (v1.1.0)

This directory adds a set of **exploratory, post hoc analyses** to the v1.0.0 reproducibility
package. They reuse the same cached signals, the same OffendES labels and splits, and the same
v1.0.0 modules (`fis.py`, `agregadores.py`, `metricas.py`, `decisivo.py`, ...). Apart from
`README.md`, `DATA_PROVENANCE.md` and `CITATION.cff`, nothing in v1.0.0 has been modified: the preregistration,
code, cached data and reported outputs under `salidas/` are byte-identical to v1.0.0.

**Status of the evidence.** The only confirmatory result remains the preregistered comparison
(`salidas/01_preregistered/`, produced by `decisivo.py`). All analyses in this directory were
designed after that comparison and **reuse the test partition**; they must be read as
exploratory. Some of them are additionally **retrospective**: thresholds or multipliers are
selected on the test partition itself, so they describe the capacity of a policy family and are
not performance estimates.

## Layout

| Path | Content |
|---|---|
| `scripts/` | Analysis scripts (`an_*.py`) and the comparison tool (`comparar.py`). They import the v1.0.0 modules unchanged. |
| `results/exploratory/` | Results with selection on the validation partition (honest selection), evaluated on test. |
| `results/retrospective/` | Results with selection on the test partition (capacity, upper reference). |
| `results/historical/` | Superseded results, kept only for traceability. **Do not use.** See its README. |
| `results/figures/` | Figures generated from `N1b_capacidad_resumen.csv` and `N5_reglas.csv`. |
| `results/intermediate_pkl.sha256` | SHA-256 of the two large intermediate files (`N1.pkl`, `N2_scores.pkl`, 473 MB), which are regenerated and not distributed. |
| `reproduction/` | Logs, environment freeze and file-by-file / figure-by-figure comparison of the clean-environment regeneration. See `reproduction/NOTES.md`. |
| `requirements-lock.txt` | Pinned versions used for byte-level reproduction (Python 3.13.18). |
| `regenerate.sh` | Regenerates N0 and all revision analyses from this repository and compares them with the stored results. |
| `MANIFEST.sha256` | SHA-256 of every file of the repository at v1.1.0 (`sha256sum -c revision/MANIFEST.sha256` from the repository root). |

## Analyses and files

| Id | Question | Script | Results | Status |
|---|---|---|---|---|
| N0 | Reproduction of the preregistered comparison | `decisivo.py` (v1.0.0) | `salidas/01_preregistered/` | preregistered |
| N1, N4 | Comparable P–I<sub>G</sub> frontiers under B ≤ 0.30, d3 removed, same NSGA-II budget (FIS, linear free/monotone, 20 seeds) vs. score policies and an empirical Bayes reference | `an_N1_fronteras.py` | `exploratory/N1_resumen.csv` | exploratory (rows `oraculo (*)`: retrospective) |
| N1b | Capacity of each family with thresholds set on test, β ∈ {0.20,…,0.40} | `an_N2_capacidad_bootstrap.py` | `retrospective/N1b_capacidad*.csv` | retrospective |
| N2 | Nested bootstrap (validation and test resampled, selection repeated; 400 replicates) | `an_N2b_bootstrap.py` | `exploratory/N2_nested_*.csv` | exploratory, conditional on the generated candidates |
| N2c | Paired McNemar; representative seed chosen on validation; all seed pairs | `an_N2c_mcnemar_corregido.py` | `exploratory/N2c_mcnemar_corregido.csv` | exploratory; seed pairs are not independent |
| N3 | Graded utilities u = (0,0,γ,1), costs ρ<sub>2</sub>; with/without d3 | `an_N3_N8.py` | `exploratory/N3_utilidades.csv` | exploratory (constraints nominal on validation) |
| N3-verif | Same, with E ≤ 0.10 and B ≤ 0.30 imposed on test for both variants | `an_N3_verif.py` | `retrospective/N3_verif_restricciones_en_prueba.csv` | retrospective; hypothetical utilities |
| N3-β | FIS and linear re-optimised for β ∈ {0.20, 0.40} | `an_N2b_bootstrap.py` | `exploratory/N3_reopt_beta.csv` | exploratory (column `capacidad`: retrospective) |
| N5 | Expert rule base vs. permuted and random rule bases, same re-tuning | `an_N5_reglas.py` | `exploratory/N5_reglas.csv` | exploratory |
| N7 | Decision overlap (Jaccard) between seeds and families | `an_N5_reglas.py` | `exploratory/N7_solape.csv`; seed-dependence count in `reproduction/logs/an_N5_reglas.log` (last line) | exploratory |
| N8 | Cross-platform transfer, all source→target directions | `an_N3_N8.py` | `exploratory/N8_transferencia.csv` | exploratory |
| N9 | Single-rule ablation with re-tuning | `an_N5_reglas.py` | `exploratory/N9_ablacion_reglas.csv` | exploratory |
| A1 | Attempted reconstruction of two expletive-signal values reported in v1.0.0 (not reproducible) | `an_A1_expletivo.py` | `exploratory/A1_expletivo.txt` | traceability |

N6 (linear policy with interactions) was planned but **not run**.

## Reproduction

    bash revision/regenerate.sh <empty_work_dir>              # full run, ~25 min on 2 CPUs
    ONLY_N0=1 bash revision/regenerate.sh <empty_work_dir>    # preregistered comparison only, ~1-2 min

The script checks the Python version, takes a snapshot of this repository, obtains the OffendES
label files from their original source at commit `3a15cde85f5aeb920da36737daa79982a6e8b88d`
(they are not redistributed here), creates a virtual environment with
`requirements-lock.txt`, runs the scripts unchanged and compares every output with the stored
results (N0 against `salidas/01_preregistered/`). It exits with a non-zero status if any file or
figure differs. Requires bash, git, and network access to GitHub and PyPI (Linux or macOS; on
Windows use WSL).

### Tolerances

| Level | Applies to | Criterion |
|---|---|---|
| T0 | Python 3.13.18 and `requirements-lock.txt` | Byte-identical output files. |
| T1 | Deterministic components with other versions (score policies, Bayes reference, McNemar, seeded bootstrap) | Equal to 3 decimals, or deviation ≤ 0.005 in P, B, E, I<sub>G</sub> with a documented cause. |
| T2 | NSGA-II results (FIS, linear) with other numpy/pymoo versions | Seed means within ±2 between-seed standard errors and unchanged conclusions (sign of differences, whether a 95% interval contains 0, compliance with B and E). |

### Verification performed for v1.1.0

Clean-environment regeneration (new virtual environment, fresh clones of this repository at
v1.0.0 and of OffendES): all 18 result files byte-identical to the stored results (including N0
against the v1.0.0 preregistered outputs) and 493/493 compared figures with zero difference.
This is a clean-environment reproduction by the analysis authors, complemented by a separate
audit of the evidence; it is not an independent reproduction. Details in `reproduction/`.
