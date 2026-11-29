# Changelog

## [1.1.0] — unreleased (candidate)

Adds exploratory revision analyses. **No v1.0.0 file is modified** except the two
documentation files listed below; code, preregistration, cached data and the
outputs under `salidas/` are byte-identical to v1.0.0 (verifiable with
`sha256sum -c revision/MANIFEST.sha256`).

### Added
- `revision/scripts/`: analysis scripts N1–N5, N7–N9 and A1 (including the paired
  McNemar comparison `an_N2c_mcnemar_corregido.py` and the graded-utility check
  `an_N3_verif.py`) and the comparison tool `comparar.py`. N6 was not run.
- `revision/results/`: results separated into `exploratory/` (selection on
  validation), `retrospective/` (selection on test) and `historical/`
  (superseded, kept for traceability only), plus figures and the SHA-256 of the
  non-distributed intermediate files.
- `revision/regenerate.sh`: regenerates the preregistered comparison and all
  revision analyses from the repository in a clean virtual environment and
  compares them with the stored results.
- `revision/requirements-lock.txt` (Python 3.13.18, pinned versions),
  `revision/reproduction/` (environment freeze, logs and comparison of the
  clean-environment regeneration) and `revision/MANIFEST.sha256`.
- `CHANGELOG.md`.

### Changed
- `README.md`: repository contents, environment note, short section on the
  revision analyses, and DOI note; the existing list separators were restored.
- `DATA_PROVENANCE.md`: section on the data used by the revision analyses.

### Not changed
- Licence, preregistration, experimental protocols, cached signals, lexical
  resource and all v1.0.0 results. Citation metadata (`CITATION.cff`) are
  unchanged until the associated manuscript is finalised.

## [1.0.0] — 2026-10-05

Initial reproducibility package for the manuscript "Graded Disclosure for
Privacy-Aware Parental Supervision: A Decision Framework with an Interpretable
Fuzzy Policy": preregistration, experimental code, cached signal matrix, lexical
resource and canonical outputs (`salidas/01_preregistered` to
`salidas/07_policy_structure`). Archived at https://doi.org/10.5281/zenodo.23159753.
