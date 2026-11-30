# Changelog

## [1.1.0] — 2026-12-01

Adds exploratory revision analyses. **No v1.0.0 file is modified** except the three
documentation and citation files listed below; code, preregistration, cached data and the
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
- `README.md`: repository title, associated manuscript, repository contents,
  environment note, short section on the revision analyses, and DOI note; the
  existing list separators were restored.
- `DATA_PROVENANCE.md`: associated manuscript and section on the data used by
  the revision analyses.
- `CITATION.cff`: version 1.1.0, release date, concept DOI (all versions) and
  associated manuscript (in preparation).

### Not changed
- Licence, authors, preregistration, experimental protocols, cached signals,
  lexical resource and all v1.0.0 results.

## [1.0.0] — 2026-10-05

Initial reproducibility package: preregistration, experimental code, cached
signal matrix, lexical resource and canonical outputs
(`salidas/01_preregistered` to `salidas/07_policy_structure`).
Archived at https://doi.org/10.5281/zenodo.23159754.
