# Graded Disclosure for Privacy-Aware Parental Supervision

Reproducibility package for the manuscript:

**Graded Disclosure for Privacy-Aware Parental Supervision: A Decision Framework with an Interpretable Fuzzy Policy**

This repository contains the experimental code, cached signal representation,
preregistration material, and reported outputs supporting the analyses in the
manuscript.

## Scope

The paper studies parental supervision as a graded-disclosure decision problem.
Rather than treating supervision as a binary notification decision, the
experimental framework represents disclosure through ordered decision levels
and evaluates protection jointly with information exposure.

An interpretable fuzzy inference system (FIS) is studied as one policy
instantiation and is compared with alternative score-level policies under the
experimental protocol described in the manuscript.

## Repository contents

- `01_preregistration/` — preregistration material.
- `datos/` — cached signal matrix and supporting data resources.
- `salidas/01_preregistered/` — preregistered comparison.
- `salidas/02_frontier/` — disclosure-budget frontier.
- `salidas/03_ablation/` — signal-zeroing ablation.
- `salidas/04_sensitivity/` — sensitivity analysis.
- `salidas/05_cross_platform/` — cross-platform robustness analysis.
- `salidas/06_objective_alignment/` — post-hoc objective-aligned linear-policy analysis.
- `salidas/07_policy_structure/` — policy-level distributions and structural inspection.
- `revision/` — exploratory, post hoc revision analyses added in v1.1.0, with their
  results, pinned environment, regeneration script and integrity manifest
  (see `revision/README.md`).
- `CHANGELOG.md` — differences between versions.

## Environment

The v1.0.0 experiments were independently checked using Python 3.11.
Byte-level reproduction of the v1.1.0 revision analyses uses Python 3.13.18 and
the pinned versions in `revision/requirements-lock.txt` (see `revision/README.md`).

Create a virtual environment:

    python -m venv .venv

On Windows PowerShell, activate it and install the dependencies:

    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

## Reproduction

Main preregistered comparison:

    python decisivo.py

Frontier, ablation, sensitivity, and cross-platform analyses:

    python experimentos_finales.py

Policy-level distributions and learned coefficients:

    python 1_niveles_y_coeficientes.py

Objective-aligned linear-policy analysis:

    python 3_lineal_ajustado_mismo_objetivo.py

Exploratory reconstruction of the high-protection frontier point:

    python 4_punto_frontera_0769.py

## Reported results

Canonical outputs are stored under `salidas/`. These directories contain the
results distributed with the paper rather than a history of intermediate
executions.

The objective-aligned linear analysis is post hoc. It is included to clarify
the interpretation of comparisons between aggregation families under different
optimization procedures.

## Revision analyses (v1.1.0)

`revision/` contains exploratory analyses carried out after the preregistered
comparison: comparable frontiers under the same optimizer and budget, nested
bootstrap uncertainty, paired comparisons, graded-utility sensitivity, an
empirical Bayes reference, rule-structure tests, decision overlap and
cross-platform transfer. They reuse the test partition and are therefore
exploratory; some are retrospective (selection on test) and are labelled as such.
Superseded results are kept separately under `revision/results/historical/`.
The preregistered comparison in `salidas/01_preregistered/` remains the only
confirmatory result; all v1.0.0 code, data and outputs are unchanged.

Regeneration and comparison with the stored results:

    bash revision/regenerate.sh <empty_work_dir>

## Data provenance

The evaluation uses OffendES, an external research resource. The cached signal
representation used by the decision-policy experiments is included as
`datos/senales_offendes.csv`.

See `DATA_PROVENANCE.md` for the distinction between external source data,
cached experimental signals, and the original SafeNotifAI project.

## Reproducibility boundary

The cached signal matrix permits reproduction of the decision-policy experiments
without repeatedly executing the upstream NLP models.

Byte-level differences in serialized files may occur because of encoding or
floating-point serialization. During preparation of this artifact, the reported
CSV outputs were reproduced with zero numerical difference, and the
objective-alignment JSON was reproduced with zero semantic differences.

## License

This repository is distributed under the GNU General Public License v3.0.
See `LICENSE`.

External datasets and resources retain their respective original terms and are
not relicensed by this repository.

## Funding

This work was supported by the CRISIS project (PID2025-172325OB-C33), funded by MICIU/AEI/10.13039/501100011033 and by ERDF, EU.

## Citation

Citation metadata are provided in `CITATION.cff`.

Persistent archive DOI: https://doi.org/10.5281/zenodo.23159753
(the archived release is v1.0.0; v1.1.0 has not been archived yet).
