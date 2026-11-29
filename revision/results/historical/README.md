# Historical (superseded) results — do not use

Kept only for traceability. They are excluded from the comparison performed by `revision/regenerate.sh`.

| File | Why it was superseded | Replaced by |
|---|---|---|
| `N2_mcnemar_OBSOLETO_semilla_elegida_con_test.csv` | The representative ("median") seed was chosen using protection on the **test** partition. | `../exploratory/N2c_mcnemar_corregido.csv` (seed chosen on validation; all seed pairs reported) |
| `an_N3_verif_v1.py`, `N3_verif_restricciones_en_prueba_v1.csv` | First version: exported metrics of the variant with d3 only. | `../../scripts/an_N3_verif.py` and `../retrospective/N3_verif_restricciones_en_prueba.csv` (same grid and protocol; adds E, B, I_G, P and d3 frequency of both variants; common columns identical) |

`an_N2b_bootstrap.py` still writes the superseded McNemar table, to this `historical/` location only, marked as obsolete.
