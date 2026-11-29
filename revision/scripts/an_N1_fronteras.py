"""N1 + N4: fronteras P-IG comparables bajo B <= 0.30, d3 eliminado.

Familias:
  - FIS (reglamento v2, ~25 parámetros) ajustado con NSGA-II  [20 semillas]
  - lineal libre (4 pesos en [-1,1] + umbral) con el MISMO NSGA-II  [20 semillas]
  - lineal monótono (pesos >= 0) con el mismo NSGA-II  [20 semillas]
  - Máx (sistema), media ponderada, logística: umbral elegido en validación
  - referencia de Bayes: p, q de un modelo multiclase sobre las mismas 4 señales,
    regla de Lagrange elegida en validación (HGB y logística polinómica)
  - oráculo: la misma regla de Bayes ajustada directamente en prueba (cota)
"""
import json, pickle, sys
import numpy as np
import pandas as pd

import agregadores as A
import an_comun as C

SEMILLAS = list(range(101, 121))
OUT = "salidas_revision"
import os; os.makedirs(OUT, exist_ok=True)

df, tr, va, te = C.datos()
res, flags_all = {}, {}

for fam, lo in [("FIS", None), ("lineal libre", -1.0), ("lineal monotono", 0.0)]:
    tabs = []
    for sem in SEMILLAS:
        prob = C.ProbBin(va, "fis") if fam == "FIS" else C.ProbBin(va, "lineal", lo_w=lo)
        sols = C.nsga(prob, sem)
        t, fl = C.frontera_familia(sols, prob, va, te)
        t["semilla"] = sem; tabs.append(t)
        flags_all[(fam, sem)] = fl
        print(fam, sem, "P@0.40 test =", round(float(t.loc[t.cap == 0.4, "t_P"].iloc[0]), 3), flush=True)
    res[fam] = pd.concat(tabs)

for ag in [A.MaximoActual(), A.MediaPonderada(C.S), A.Supervisado(C.S)]:
    ag.ajusta(tr)
    t, fl = C.frontera_score(ag.riesgo_df(va), ag.riesgo_df(te), va, te)
    res[ag.nombre] = t; flags_all[(ag.nombre, 0)] = fl

for tipo in ["hgb", "poli"]:
    mod = C.modelo_pq(tr, tipo)
    t, fl = C.frontera_bayes(mod, va, te)
    res[f"Bayes ({tipo})"] = t; flags_all[(f"Bayes ({tipo})", 0)] = fl
    res[f"oraculo ({tipo})"] = C.oraculo_test(mod, te)

pickle.dump({"res": res, "flags": flags_all}, open(f"{OUT}/N1.pkl", "wb"))

# resumen: media y rango entre semillas en prueba
filas = []
for nom, t in res.items():
    g = t.groupby("cap")
    for cap, sub in g:
        filas.append({"metodo": nom, "cap": cap,
                      "P": sub.t_P.mean(), "P_sd": sub.t_P.std(ddof=1) if len(sub) > 1 else 0,
                      "P_min": sub.t_P.min(), "P_max": sub.t_P.max(),
                      "IG": sub.t_IG.mean(), "B": sub.t_B.mean(), "prec": sub.t_prec.mean(),
                      "vP": sub.v_P.mean()})
R = pd.DataFrame(filas)
R.to_csv(f"{OUT}/N1_resumen.csv", index=False)
pd.set_option("display.width", 250)
print(R.pivot(index="cap", columns="metodo", values="P").round(3).to_string())
print(R.pivot(index="cap", columns="metodo", values="B").round(3).to_string())
