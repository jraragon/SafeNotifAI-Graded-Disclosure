"""N1b: frontera de capacidad (umbral fijado en prueba, igual para todas las familias).
N2:  incertidumbre — bootstrap pareado en prueba y bootstrap anidado (validación+prueba).
N3 (parcial): sensibilidad a beta (tope de B) en {0.20, 0.25, 0.30, 0.35, 0.40}.
"""
import pickle, os
import numpy as np
import pandas as pd

import agregadores as A
import an_comun as C

OUT = "salidas_revision"; os.makedirs(OUT, exist_ok=True)
SEMILLAS = list(range(101, 121))
BETAS = [0.20, 0.25, 0.30, 0.35, 0.40]
df, tr, va, te = C.datos()
yv, qv = C.etiquetas(va); yt, qt = C.etiquetas(te)
Xv, Xt = va[C.S].to_numpy(float), te[C.S].to_numpy(float)


def curva_toda(s, y, q):
    """Para una puntuación: arrays (IG, P, B, umbral) de todos los cortes."""
    o = np.argsort(-s, kind="stable"); ss = s[o]
    fin = np.r_[np.nonzero(np.diff(ss))[0], len(s) - 1]
    cy, cq = np.cumsum(y[o])[fin], np.cumsum(q[o])[fin]
    return (fin + 1) / len(s), cy / y.sum(), cq / q.sum(), ss[fin]


def mejor_de(curvas, cap, beta):
    best = 0.0
    for IG, P, B, _ in curvas:
        ok = (IG <= cap + 1e-12) & (B <= beta + 1e-12)
        if ok.any():
            best = max(best, float(P[ok].max()))
    return best


# --- puntuaciones de cada familia --------------------------------------------
scores = {}           # nombre -> lista de (sv, st)
for fam, lo in [("FIS", None), ("lineal libre", -1.0), ("lineal monotono", 0.0)]:
    for sem in SEMILLAS:
        prob = C.ProbBin(va, "fis") if fam == "FIS" else C.ProbBin(va, "lineal", lo_w=lo)
        sols = C.nsga(prob, sem)
        lst = []
        for x in sols:
            if fam == "FIS":
                import decisivo as D
                m, c = D.construye(x, prob.reglas)
                sv, st = m.riesgo(Xv), m.riesgo(Xt)
            else:
                w = np.asarray(x[:4]) / (np.linalg.norm(x[:4]) + 1e-12)
                sv, st = Xv @ w, Xt @ w
            lst.append((sv, st, x))
        scores[(fam, sem)] = lst
    print("hecho", fam, flush=True)

for ag in [A.MaximoActual(), A.MediaPonderada(C.S), A.Supervisado(C.S)]:
    ag.ajusta(tr)
    scores[(ag.nombre, 0)] = [(ag.riesgo_df(va), ag.riesgo_df(te), None)]
MUS = np.r_[0, np.geomspace(0.01, 20, 60)]
for tipo in ["hgb", "poli"]:
    mod = C.modelo_pq(tr, tipo)
    pv, qqv = C.pq(mod, va); pt, qqt = C.pq(mod, te)
    H, Q = yv.mean(), qv.mean()
    scores[(f"Bayes ({tipo})", 0)] = [(pv / H - mu * qqv / Q, pt / H - mu * qqt / Q, mu) for mu in MUS]

pickle.dump(scores, open(f"{OUT}/N2_scores.pkl", "wb"))

# --- N1b: capacidad en prueba ------------------------------------------------
filas = []
for (nom, sem), lst in scores.items():
    curvas = [curva_toda(st, yt, qt) for _, st, _ in lst]
    for beta in BETAS:
        for cap in C.CAPS:
            filas.append({"metodo": nom, "semilla": sem, "beta": beta, "cap": cap,
                          "P": mejor_de(curvas, cap, beta)})
K = pd.DataFrame(filas)
K.to_csv(f"{OUT}/N1b_capacidad.csv", index=False)
Ks = K.groupby(["metodo", "beta", "cap"]).P.agg(["mean", "std", "min", "max"]).reset_index()
Ks.to_csv(f"{OUT}/N1b_capacidad_resumen.csv", index=False)
pd.set_option("display.width", 250)
for beta in BETAS:
    print(f"\n== capacidad en prueba, beta={beta} ==")
    print(Ks[Ks.beta == beta].pivot(index="cap", columns="metodo", values="mean").round(3).to_string())
