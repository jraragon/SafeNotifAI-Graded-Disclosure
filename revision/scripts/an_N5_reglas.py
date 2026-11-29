"""N5: ¿aporta la estructura experta de reglas? Reglamentos aleatorios de igual
tamaño, reajustados con el mismo NSGA-II y presupuesto.
  (a) consecuentes permutados entre las 10 reglas (antecedentes intactos)
  (b) reglamentos totalmente aleatorios (antecedentes y consecuentes)
N9: ablación por regla con reajuste (peso de la regla fijado a 0).
N7: solapamiento de decisiones (Jaccard) entre semillas y familias en IG<=0.40.
"""
import copy, os, pickle
import numpy as np
import pandas as pd

import an_comun as C
import decisivo as D
import fis

OUT = "salidas_revision"
df, tr, va, te = C.datos()
yt, qt = C.etiquetas(te)
Xt = te[C.S].to_numpy(float)
TERMS = ["bajo", "medio", "alto"]
CONS = ["nada", "aviso", "indicador", "alerta"]


def evalua_reglas(reglas, sem, bmax=C.B_MAX, fijar_cero=None):
    prob = C.ProbBin(va, "fis", reglas=reglas, bmax=bmax)
    if fijar_cero is not None:
        j = 3 * len(C.S) + fijar_cero
        prob.xl[j] = 0.0; prob.xu[j] = 1e-9
    sols = C.nsga(prob, sem)
    t, _ = C.frontera_familia(sols, prob, va, te, caps=[0.30, 0.40], bmax=bmax)
    cap = {}
    for c in [0.30, 0.40]:
        best = 0.0
        for x in sols:
            m, cc = D.construye(x, reglas)
            u, p = C.mejor_umbral(m.riesgo(Xt), yt, qt, c, bmax)
            if u is not None: best = max(best, p)
        cap[c] = best
    g = lambda c, k: float(t.loc[t.cap == c, k].iloc[0]) if k in t and t.loc[t.cap == c, k].notna().any() else np.nan
    return {"P40": g(0.40, "t_P"), "B40": g(0.40, "t_B"), "IG40": g(0.40, "t_IG"),
            "P30": g(0.30, "t_P"), "cap40": cap[0.40], "cap30": cap[0.30]}


def regla_aleatoria(rng, i):
    k = rng.integers(1, 4)                                   # 1-3 señales en el antecedente
    sen = rng.choice(C.S, size=k, replace=False)
    ant = {s: list(rng.choice(TERMS, size=rng.integers(1, 3), replace=False)) for s in sen}
    return fis.Regla(f"Z{i:02d}", ant, str(rng.choice(CONS)), fis.FUENTE_CUANTILES)


filas = []
base = fis.reglamento_v2()
for sem in range(101, 111):
    filas.append({"tipo": "experto (v2)", "rep": sem, **evalua_reglas(base, sem)})
print("experto hecho", flush=True)
rng = np.random.default_rng(7)
for rep in range(20):
    perm = copy.deepcopy(base)
    cs = [r.consecuente for r in perm]; rng.shuffle(cs)
    for r, c in zip(perm, cs): r.consecuente = c
    filas.append({"tipo": "consecuentes permutados", "rep": rep, **evalua_reglas(perm, 200 + rep)})
    alea = [regla_aleatoria(rng, i) for i in range(10)]
    filas.append({"tipo": "aleatorio", "rep": rep, **evalua_reglas(alea, 300 + rep)})
    print("rep", rep, flush=True)
R5 = pd.DataFrame(filas); R5.to_csv(f"{OUT}/N5_reglas.csv", index=False)
print(R5.groupby("tipo")[["P40", "cap40", "P30", "cap30", "B40"]].describe().T.round(3).to_string())

# --- N9 ---------------------------------------------------------------------
filas = []
for k, r in enumerate(base):
    for sem in range(101, 106):
        filas.append({"regla": r.id, "consecuente": r.consecuente, "semilla": sem,
                      **evalua_reglas(base, sem, fijar_cero=k)})
    print("N9", r.id, flush=True)
R9 = pd.DataFrame(filas); R9.to_csv(f"{OUT}/N9_ablacion_reglas.csv", index=False)
ref = R5[R5.tipo == "experto (v2)"][["P40", "cap40"]].mean()
s9 = R9.groupby(["regla", "consecuente"])[["P40", "cap40"]].mean()
s9["caida_P40"] = ref.P40 - s9.P40; s9["caida_cap40"] = ref.cap40 - s9.cap40
print(s9.round(3).to_string())

# --- N7 ---------------------------------------------------------------------
N1 = pickle.load(open(f"{OUT}/N1.pkl", "rb"))
fl = N1["flags"]
def lista(nom): return [fl[k][0.4] for k in fl if k[0] == nom and 0.4 in fl[k]]
jac = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
noms = ["FIS", "lineal libre", "lineal monotono", "supervisado (logistica)",
        "max (sistema actual)", "media ponderada", "Bayes (hgb)"]
rep = {n: lista(n) for n in noms}
filas = []
for i, a in enumerate(noms):
    for b in noms[i:]:
        if a == b:
            L = rep[a]
            v = [jac(L[x], L[y]) for x in range(len(L)) for y in range(x + 1, len(L))] or [1.0]
        else:
            v = [jac(x, y) for x in rep[a] for y in rep[b]]
        filas.append({"a": a, "b": b, "jaccard_todos": float(np.mean(v))})
        # Jaccard restringido a dañinos detectados
        if a != b:
            v2 = [jac(x & yt, y & yt) for x in rep[a] for y in rep[b]]
            filas[-1]["jaccard_daninos"] = float(np.mean(v2))
R7 = pd.DataFrame(filas); R7.to_csv(f"{OUT}/N7_solape.csv", index=False)
print(R7.round(3).to_string(index=False))
# Rashomon: cuántos dañinos detecta CUALQUIER semilla del FIS vs todas
U = np.logical_or.reduce(rep["FIS"]) & yt; I = np.logical_and.reduce(rep["FIS"]) & yt
print("FIS 20 semillas: dañinos detectados por alguna", int(U.sum()), "por todas", int(I.sum()), "de", int(yt.sum()))
