"""N2: bootstrap anidado. Se remuestrean validación y prueba; en cada réplica se
vuelve a elegir (solución, umbral) en la validación remuestreada con IG<=cap y
B<=beta, y se mide en la prueba remuestreada. Captura el ruido de selección (184
NOE en validación) y el de prueba. Además: tasa de incumplimiento de las
restricciones en prueba, y McNemar pareado en el punto prerregistrado.

N3 (parcial): reoptimización de FIS y lineal para beta en {0.20, 0.40}.
"""
import pickle, os
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import an_comun as C

OUT = "salidas_revision"
df, tr, va, te = C.datos()
yv, qv = C.etiquetas(va); yt, qt = C.etiquetas(te)
scores = pickle.load(open(f"{OUT}/N2_scores.pkl", "rb"))

SEM_BOOT = list(range(101, 106))        # 5 semillas por familia optimizada
metodos = {}
for (nom, sem), lst in scores.items():
    if nom in ("FIS", "lineal libre", "lineal monotono") and sem not in SEM_BOOT:
        continue
    metodos.setdefault(nom, []).append([(sv, st) for sv, st, _ in lst])


def elige(cands, iv, cap, beta):
    """cands: lista de (sv, st). Devuelve (k, umbral) óptimo en validación remuestreada."""
    y, q = yv[iv], qv[iv]
    best = (-1, None, None)
    for k, (sv, _) in enumerate(cands):
        u, p = C.mejor_umbral(sv[iv], y, q, cap, beta)
        if u is not None and p > best[0] + 1e-12:
            best = (p, k, u)
    return best[1], best[2]


def evalua(cands, k, u, it):
    f = cands[k][1][it] >= u
    return C.mide_bin(f, yt[it], qt[it])


def nested(cap, beta, R=400, semilla=0):
    rng = np.random.default_rng(semilla)
    filas = []
    for r in range(R):
        iv = rng.integers(0, len(va), len(va))
        it = rng.integers(0, len(te), len(te))
        for nom, grupos in metodos.items():
            vals = []
            for cands in grupos:
                k, u = elige(cands, iv, cap, beta)
                if k is None:
                    continue
                vals.append(evalua(cands, k, u, it))
            if not vals:
                continue
            filas.append({"rep": r, "metodo": nom,
                          **{m: float(np.mean([v[m] for v in vals])) for m in ("P", "IG", "B", "prec")}})
    return pd.DataFrame(filas)


pd.set_option("display.width", 250)
resumen = []
for cap, beta in [(0.40, 0.30), (0.30, 0.30), (0.25, 0.30)]:
    Nb = nested(cap, beta)
    Nb.to_csv(f"{OUT}/N2_nested_cap{cap}_b{beta}.csv", index=False)
    W = Nb.pivot(index="rep", columns="metodo", values="P")
    Bw = Nb.pivot(index="rep", columns="metodo", values="B")
    Iw = Nb.pivot(index="rep", columns="metodo", values="IG")
    for nom in W.columns:
        d = W["FIS"] - W[nom]
        resumen.append({"cap": cap, "beta": beta, "metodo": nom,
                        "P_med": W[nom].median(), "P_lo": W[nom].quantile(.025), "P_hi": W[nom].quantile(.975),
                        "dif_FIS_med": d.median(), "dif_lo": d.quantile(.025), "dif_hi": d.quantile(.975),
                        "pr_FIS_gana": float((d > 0).mean()),
                        "pr_B_incumple": float((Bw[nom] > beta).mean()),
                        "pr_E_incumple": float((0.25 * Iw[nom] > 0.25 * cap).mean())})
    print(f"cap {cap} beta {beta} hecho", flush=True)
Rz = pd.DataFrame(resumen)
Rz.to_csv(f"{OUT}/N2_nested_resumen.csv", index=False)
print(Rz.round(3).to_string(index=False))

# --- McNemar en el punto prerregistrado (cap 0.40, beta 0.30), selección honesta
N1 = pickle.load(open(f"{OUT}/N1.pkl", "rb"))
fl = N1["flags"]
def flags_de(nom):
    ks = [k for k in fl if k[0] == nom]
    return [fl[k][0.4] for k in ks if 0.4 in fl[k]]
fis = flags_de("FIS")
P_fis = [f[yt].mean() for f in fis]
f_med = fis[int(np.argsort(P_fis)[len(P_fis) // 2])]     # semilla mediana
mc = []
for nom in ["lineal libre", "lineal monotono", "supervisado (logistica)", "max (sistema actual)",
            "media ponderada", "Bayes (hgb)", "Bayes (poli)"]:
    g = flags_de(nom)
    Pg = [f[yt].mean() for f in g]
    other = g[int(np.argsort(Pg)[len(Pg) // 2])]
    for sub, mask in [("danino", yt), ("NOE", qt), ("NO", ~yt & ~qt)]:
        a = int((f_med & ~other & mask).sum()); b = int((~f_med & other & mask).sum())
        p = binomtest(a, a + b).pvalue if a + b else 1.0
        mc.append({"vs": nom, "subconjunto": sub, "solo_FIS": a, "solo_otro": b, "p_mcnemar": p})
MC = pd.DataFrame(mc); os.makedirs(f"{OUT}/historico", exist_ok=True)
MC.to_csv(f"{OUT}/historico/N2_mcnemar_OBSOLETO_semilla_elegida_con_test.csv", index=False)  # OBSOLETO: la semilla se elige con etiquetas de prueba; usar an_N2c
print(MC.to_string(index=False))

# --- N3 parcial: reoptimizar con otros beta -------------------------------------
filas = []
for beta in [0.20, 0.40]:
    for fam, lo in [("FIS", None), ("lineal libre", -1.0)]:
        for sem in SEM_BOOT:
            prob = C.ProbBin(va, "fis", bmax=beta) if fam == "FIS" else C.ProbBin(va, "lineal", lo_w=lo, bmax=beta)
            sols = C.nsga(prob, sem)
            t, _ = C.frontera_familia(sols, prob, va, te, bmax=beta)
            # capacidad en prueba con las soluciones reoptimizadas (umbral en prueba)
            Xt = te[C.S].to_numpy(float)
            caps_k = []
            for cap in C.CAPS:
                best = 0.0
                for x in sols:
                    if fam == "FIS":
                        import decisivo as D
                        m, c = D.construye(x, prob.reglas); st = m.riesgo(Xt)
                    else:
                        w = np.asarray(x[:4]); st = Xt @ (w / (np.linalg.norm(w) + 1e-12))
                    u, p = C.mejor_umbral(st, yt, qt, cap, beta)
                    if u is not None: best = max(best, p)
                caps_k.append(best)
            t["capacidad"] = caps_k
            t["beta"] = beta; t["familia"] = fam; t["semilla"] = sem
            filas.append(t)
        print("beta", beta, fam, flush=True)
RB = pd.concat(filas); RB.to_csv(f"{OUT}/N3_reopt_beta.csv", index=False)
print(RB.groupby(["beta", "familia", "cap"]).t_P.mean().unstack(1).round(3).to_string())
