"""Utilidades comunes de los análisis de revisión (N1-N9).

Formulación binaria (d3 eliminado: todo nivel >= 2 cuenta como d2):
  IG = fracción de mensajes que llegan al tutor
  P  = exhaustividad sobre OFP+OFG
  B  = fracción de NOE que llega al tutor
  E  = 0.25 * IG   (con rho = (0,0,0.25,1) y sin d3)
"""
import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination

import agregadores as A
import decisivo as D
import esquema as E
import experimento as X
import fis
import metricas as M

S = E.SENALES_FUSION
B_MAX = 0.30
CAPS = np.round(np.arange(0.15, 0.501, 0.025), 3)   # topes de IG; 0.40 <-> E <= 0.10
POB, GEN = D.POBLACION, D.GENERACIONES


def datos():
    df = X._offendes()
    tr, va, te = [df[df[E.COL_SPLIT] == s].reset_index(drop=True)
                  for s in ("train", "validation", "test")]
    return df, tr, va, te


def etiquetas(d):
    y = d[E.COL_PELIGROSO].to_numpy().astype(bool)
    q = d[E.COL_EXPLETIVO].to_numpy().astype(bool)
    return y, q


def mide_bin(flag, y, q):
    flag = np.asarray(flag, bool)
    return {"IG": float(flag.mean()), "P": float(flag[y].mean()),
            "B": float(flag[q].mean()), "E": 0.25 * float(flag.mean()),
            "prec": float(y[flag].mean()) if flag.any() else np.nan,
            "n_flag": int(flag.sum())}


# --- umbral óptimo en validación para una puntuación 1-D ----------------------

def mejor_umbral(s, y, q, cap, bmax=B_MAX):
    """Máx P con IG <= cap y B <= bmax barriendo el umbral de la puntuación s."""
    s = np.asarray(s, float)
    o = np.argsort(-s, kind="stable")
    ss = s[o]
    cy, cq = np.cumsum(y[o]), np.cumsum(q[o])
    n = len(s)
    # cortes válidos solo entre valores distintos (empates van juntos)
    fin = np.r_[np.nonzero(np.diff(ss))[0], n - 1]
    k = fin + 1
    IG, P, B = k / n, cy[fin] / y.sum(), cq[fin] / q.sum()
    ok = (IG <= cap + 1e-12) & (B <= bmax + 1e-12)
    if not ok.any():
        return None, None
    j = np.argmax(np.where(ok, P, -1))
    return float(ss[fin[j]]), float(P[j])


# --- familias optimizadas con NSGA-II (mismo optimizador y presupuesto) -------

class ProbBin(Problem):
    """min (IG, -P) s.a. B <= bmax en validación. Familia: 'fis' o 'lineal'."""

    def __init__(self, va, familia, reglas=None, bmax=B_MAX, lo_w=-1.0):
        self.familia, self.bmax = familia, bmax
        self.Xv = va[S].to_numpy(float)
        self.y, self.q = etiquetas(va)
        if familia == "fis":
            self.reglas = reglas if reglas is not None else fis.reglamento_v2()
            base = D.Problema(va, self.reglas)
            xl, xu = base.xl.copy(), base.xu.copy()
        else:
            xl = np.r_[[lo_w] * 4, -1.0]
            xu = np.r_[[1.0] * 4, 1.0]
        super().__init__(n_var=len(xl), n_obj=2, n_ieq_constr=1, xl=xl, xu=xu)

    def flag(self, x, Xm):
        if self.familia == "fis":
            m, c = D.construye(x, self.reglas)
            return m.riesgo(Xm) >= c[1]          # nivel >= 2; d3 se pliega en d2
        w = np.asarray(x[:4])
        nw = np.linalg.norm(w) + 1e-12
        return (Xm @ w) / nw >= x[4]

    def _evaluate(self, P, out, *a, **k):
        F, G = [], []
        for x in P:
            f = self.flag(x, self.Xv)
            ig = f.mean(); pr = f[self.y].mean(); b = f[self.q].mean()
            F.append([ig, -pr]); G.append([b - self.bmax])
        out["F"], out["G"] = np.array(F), np.array(G)


def nsga(prob, semilla, pob=POB, gen=GEN):
    res = minimize(prob, NSGA2(pop_size=pob, sampling=FloatRandomSampling(),
                               crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20),
                               eliminate_duplicates=True),
                   get_termination("n_gen", gen), seed=semilla, verbose=False,
                   save_history=False)
    # se guarda la población final completa, no solo el frente (más puntos por tope)
    pop = res.pop
    return pop.get("X")


def frontera_familia(sols, prob, va, te, caps=CAPS, bmax=B_MAX):
    """Para cada tope de IG: mejor solución en validación, medida en prueba."""
    yv, qv = etiquetas(va); yt, qt = etiquetas(te)
    Xv, Xt = va[S].to_numpy(float), te[S].to_numpy(float)
    V = []
    for x in sols:
        fv = prob.flag(x, Xv)
        V.append((x, mide_bin(fv, yv, qv)))
    filas, flags = [], {}
    for cap in caps:
        ok = [(x, m) for x, m in V if m["IG"] <= cap + 1e-12 and m["B"] <= bmax + 1e-12]
        if not ok:
            filas.append({"cap": cap}); continue
        x, mv = max(ok, key=lambda t: (t[1]["P"], -t[1]["IG"]))
        ft = prob.flag(x, Xt)
        mt = mide_bin(ft, yt, qt)
        flags[cap] = ft
        filas.append({"cap": cap, **{f"v_{k}": v for k, v in mv.items()},
                      **{f"t_{k}": v for k, v in mt.items()}})
    return pd.DataFrame(filas), flags


def frontera_score(sv, st, va, te, caps=CAPS, bmax=B_MAX):
    yv, qv = etiquetas(va); yt, qt = etiquetas(te)
    filas, flags = [], {}
    for cap in caps:
        u, pv = mejor_umbral(sv, yv, qv, cap, bmax)
        if u is None:
            filas.append({"cap": cap}); continue
        mv = mide_bin(sv >= u, yv, qv)
        ft = st >= u
        flags[cap] = ft
        filas.append({"cap": cap, **{f"v_{k}": v for k, v in mv.items()},
                      **{f"t_{k}": v for k, v in mide_bin(ft, yt, qt).items()}})
    return pd.DataFrame(filas), flags


# --- referencia de Bayes: p = P(dañino|x), q = P(NOE|x) -----------------------

def modelo_pq(tr, tipo="hgb", semilla=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    clase = np.where(tr[E.COL_PELIGROSO] == 1, 2, np.where(tr[E.COL_EXPLETIVO] == 1, 1, 0))
    Xtr = tr[S].to_numpy(float)
    if tipo == "hgb":
        mod = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                             max_leaf_nodes=15, l2_regularization=1.0,
                                             random_state=semilla)
    else:
        mod = make_pipeline(PolynomialFeatures(3, include_bias=False), StandardScaler(),
                            LogisticRegression(max_iter=3000, C=1.0))
    mod.fit(Xtr, clase)
    return mod


def pq(mod, d):
    pr = mod.predict_proba(d[S].to_numpy(float))
    return pr[:, 2], pr[:, 1]


def frontera_bayes(mod, va, te, caps=CAPS, bmax=B_MAX, mus=None):
    """Regla de Lagrange: avisar si p/|H| - mu q/|Q| supera un umbral.

    Se recorre mu en rejilla y el umbral en validación (la familia de
    semiplanos en (p, q) contiene a la política óptima si p y q son exactas).
    """
    yv, qv = etiquetas(va); yt, qt = etiquetas(te)
    pv, qqv = pq(mod, va); pt, qqt = pq(mod, te)
    H, Q = yv.mean(), qv.mean()          # escalas de |H|/N y |Q|/N
    mus = np.r_[0, np.geomspace(0.01, 20, 60)] if mus is None else mus
    filas, flags = [], {}
    for cap in caps:
        mejor = None
        for mu in mus:
            sv = pv / H - mu * qqv / Q
            u, p_ = mejor_umbral(sv, yv, qv, cap, bmax)
            if u is not None and (mejor is None or p_ > mejor[0] + 1e-12):
                mejor = (p_, mu, u)
        if mejor is None:
            filas.append({"cap": cap}); continue
        _, mu, u = mejor
        fv = (pv / H - mu * qqv / Q) >= u
        ft = (pt / H - mu * qqt / Q) >= u
        flags[cap] = ft
        filas.append({"cap": cap, "mu": mu,
                      **{f"v_{k}": v for k, v in mide_bin(fv, yv, qv).items()},
                      **{f"t_{k}": v for k, v in mide_bin(ft, yt, qt).items()}})
    return pd.DataFrame(filas), flags


def oraculo_test(mod, te, caps=CAPS, bmax=B_MAX):
    """Cota superior optimista: la misma familia ajustada directamente en prueba."""
    return frontera_bayes(mod, te, te, caps, bmax)[0]
