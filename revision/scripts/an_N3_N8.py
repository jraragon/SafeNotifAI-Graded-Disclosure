"""N3: utilidades graduadas. Política de Bayes por mensaje con niveles d0..d3:
    v_d = u_d p/|H| - lam rho_d/N - mu q 1[d>=2]/|Q|,   d* = argmax v_d
  u = (0, 0, gamma, 1), rho = (0, 0, rho2, 1); E <= 0.10, B <= 0.30 en validación.
  Objetivo U = suma de u_d sobre dañinos / |H|. Se compara con la versión binaria
  (d3 prohibido) y con el FIS prerregistrado (5 semillas originales, niveles reales).
N8: transferencia entre plataformas en las 6 direcciones (origen -> cada destino).
"""
import os
import numpy as np
import pandas as pd

import agregadores as A
import an_comun as C
import decisivo as D
import metricas as M

OUT = "salidas_revision"
df, tr, va, te = C.datos()
yv, qv = C.etiquetas(va); yt, qt = C.etiquetas(te)

# --- N3 ---------------------------------------------------------------------
mod = C.modelo_pq(tr, "hgb")
pv, qqv = C.pq(mod, va); pt, qqt = C.pq(mod, te)
Hv, Qv = yv.mean(), qv.mean()


def niveles(p, q, gamma, rho2, lam, mu, d3=True):
    u = np.array([0, 0, gamma, 1.0]); rho = np.array([0, 0, rho2, 1.0])
    V = (p[:, None] * u / Hv) - lam * rho - (mu * q / Qv)[:, None] * (np.arange(4) >= 2)
    if not d3: V[:, 3] = -np.inf
    V[:, 1] = -np.inf                      # d1 no entra en el objetivo
    return V.argmax(1)


def met(nv, y, q, gamma, rho2):
    u = np.array([0, 0, gamma, 1.0]); rho = np.array([0, 0, rho2, 1.0])
    dg = nv >= 2
    return {"U": float(u[nv][y].mean()), "P": float(dg[y].mean()), "E": float(rho[nv].mean()),
            "B": float(dg[q].mean()), "IG": float(dg.mean()), "f_d3": float((nv == 3).mean())}


filas = []
LAMS = np.geomspace(0.05, 50, 40); MUS = np.r_[0, np.geomspace(0.01, 10, 30)]
for gamma in [0.5, 0.75, 1.0]:
    for rho2 in [0.10, 0.25, 0.40]:
        for d3 in [True, False]:
            best = None
            for lam in LAMS:
                for mu in MUS:
                    m = met(niveles(pv, qqv, gamma, rho2, lam, mu, d3), yv, qv, gamma, rho2)
                    if m["E"] <= 0.10 and m["B"] <= 0.30 and (best is None or m["U"] > best[0]):
                        best = (m["U"], lam, mu)
            if best is None:
                continue
            mt = met(niveles(pt, qqt, gamma, rho2, best[1], best[2], d3), yt, qt, gamma, rho2)
            filas.append({"gamma": gamma, "rho2": rho2, "d3_permitido": d3, **{f"t_{k}": v for k, v in mt.items()}})
        print("gamma", gamma, "rho2", rho2, flush=True)

# FIS prerregistrado, con sus niveles reales, bajo cada utilidad
fis_lv = []
for sem in D.SEMILLAS:
    r = D.ajusta_fis(va, sem); m, c = r
    fis_lv.append(M.a_nivel(m.riesgo(te[C.S].to_numpy(float)), c))
for gamma in [0.5, 0.75, 1.0]:
    for rho2 in [0.10, 0.25, 0.40]:
        ms = [met(np.where(n == 1, 0, n), yt, qt, gamma, rho2) for n in fis_lv]
        filas.append({"gamma": gamma, "rho2": rho2, "d3_permitido": "FIS prerreg.",
                      **{f"t_{k}": float(np.mean([x[k] for x in ms])) for k in ms[0]}})
R3 = pd.DataFrame(filas); R3.to_csv(f"{OUT}/N3_utilidades.csv", index=False)
pd.set_option("display.width", 250)
print(R3.round(3).to_string(index=False))

# --- N8 ---------------------------------------------------------------------
PLAT = ["youtube", "instagram", "twitter"]
filas = []
for src in PLAT:
    fit = pd.concat([tr[tr.media == src], va[va.media == src]]).reset_index(drop=True)
    trs = tr[tr.media == src].reset_index(drop=True)
    yf, qf = C.etiquetas(fit)
    pols = {}
    for fam, lo in [("FIS", None), ("lineal libre", -1.0)]:
        for sem in [101, 102, 103]:
            prob = C.ProbBin(fit, "fis") if fam == "FIS" else C.ProbBin(fit, "lineal", lo_w=lo)
            sols = C.nsga(prob, sem)
            ok = []
            for x in sols:
                f = prob.flag(x, prob.Xv); mm = C.mide_bin(f, yf, qf)
                if mm["IG"] <= 0.40 and mm["B"] <= 0.30: ok.append((mm["P"], x))
            if ok:
                x = max(ok, key=lambda t: t[0])[1]
                pols.setdefault(fam, []).append(lambda d, x=x, prob=prob: prob.flag(x, d[C.S].to_numpy(float)))
    lr = A.Supervisado(C.S).ajusta(trs)
    u, _ = C.mejor_umbral(lr.riesgo_df(fit), yf, qf, 0.40)
    if u is not None:
        pols["logistica"] = [lambda d, u=u: lr.riesgo_df(d) >= u]
    mb = C.modelo_pq(trs, "hgb")
    pf, qqf = C.pq(mb, fit); H, Q = yf.mean(), qf.mean(); best = None
    for mu in np.r_[0, np.geomspace(0.01, 20, 60)]:
        u, p = C.mejor_umbral(pf / H - mu * qqf / Q, yf, qf, 0.40)
        if u is not None and (best is None or p > best[0]): best = (p, mu, u)
    if best:
        _, mu, u = best
        def fb(d, mu=mu, u=u, mb=mb, H=H, Q=Q):
            p_, q_ = C.pq(mb, d); return (p_ / H - mu * q_ / Q) >= u
        pols["Bayes (hgb)"] = [fb]
    for dst in PLAT:
        ted = te[te.media == dst].reset_index(drop=True); yd, qd = C.etiquetas(ted)
        for nom, L in pols.items():
            ms = [C.mide_bin(f(ted), yd, qd) for f in L]
            filas.append({"origen": src, "destino": dst, "metodo": nom,
                          **{k: float(np.mean([m[k] for m in ms])) for k in ("P", "IG", "B", "prec")}})
    print("origen", src, flush=True)
R8 = pd.DataFrame(filas); R8.to_csv(f"{OUT}/N8_transferencia.csv", index=False)
print(R8.round(3).to_string(index=False))
