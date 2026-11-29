"""F3-R: compara la referencia congelada (ZIP v3 / salidas de la primera ejecución) con la
regeneración en entorno limpio. Para cada fichero: identidad de hash; si difiere, máxima
diferencia numérica celda a celda. Además, tabla de cifras centrales con veredicto.
Uso: python3 comparar.py <dir_referencia_repo> <dir_regenerado_repo> <salida_dir>
"""
import hashlib, json, os, sys
import numpy as np
import pandas as pd

REF, NEW, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

# ---------------------------------------------------------------- ficheros
filas = []
pares = [("salidas_repro", f) for f in ("decisivo_tabla.csv", "decisivo.json")]
pares += [("salidas_revision", f) for f in sorted(os.listdir(os.path.join(REF, "salidas_revision")))
          if f.endswith((".csv", ".txt"))]
for d, f in pares:
    r, n = os.path.join(REF, d, f), os.path.join(NEW, d, f)
    if not os.path.exists(n):
        filas.append(dict(fichero=f"{d}/{f}", identico=False, max_dif=np.nan, nota="NO REGENERADO")); continue
    same = sha(r) == sha(n)
    md, nota = (0.0, "") if same else (np.nan, "")
    if not same and f.endswith(".csv"):
        a, b = pd.read_csv(r), pd.read_csv(n)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            nota = f"forma distinta {a.shape} vs {b.shape}"
        else:
            num = a.select_dtypes("number").columns
            md = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)))) if len(num) else 0.0
            txt = [c for c in a.columns if c not in num]
            if txt and not (a[txt].astype(str).values == b[txt].astype(str).values).all():
                nota = "columnas de texto distintas"
    elif not same:
        nota = "texto distinto (ver diff)"
    filas.append(dict(fichero=f"{d}/{f}", identico=same, max_dif=md, nota=nota))
F = pd.DataFrame(filas)
F.to_csv(f"{OUT}/comparacion_ficheros.csv", index=False)

# ---------------------------------------------------------------- cifras centrales
def lee(base, f): return pd.read_csv(os.path.join(base, "salidas_revision", f))
def t5(base):
    t = pd.read_csv(os.path.join(base, "salidas_repro", "decisivo_tabla.csv")).set_index("metodo")
    return t
C = []
def add(bloque, cifra, ref, new, tol, tipo):
    d = abs(new - ref) if pd.notna(ref) and pd.notna(new) else np.nan
    C.append(dict(bloque=bloque, cifra=cifra, referencia=ref, regenerado=new, diferencia=d,
                  tolerancia=tol, tipo=tipo,
                  veredicto="OK" if (pd.notna(d) and d <= tol + 1e-12) else "REVISAR"))

T5r, T5n = t5(REF), t5(NEW)
for m in T5r.index:
    for k in ["proteccion", "exposicion", "sobreexp_noe", "exposicion_mensajes", "llamadas"]:
        add("N0 Tabla 5", f"{m} | {k}", T5r.loc[m, k], T5n.loc[m, k], 0.0, "T0 central")

R1r, R1n = lee(REF, "N1_resumen.csv"), lee(NEW, "N1_resumen.csv")
for cap in [0.30, 0.40]:
    for m in R1r.metodo.unique():
        a = R1r[(R1r.metodo == m) & (R1r.cap == cap)]; b = R1n[(R1n.metodo == m) & (R1n.cap == cap)]
        for k in ["P", "B", "IG"]:
            add("N1a/N4 honesta", f"{m} | IG<={cap} | {k}", a[k].iloc[0], b[k].iloc[0], 0.0005, "T0 central")

Kr, Kn = lee(REF, "N1b_capacidad_resumen.csv"), lee(NEW, "N1b_capacidad_resumen.csv")
for m in Kr.metodo.unique():
    a = Kr[(Kr.metodo == m) & (Kr.beta == 0.30) & (Kr.cap == 0.40)]; b = Kn[(Kn.metodo == m) & (Kn.beta == 0.30) & (Kn.cap == 0.40)]
    add("N1b capacidad retrospectiva", f"{m} | beta .30 IG<=.40 | P", a["mean"].iloc[0], b["mean"].iloc[0], 0.0005, "T0 central")

Nr, Nn = lee(REF, "N2_nested_resumen.csv"), lee(NEW, "N2_nested_resumen.csv")
for cap in [0.40, 0.30]:
    for m in Nr.metodo.unique():
        a = Nr[(Nr.metodo == m) & (Nr.cap == cap)]; b = Nn[(Nn.metodo == m) & (Nn.cap == cap)]
        for k in ["P_med", "dif_FIS_med", "dif_lo", "dif_hi", "pr_B_incumple", "pr_E_incumple"]:
            add("N2 bootstrap anidado", f"{m} | IG<={cap} | {k}", a[k].iloc[0], b[k].iloc[0], 0.0005, "T0 central")

Mr, Mn = lee(REF, "N2c_mcnemar_corregido.csv"), lee(NEW, "N2c_mcnemar_corregido.csv")
for i in range(len(Mr)):
    for k in ["solo_FIS", "solo_otro", "p", "frac_p_lt_05", "frac_FIS_mas"]:
        add("N2c McNemar", f"{Mr.vs[i]} | {Mr['sub'][i]} | {k}", Mr[k][i], Mn[k][i], 1e-9 if k != "p" else 1e-12, "T0 central")

Vr, Vn = lee(REF, "N3_verif_restricciones_en_prueba.csv"), lee(NEW, "N3_verif_restricciones_en_prueba.csv")
for i in range(len(Vr)):
    for k in ["U_d3", "U_sin", "ganancia", "E_d3", "E_sin", "B_d3", "B_sin", "f_d3"]:
        add("N3-verif", f"gamma {Vr.gamma[i]} rho2 {Vr.rho2[i]} | {k}", Vr[k][i], Vn[k][i], 0.0005, "T0 central")

for f, keys, grp in [("N5_reglas.csv", ["P40", "cap40"], "tipo"), ("N9_ablacion_reglas.csv", ["P40", "cap40"], "regla")]:
    a, b = lee(REF, f).groupby(grp)[keys].mean(), lee(NEW, f).groupby(grp)[keys].mean()
    for g in a.index:
        for k in keys:
            add(f"secundario {f[:2]}", f"{g} | {k} (media)", a.loc[g, k], b.loc[g, k], 0.0005, "T0 secundario")
a, b = lee(REF, "N7_solape.csv"), lee(NEW, "N7_solape.csv")
for i in range(len(a)):
    add("secundario N7", f"{a.a[i]} vs {a.b[i]} | Jaccard", a.jaccard_todos[i], b.jaccard_todos[i], 0.0005, "T0 secundario")
a, b = lee(REF, "N8_transferencia.csv"), lee(NEW, "N8_transferencia.csv")
for i in range(len(a)):
    for k in ["P", "IG", "B"]:
        add("secundario N8", f"{a.origen[i]}->{a.destino[i]} {a.metodo[i]} | {k}", a[k][i], b[k][i], 0.0005, "T0 secundario")

C = pd.DataFrame(C)
C.to_csv(f"{OUT}/comparacion_cifras.csv", index=False)
res = {"ficheros": len(F), "ficheros_identicos": int(F.identico.sum()),
       "cifras": len(C), "cifras_OK": int((C.veredicto == "OK").sum()),
       "cifras_REVISAR": C[C.veredicto != "OK"][["bloque", "cifra", "referencia", "regenerado", "diferencia"]].to_dict("records")}
json.dump(res, open(f"{OUT}/comparacion_resumen.json", "w"), indent=1, default=float)
pd.set_option("display.width", 220)
print(F.to_string(index=False))
print(json.dumps({k: v for k, v in res.items() if k != "cifras_REVISAR"}), "| REVISAR:", len(res["cifras_REVISAR"]))
print(C.groupby("bloque").veredicto.value_counts().unstack(fill_value=0).to_string())
