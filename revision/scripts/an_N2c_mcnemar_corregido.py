"""McNemar corregido: la semilla representativa se elige SIN etiquetas de prueba
(mediana de P en validación) y, además, se dan todos los pares de semillas."""
import pickle, numpy as np, pandas as pd
from scipy.stats import binomtest
import an_comun as C
df,tr,va,te=C.datos(); yt,qt=C.etiquetas(te)
N1=pickle.load(open("salidas_revision/N1.pkl","rb")); res,fl=N1["res"],N1["flags"]
def por_semilla(nom):
    t=res[nom]; t=t[t.cap==0.4]
    out=[]
    for k in [k for k in fl if k[0]==nom and 0.4 in fl[k]]:
        vP = float(t[t.semilla==k[1]].v_P.iloc[0]) if "semilla" in t else float(t.v_P.iloc[0])
        out.append((k[1],vP,fl[k][0.4]))
    return out
def rep(nom):
    L=por_semilla(nom); L.sort(key=lambda x:(x[1],x[0])); return L[(len(L)-1)//2]
fis=por_semilla("FIS"); s_f=rep("FIS")
filas=[]
for nom in ["lineal libre","lineal monotono","supervisado (logistica)","max (sistema actual)","media ponderada"]:
    s_o=rep(nom); otros=por_semilla(nom)
    for sub,m in [("danino",yt),("NOE",qt),("NO",~yt&~qt)]:
        a=int((s_f[2]&~s_o[2]&m).sum()); b=int((~s_f[2]&s_o[2]&m).sum())
        ps=[binomtest(int((f[2]&~o[2]&m).sum()),max(1,int((f[2]&~o[2]&m).sum()+(~f[2]&o[2]&m).sum()))).pvalue for f in fis for o in otros]
        difs=[int((f[2]&~o[2]&m).sum())-int((~f[2]&o[2]&m).sum()) for f in fis for o in otros]
        filas.append(dict(vs=nom,sub=sub,sem_FIS=s_f[0],sem_otro=s_o[0],solo_FIS=a,solo_otro=b,
            p=binomtest(a,a+b).pvalue if a+b else 1.0, n_pares=len(ps),
            dif_mediana=float(np.median(difs)),frac_p_lt_05=float(np.mean(np.array(ps)<0.05)),
            frac_FIS_mas=float(np.mean(np.array(difs)>0))))
R=pd.DataFrame(filas); R.to_csv("salidas_revision/N2c_mcnemar_corregido.csv",index=False)
pd.set_option("display.width",250); print(R.to_string(index=False))
# incumplimiento individual de B y E en prueba (selección honesta, cap 0.40)
for nom in ["FIS","lineal libre","lineal monotono"]:
    t=res[nom]; t=t[t.cap==0.4]
    print(nom,"semillas con B_test>0.30:",int((t.t_B>0.30).sum()),"/",len(t),"| con E_test>0.10:",int((t.t_E>0.10).sum()))
