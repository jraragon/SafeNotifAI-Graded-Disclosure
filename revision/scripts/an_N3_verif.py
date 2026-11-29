"""N3-verif (v2, 29-11-2026): misma rejilla y protocolo que v1; solo exporta además E, B, IG, P,
frecuencia de d3 y multiplicadores de AMBAS variantes (Plan Conjunto v5.0, §5)."""
import numpy as np, pandas as pd, an_comun as C
df,tr,va,te=C.datos(); yt,qt=C.etiquetas(te)
mod=C.modelo_pq(tr,"hgb"); pt,qqt=C.pq(mod,te); H,Q=yt.mean(),qt.mean()
LAMS=np.geomspace(0.02,80,80); MUS=np.r_[0,np.geomspace(0.005,20,50)]
def run(g,r2,d3):
    u=np.array([0,0,g,1.]); rho=np.array([0,0,r2,1.]); best=None
    for lam in LAMS:
        for mu in MUS:
            V=pt[:,None]*u/H-lam*rho-(mu*qqt/Q)[:,None]*(np.arange(4)>=2); V[:,1]=-np.inf
            if not d3: V[:,3]=-np.inf
            nv=V.argmax(1); E=rho[nv].mean(); B=(nv>=2)[qt].mean(); U=u[nv][yt].mean()
            if E<=0.10 and B<=0.30 and (best is None or U>best[0]): best=(U,E,B,(nv==3).mean(),(nv>=2)[yt].mean(),(nv>=2).mean(),lam,mu)
    return best
rows=[]
for g in [0.5,0.75,1.0]:
    for r2 in [0.10,0.25,0.40]:
        a=run(g,r2,True); b=run(g,r2,False)
        rows.append(dict(gamma=g,rho2=r2,U_d3=a[0],U_sin=b[0],ganancia=a[0]-b[0],E_d3=a[1],B_d3=a[2],f_d3=a[3],
                         P_d3=a[4],IG_d3=a[5],lam_d3=a[6],mu_d3=a[7],E_sin=b[1],B_sin=b[2],f_d3_sin=b[3],P_sin=b[4],IG_sin=b[5],lam_sin=b[6],mu_sin=b[7]))
R=pd.DataFrame(rows); R.to_csv("salidas_revision/N3_verif_restricciones_en_prueba.csv",index=False); print(R.round(3).to_string(index=False))
