import numpy as np, itertools
import esquema as E, experimento as X, experimentos_finales as F
df=X._offendes(); tr,va,te=[df[df.split==s] for s in ("train","validation","test")]
for quitar in [None,"malsonante"]:
    va2,te2=va.copy(),te.copy()
    if quitar: va2[quitar]=0.0; te2[quitar]=0.0
    por={}
    for sem in [11,23,37]:
        por[sem]=F.puntos_fis(F.frente_fis(tr,va2,sem),va2,te2)
    for b in [0.10,0.20]:
        for k in [1,2,3]:
            for combo in itertools.combinations([11,23,37],k):
                pts=sum((por[s] for s in combo),[])
                p=F.en_presupuesto(pts,b)
                print(quitar,b,combo,round(p["test"]["proteccion"],3),round(p["test"]["sobreexp_noe"],3),round(p["test"]["exposicion"],3))
        vals=[F.en_presupuesto(por[s],b)["test"] for s in [11,23,37]]
        print(quitar,b,"media 3 semillas",round(np.mean([v["proteccion"] for v in vals]),3),round(np.mean([v["sobreexp_noe"] for v in vals]),3))
