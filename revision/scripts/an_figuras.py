import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R="salidas_revision/"; O="fig/"
plt.rcParams.update({"font.size":9,"axes.edgecolor":"#999","axes.labelcolor":"#191919","xtick.color":"#666","ytick.color":"#666"})
K=pd.read_csv(R+"N1b_capacidad_resumen.csv"); K=K[K.beta==0.30]
ser=[("Bayes (hgb)","Referencia de Bayes","#257de0","o"),("lineal libre","Lineal (NSGA-II)","#f47230","s"),
     ("FIS","FIS (NSGA-II)","#00b894","D"),("supervisado (logistica)","Logística","#f2a600","v")]
fig,ax=plt.subplots(figsize=(5.2,3.4))
for k,lab,c,m in ser:
    s=K[K.metodo==k].sort_values("cap")
    ax.plot(s.cap,s["mean"],color=c,lw=2,marker=m,ms=4,label=lab)
    if s["std"].notna().any() and s["std"].fillna(0).max()>0:
        ax.fill_between(s.cap,s["min"],s["max"],color=c,alpha=.15,lw=0)
    ax.annotate(lab,(s.cap.iloc[-1],s["mean"].iloc[-1]),xytext=(4,0),textcoords="offset points",va="center",fontsize=7.5,color="#191919")
ax.axvline(0.40,color="#999",lw=.8,ls=":"); ax.text(0.402,0.47,"E≤0.10\n(prerreg.)",fontsize=7,color="#666")
ax.set_xlabel("Tope de alertas al tutor, $I_G$ (prueba)"); ax.set_ylabel("Protección $P$ (prueba)")
ax.set_xlim(0.14,0.60); ax.grid(alpha=.25,lw=.5); ax.spines[["top","right"]].set_visible(False)
pass
fig.tight_layout(); fig.savefig(O+"capacidad.pdf"); fig.savefig(O+"capacidad.png",dpi=160)
N5=pd.read_csv(R+"N5_reglas.csv")
fig,ax=plt.subplots(figsize=(5.2,2.4)); tipos=[("experto (v2)","Reglamento experto (10 semillas)","#00b894"),("consecuentes permutados","Consecuentes permutados (20)","#257de0"),("aleatorio","Reglamentos aleatorios (20)","#f47230")]
for i,(t,lab,c) in enumerate(tipos):
    v=N5[N5.tipo==t].cap40.values; y=i+np.random.default_rng(i).uniform(-.12,.12,len(v))
    ax.scatter(v,y,s=22,color=c,edgecolor="white",lw=.8,zorder=3); ax.plot([np.mean(v)]*2,[i-.25,i+.25],color="#191919",lw=1.5)
ax.set_yticks(range(3)); ax.set_yticklabels([l for _,l,_ in tipos]); ax.invert_yaxis()
ax.set_xlabel("Capacidad en prueba, $P$ con $I_G\\leq0.40$, $B\\leq0.30$"); ax.grid(axis="x",alpha=.25,lw=.5); ax.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig(O+"reglas.pdf"); fig.savefig(O+"reglas.png",dpi=160)
