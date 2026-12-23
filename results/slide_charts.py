import sys,os,numpy as np
sys.path.insert(0,'/home/user/sc')
import analizza_run as a
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
PET,BOR,GR,TXT,TXT2="#006778","#6F0A19","#8c8c8c","#333333","#666666"
plt.rcParams.update({"font.family":["Inter","DejaVu Sans"],"font.size":13,"text.color":TXT,"axes.labelcolor":TXT})
C={"R-like":PET,"W-like":BOR}
LAB={"R-like":"R-like (25 layers, PLE 8)","W-like":"W-like (18 layers, PLE 8, d_ff 4590)"}
rad="/home/user/sc/data/runs"
R=a.carica_run(os.path.join(rad,"R-like"),"R-like");W=a.carica_run(os.path.join(rad,"W-like"),"W-like")
B=a.carica_run("/home/user/sc/base","baseline")
out="/home/user/sc/out";os.makedirs(out,exist_ok=True)
def phases(ax,top=True):
    sch=B["sch"];tps=sch.get("tokens_per_step",163840)
    mix,st1,tot=[sch.get(k,d)*tps/1e9 for k,d in [("mix_start_steps",9155),("stage1_steps",12817),("total_steps",18310)]]
    for i,(x0,x1,l) in enumerate([(0,mix,"Stable · L2 only"),(mix,st1,"Stable · mix"),(st1,tot,"Cooldown")]):
        if i%2==1: ax.axvspan(x0,x1,color="#f2f2f2",zorder=0,lw=0)
        if top: ax.text((x0+x1)/2,1.02,l,transform=ax.get_xaxis_transform(),ha="center",va="bottom",fontsize=11,color=TXT2)
PH_STEPS=[9000,12750,18310]
def two_panel(runs,name):
    vs=sorted(set(B["val"]).intersection(*[set(r["val"]) for r in runs]))
    print([v for v in PH_STEPS if v not in vs])
    tok,vb=a.serie_val(B,vs)
    fig,(ax,ad)=plt.subplots(2,1,figsize=(9,6.4),sharex=True,gridspec_kw={"height_ratios":[1.5,1],"hspace":0.12})
    for x in (ax,ad):
        x.spines[["top","right"]].set_visible(False);x.grid(color="#ececec");x.set_axisbelow(True)
    phases(ax);phases(ad,False)
    m=tok>=0.2
    ax.plot(tok[m],vb[m],color=GR,lw=2.2,label="Baseline (18 layers, PLE 64)")
    ends=[("3.0082",vb[-1],GR)]
    ad.axhline(0,color=GR,lw=1.5)
    for r in runs:
        _,v=a.serie_val(r,vs);c=C[r["nome"]]
        ax.plot(tok[m],v[m],color=c,lw=2.2,label=LAB[r["nome"]])
        ends.append(("%.4f"%v[-1],v[-1],c))
        d=v-vb;ad.plot(tok[1:],d[1:],color=c,lw=2,marker="o",ms=3)
        idx=[vs.index(st) for st in PH_STEPS if st in vs]
        for k in idx:
            ad.plot([tok[k]],[d[k]],"o",ms=11,color=c,mec="white",mew=2.2,zorder=5)
            dy=-16 if r["nome"]=="R-like" else 12
            ad.annotate("%+.3f"%d[k],(tok[k],d[k]),xytext=(0,dy),textcoords="offset points",ha="center",va="center",fontsize=13,color=c,fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2",fc="white",ec="none",alpha=0.9),zorder=6)
    ys=sorted(ends,key=lambda e:e[1]);last=None
    for t,y,c in ys:
        yy=y if last is None else max(y,last+0.04);last=yy
        ax.text(tok[-1]+0.05,yy,t,va="center",fontsize=12,color=c,fontweight="bold")
    ax.set_ylim(2.93,3.7);ax.set_xlim(0,3.3);ax.set_ylabel("Validation CE (nats)")
    ax.legend(frameon=False,loc="upper right",fontsize=12)
    ad.set_ylim(-0.058,0.008);ad.set_ylabel("Δ CE vs baseline")
    ad.set_xlabel("Training tokens (billions)");ad.set_xlim(0,3.3)
    ad.text(0.02,0.9,"Below zero = better than the baseline",transform=ad.transAxes,fontsize=10.5,color=TXT2)
    fig.savefig(os.path.join(out,name+".png"),dpi=200,bbox_inches="tight",facecolor="white");plt.close(fig)
two_panel([R],"slide14_rlike_ce")
two_panel([R,W],"slide15_compare_ce")
# benchmarks
A={r["nome"]:a.analizza(r,B,3.00324) for r in (R,W)}
fig,ax=plt.subplots(figsize=(9,5.2));ax.spines[["top","right","left"]].set_visible(False);ax.grid(axis="x",color="#ececec")
labs=[("hellaswag","HellaSwag"),("piqa","PIQA"),("arc_easy","ARC-Easy"),("arc_challenge","ARC-Challenge")]
for i,(t,l) in enumerate(labs):
    y0=len(labs)-1-i
    for o,n in ((0.16,"R-like"),(-0.16,"W-like")):
        b=[x for x in A[n]["bench"] if x["task"]==t][0];c=C[n];y=y0+o
        ax.plot([b["d"]-b["ic"],b["d"]+b["ic"]],[y,y],color=c,lw=2.4,solid_capstyle="round")
        ax.plot([b["d"]],[y],"o",ms=10,color=c,mec="white",mew=2)
        ax.text(b["d"],y+0.13,"%+.2f pp"%b["d"],ha="center",fontsize=11,color=c,fontweight="bold" if abs(b["d"])>b["ic"] else "normal")
ax.axvline(0,color=GR,lw=1.5);ax.set_yticks(range(len(labs)));ax.set_yticklabels([l for _,l in labs][::-1],fontsize=13)
ax.tick_params(axis="y",length=0);ax.set_xlabel("Accuracy change vs baseline (percentage points, 95% CI)")
ax.legend([Line2D([],[],color=PET,marker="o",lw=2),Line2D([],[],color=BOR,marker="o",lw=2)],["R-like","W-like"],frameon=False,loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=2)
fig.savefig(os.path.join(out,"slide16_benchmarks.png"),dpi=200,bbox_inches="tight",facecolor="white");plt.close(fig)
for n in A:
    print(n,[(b["task"],round(b["d"],2),round(b["ic"],2),round(b["base"],1),round(b["run"],1)) for b in A[n]["bench"]],[round(f[3],3) for f in A[n]["fasi_val"]])
