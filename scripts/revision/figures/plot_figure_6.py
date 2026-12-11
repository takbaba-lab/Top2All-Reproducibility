"""Render comparative performance from registered, frozen benchmark summaries."""
from plot_common import *
from matplotlib.ticker import FixedLocator, FormatStrFormatter

ORDER=("Top2All","Top2AllNoLabel","Ridge","RidgeMatched","MLP","kNN1","kNN3","kNN5","SameConditionMean","GlobalMean")

def methods(fig,letter,left,start):
    design="OOF" if letter=="A" else "LOCO"
    results={(r["method"],r["metric"]):float(r["value"]) for r in panel("6",letter)}
    methods=[m for m in ORDER if (m,"pearson") in results]
    heading(fig,left,.976,letter,design)
    xorig=(start,start+.178)
    y=range(len(methods))
    for metric,x,w in zip(("pearson","mae"),xorig,(.122,.105)):
        ax=add(fig,x,.706,w,.225)
        for index,m in enumerate(methods):
            mark(ax,results[m,metric],index,m,size=29)
        ax.set_ylim(len(methods)-.5,-.5)
        ax.set_yticks(list(y))
        ax.axhline(len(methods)-1.5,color=GRAY,ls=":",lw=.65)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0,pad=4)
        if metric=="pearson":
            labels=[("Top2All (label)" if design=="OOF" else "Top2All (no label)") if m=="Top2All" else TEXTS[m] for m in methods]
            ax.set(yticklabels=labels,xlim=(-1,1.035),xticks=[-1,0,1],xlabel="Pearson r")
            ax.axvline(0,color=GRAY,lw=.6,ls="--")
        else:
            ax.set(yticklabels=[],xlim=(0,.38),xticks=[0,.1,.2,.3],xlabel="MAE (log1p)")
        axis_grid(ax)
    for m in ("Ridge","RidgeMatched"):
        assert (m,"pearson") in results

def expressed(fig):
    heading(fig,.035,.604,"C",None)
    ax=add(fig,.104,.421,.858,.132)
    order=("fixed23098","expressed_any","detection_ge6","relative_mean_ge_positive_median")
    records=panel("6","C")
    chosen=("Top2All","Ridge","GlobalMean","SameConditionMean")
    for i,method in enumerate(chosen):
        by_target={r["target"]:float(r["median"]) for r in records if r["method"]==method}
        x=[k+(i-1.5)*.10 for k in range(4)]
        vals=[by_target[t] for t in order]
        mark(ax,x,vals,method,size=26,clip_on=False)
        assert all(.5 < v <=1 for v in vals)
    ax.set(xlim=(-.40,3.40),ylim=(0,1),yticks=[0,.25,.50,.75,1],xticks=range(4),ylabel="Sample-wise Pearson r",
       xticklabels=["Fixed targets\n23,098","Expressed\n6,951","Detected in 6+\n6,935","Higher mean\n3,476"])
    ax.tick_params(axis="x",length=0,pad=4)
    axis_grid(ax,"y")
    fig.legend(handles=[handle(m, "Top2All (aware, 42/1234)" if m=="Top2All" else None) for m in chosen],
              loc="center",bbox_to_anchor=(.54,.341),ncol=4,frameon=False,handletextpad=.35,columnspacing=1.15)

def labels(fig):
    heading(fig,.035,.303,"D","Condition labels")
    records=panel("6","D")
    summaries={r["metric"]:r for r in panel("6","D_seed_summary")}
    cohorts={key:{int(r["seed_log1p"]) for r in records if r["cohort"]==key} for key in ("published","new")}
    assert cohorts=={"published":set(range(42,45)),"new":set(range(45,52))}
    fig.legend(handles=[Line2D([],[],marker="o",color=BLUE,lw=0,ms=4.5,label="Original 3 pairs"),
                        Line2D([],[],marker="s",color=ORANGE,lw=0,ms=4.5,label="Added 7 pairs"),
                        Line2D([],[],marker="D",color=RIDGE,lw=1,ms=4.5,label="Median + 95% seed CI")],
               frameon=False,loc="center",bbox_to_anchor=(.33,.268),ncol=3,handletextpad=.32,columnspacing=.7)
    for j,(metric,title) in enumerate((("pearson","Pearson gain"),("mae","MAE reduction (log1p)"))):
        ax=add(fig,.095+.278*j,.094,.238,.145)
        sub=[r for r in records if r["metric"]==metric]
        for r in sub:
            color,marker=(BLUE,"o") if r["cohort"]=="published" else (ORANGE,"s")
            ax.scatter(int(r["seed_log1p"]),float(r["median_paired_gene_delta"]),color=color,marker=marker,s=18,zorder=3)
        sr=summaries[metric]
        error(ax,53,float(sr["median_across_seeds"]),float(sr["bootstrap_ci_low"]),float(sr["bootstrap_ci_high"]),RIDGE)
        ax.axhline(0,ls="--",lw=.7,color=GRAY)
        ax.set(title=title,xlim=(41.2,54.2),xticks=[*range(42,52),53],xticklabels=[*(str(n) for n in range(42,52)),"All"])
        ax.tick_params(axis="x",pad=1.7,labelrotation=55)
        axis_grid(ax,"y")
    fig.text(.34,.036,"Reconstruction seed",fontsize=8.3,ha="center",color=MUTED)

def depth(fig):
    heading(fig,.653,.303,"E",None)
    ax=add(fig,.713,.086,.251,.152)
    rs=[r for r in panel("6","E") if r["metric"]=="pearson"]
    doses=[100,200,300,500,1000,2000]
    for method in ("Ridge","S3_Top2All"):
        by_depth={int(r["topn"]):float(r["value"]) for r in rs if r["method"]==method}
        vals=[by_depth[i] for i in doses]
        ax.plot(range(len(doses)),vals,color=COLORS[method],ls="-" if method=="Ridge" else "--",lw=1)
        mark(ax,range(len(doses)),vals,method,size=19)
    ax.set(xlim=(-.2,5.2),ylim=(.70,.93),xticks=range(6),xticklabels=[str(x) for x in doses],yticks=[.70,.80,.90],
           xlabel="Nominal TopN",ylabel="Gene-wise Pearson r")
    ax.tick_params(axis="x",labelrotation=33,pad=1.5)
    axis_grid(ax,"y")
    fig.legend(handles=[handle("Ridge"),handle("S3_Top2All","Top2All, no label")],loc="center",bbox_to_anchor=(.84,.263),
               ncol=2,frameon=False,handletextpad=.25,columnspacing=.5)

if __name__=="__main__":
    fig=fig_mm(190,226)
    methods(fig,"A",.035,.197)
    methods(fig,"B",.533,.694)
    expressed(fig)
    labels(fig)
    depth(fig)
    save(fig,"6")
