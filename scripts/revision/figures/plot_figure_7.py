"""Render expression-scale calibration and frozen biological contrasts."""
from matplotlib.colors import Normalize
from plot_common import *
from common import CONDITION, CONDITIONS, CONTRASTS, CONTRAST_LABELS
from matplotlib.ticker import MultipleLocator

C_COND=("#0072B2","#4D4D4D","#009E73","#D55E00","#875692","#54A9D2","#B17A00","#BF6097")
CONDITION_COLORS=dict(zip(CONDITIONS,C_COND))
TOTAL_METHODS=("NoScaleCPU","ScaleCPU","NominalTopN_OLS","RetainedToken_OLS")
TOTAL_SYMBOLS=dict(zip(TOTAL_METHODS,("x","o","s","^")))
TOTAL_LABELS=("Top2All, no scale","Top2All, scale","Nominal TopN OLS","Retained-token OLS")
TOTALS=dict(zip(TOTAL_METHODS,TOTAL_LABELS))
MODELS=("Top2All","Ridge","kNN3")

def totals(fig,letter,x,w,limit):
    design="OOF" if letter=="A" else "LOCO"
    heading(fig,x-.047,.98,letter,design)
    ax=add(fig,x,.715,w,.208)
    data=panel("7",letter)
    ax.plot([0,limit],[0,limit],color=GRAY,ls="--",lw=.85,zorder=1)
    for method in TOTAL_METHODS:
        sub=[r for r in data if r["method"]==method]
        ex=[float(r["truth_total"])/1e6 for r in sub]
        pred=[float(r["prediction_total"])/1e6 for r in sub]
        colors=[CONDITION_COLORS[r["condition"]] for r in sub]
        if method=="NoScaleCPU":
            ax.scatter(ex,pred,c=colors,marker=TOTAL_SYMBOLS[method],s=22,lw=1.1,zorder=2)
        else:
            ax.scatter(ex,pred,facecolors="none" if method!="ScaleCPU" else colors,edgecolors=colors,
                       marker=TOTAL_SYMBOLS[method],s={"ScaleCPU":20,"NominalTopN_OLS":35,"RetainedToken_OLS":53}[method],lw=1.08,
                       zorder={"ScaleCPU":3,"NominalTopN_OLS":4,"RetainedToken_OLS":5}[method])
    unit="ERCC-normalized counts (×10$^{6}$)"
    ax.set(xlim=(0,limit),ylim=(0,limit),xlabel="Measured total\n"+unit,
           ylabel="Predicted total\n"+unit)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.set_aspect("equal",adjustable="box")
    axis_grid(ax,"both")

def gene_effects(fig):
    heading(fig,.039,.537,"C",None)
    data=panel("7","C")
    for j,(metric,title) in enumerate((("pearson","Pearson gain"),("mae","MAE reduction (log1p)"))):
        ax=add(fig,.171+.42*j,.418,.35,.081)
        for i,design in enumerate(("OOF","LOCO")):
            record=next(r for r in data if r["design"]==design and r["metric"]==metric)
            effect,lo,hi=[float(record[k]) for k in ("median_paired_delta","bootstrap_ci_low","bootstrap_ci_high")]
            color=BLUE if i==0 else RIDGE
            ax.hlines(i,lo,hi,color=color,lw=2,zorder=2)
            ax.vlines([lo,hi],i-.15,i+.15,color=color,lw=1.5,zorder=2)
            ax.scatter(effect,i,marker="o" if i==0 else "D",s=26,facecolors="none",edgecolors=INK,lw=.9,zorder=3)
        ax.set(yticks=[0,1],yticklabels=["OOF","LOCO"],ylim=(1.5,-.5),xlabel=title,
              xlim=(.25,.69) if metric=="pearson" else (.045,.065))
        ax.axvline(0,color=GRAY,ls="--",lw=.6)
        axis_grid(ax)

def contrast_panels(fig):
    heading(fig,.039,.332,"D",None)
    rs=panel("7","D")
    ims=[]
    for j,(design,title) in enumerate((("OOF","OOF"),("LOCO","LOCO cross-fit"))):
        ax=add(fig,.382+.275*j,.086,.225,.19)
        matrix=[[float(next(r["pearson"] for r in rs if r["design"]==design and r["method"]==m and r["contrast"]==i))
                 for m in MODELS] for i in CONTRASTS]
        im=ax.pcolormesh([-.5,.5,1.5,2.5],[i-.5 for i in range(8)],matrix,
                         cmap="RdBu",norm=Normalize(-1,1),shading="flat",rasterized=False)
        ax.set(xlim=(-.5,2.5),ylim=(6.5,-.5))
        ims.append(im)
        for row,values in enumerate(matrix):
            for col,value in enumerate(values):
                ax.text(col,row,f"{value:.2f}",ha="center",va="center",fontsize=8.2,
                        color="white" if abs(value)>.56 else INK)
        ax.set(title=title,xticks=[0,1,2],xticklabels=["Top2All","Ridge","kNN3"],yticks=list(range(7)),
               yticklabels=list(CONTRAST_LABELS) if j==0 else [])
        ax.tick_params(length=0,pad=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax=add(fig,.917,.086,.017,.19)
    bar=fig.colorbar(ims[0],cax=cax,ticks=[-1,0,1])
    bar.solids.set_rasterized(False)
    bar.ax.tick_params(labelsize=8,length=2)
    fig.text(.953,.181,"Pearson r",fontsize=8,rotation=90,va="center")

if __name__=="__main__":
    fig=fig_mm(190,220)
    dat=panel("7","A")+panel("7","B")
    maxval=max(float(r[k])/1e6 for r in dat for k in ("truth_total","prediction_total"))
    limit=(int(maxval/5)+1)*5
    for letter,x in (("A",.103),("B",.558)):
        totals(fig,letter,x,.385,limit)
    methods=[Line2D([],[],color=INK,lw=0,marker=TOTAL_SYMBOLS[m],fillstyle="none" if m!="ScaleCPU" else "full",
                    markersize=5,label=TOTALS[m]) for m in TOTAL_METHODS]
    methods.append(Line2D([],[],color=GRAY,ls="--",lw=.8,label="Identity"))
    fig.legend(handles=methods,loc="center",bbox_to_anchor=(.52,.641),ncol=5,frameon=False,
               handletextpad=.25,columnspacing=.8)
    groups=[Line2D([],[],color=CONDITION_COLORS[cond],lw=0,marker="o",ms=4,label=CONDITION[cond]) for cond in CONDITIONS]
    fig.legend(handles=groups,loc="center",bbox_to_anchor=(.53,.605),ncol=4,frameon=False,
               handletextpad=.25,columnspacing=1.3)
    gene_effects(fig)
    contrast_panels(fig)
    save(fig,"7")
