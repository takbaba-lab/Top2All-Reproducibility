"""Render supplementary evaluation, ablation and checkpoint plots."""
from plot_common import *
from matplotlib.ticker import FixedLocator, ScalarFormatter
from common import CONDITIONS, CONDITION

def expression():
    fig=fig_mm(190,151)
    chosen=("Top2All","Ridge","kNN1","SameConditionMean")
    for j,(letter,metric,ylabel) in enumerate((("A","pearson","Median gene-wise Pearson r"),("B","mae","Median gene-wise MAE (log1p)"))):
        x=.111+.50*j
        heading(fig,x-.054,.970,letter,None)
        ax=add(fig,x,.595,.355,.295)
        data=panel("S4",letter)
        for i,m in enumerate(chosen):
            rr=sorted((r for r in data if r["method"]==m),key=lambda r:int(r["bin"]))
            assert len(rr)==4
            ys=[float(r["value"]) for r in rr]
            ax.plot(range(4),ys,color=COLORS[m],ls=("-", "--", "-.", ":")[i],lw=1)
            mark(ax,range(4),ys,m,25)
        ax.set(xticks=range(4),xticklabels=["Q1","Q2","Q3","Q4"],ylabel=ylabel,
               xlabel="Mean expression (low to high)")
        if metric=="pearson":
            ax.set_ylim(0,1.02)
        else:
            ax.set_ylim(0,None)
        axis_grid(ax,"y")
    fig.legend(handles=[handle(m) for m in chosen],bbox_to_anchor=(.52,.50),loc="center",ncol=4,frameon=False)
    heading(fig,.042,.44,"C",None)
    ax=add(fig,.111,.12,.855,.247)
    data=panel("S4","C")
    sets=("nominal","tokenizable")
    for j,(scope,marker,color) in enumerate((("False","o",BLUE),("True","s",RIDGE))):
        rs=[next(r for r in data if r["representation"]==rset and r["within_condition"]==scope) for rset in sets]
        ax.scatter([-.09+.18*j,.91+.18*j],[float(r["median_jaccard"]) for r in rs],marker=marker,edgecolor=color,
                   facecolors="white" if j==0 else color,s=32,lw=1.05,label="Within condition" if j else "Between conditions",zorder=3)
    ax.set(xlim=(-.36,1.36),ylim=(0,1.04),xticks=[0,1],xticklabels=["Nominal","Retained tokens"],yticks=[0,.25,.5,.75,1],
           ylabel="Median pairwise Jaccard")
    ax.legend(loc="lower center",frameon=False,ncol=2,handletextpad=.35,columnspacing=.85)
    axis_grid(ax,"y")
    save(fig,"S4")

def ablations():
    fig=fig_mm(190,210)
    heading(fig,.035,.98,"A",None)
    seed=panel("S5","A_seed")
    for j,(metric,title) in enumerate((("pearson","Gene-wise Pearson r"),("mae","MAE (log1p)"))):
        ax=add(fig,.111+.50*j,.690,.355,.215)
        data=[r for r in seed if r["metric"]==metric]
        for r in data:
            x=0 if r["design"]=="OOF" else 1
            bump=(int(r["seed"])-43)*.056 if x==0 else 0
            ax.scatter([x-.14+bump],[float(r["first_median"])],marker="s",s=22,color=RIDGE,zorder=3)
            ax.scatter([x+.14+bump],[float(r["second_median"])],marker="o",s=22,edgecolor=BLUE,facecolor="none",zorder=3)
        ax.set(xlim=(-.43,1.43),xticks=[0,1],xticklabels=["OOF","LOCO"],ylabel=title)
        if metric=="pearson":
            ax.set(ylim=(-1,1),yticks=[-1,-.5,0,.5,1])
            ax.axhline(0,color=GRAY,ls="--",lw=.65)
        else:
            ax.set_ylim(0,None)
        axis_grid(ax,"y")
    fig.legend(handles=[Line2D([],[],marker="s",color=RIDGE,lw=0,label="Random encoder",markersize=5),
                        Line2D([],[],marker="o",color=BLUE,lw=0,fillstyle="none",label="Pretrained",markersize=5)],
               loc="center",bbox_to_anchor=(.53,.610),ncol=2,frameon=False)
    groups={letter:panel("S5",letter) for letter in "BCD"}
    shared={}
    for metric in ("pearson","mae"):
        all_effects=[r for data in groups.values() for r in data if r["metric"]==metric]
        lo=min(0,min(float(r["bootstrap_ci_low"]) for r in all_effects))
        hi=max(0,max(float(r["bootstrap_ci_high"]) for r in all_effects))
        span=hi-lo
        shared[metric]=(lo-.06*span,hi+.06*span)
    for j,(letter,title) in enumerate((("B","Dropout off"),("C","Partial fine-tuning"),("D","Median-based ordering"))):
        x=.042+.327*j
        heading(fig,x,.550,letter,title)
        data=groups[letter]
        assert {r["seeds"] for r in data}=={"42"}
        for k,(metric,label) in enumerate((("pearson","Pearson gain"),("mae","MAE reduction (log1p)"))):
            ax=add(fig,x+.062,.352-.247*k,.226,.150)
            for i,design in enumerate(("OOF","LOCO")):
                r=next(r for r in data if r["design"]==design and r["metric"]==metric)
                error(ax,i,*[float(r[f]) for f in ("median_paired_delta","bootstrap_ci_low","bootstrap_ci_high")],
                      color=BLUE if i==0 else RIDGE,marker="o" if i==0 else "D",orientation="horizontal")
            ax.axvline(0,color=GRAY,lw=.7,ls="--")
            ax.set(xlabel=label,yticks=[0,1],yticklabels=["OOF","LOCO"],ylim=(1.5,-.5),xlim=shared[metric])
            axis_grid(ax)
    save(fig,"S5")

def checkpoint():
    fig=fig_mm(190,181)
    datasets={letter:panel("S6",letter) for letter in ("A","B")}
    all_rows=datasets["A"]+datasets["B"]
    positive=[float(r[k]) for r in all_rows for k in ("inner_training_loss","inner_validation_loss","historical_training_loss")]
    assert min(positive)>0
    low=min(.8,min(positive)*.9)
    high=max(45,max(positive)*1.1)
    heading(fig,.036,.977,"A","OOF")
    heading(fig,.036,.658,"B","LOCO")
    grid = {"A": [], "B": []}
    for letter in ("A","B"):
        data=datasets[letter]
        folds=["1","2","3"] if letter=="A" else list(CONDITIONS)
        for i,fold in enumerate(folds):
            record=sorted((r for r in data if r["fold"]==fold),key=lambda r:int(r["epoch"]))
            assert len(record)==30,fold
            cols=3 if letter=="A" else 4
            x=.087+(.303 if letter=="A" else .225)*(i%cols)
            y=.714 if letter=="A" else .392-.231*(i//cols)
            ax=add(fig,x,y,.237 if letter=="A" else .187,.155)
            grid[letter].append(ax)
            epoch=[int(r["epoch"]) for r in record]
            for mode,color,style in (("historical_training_loss","#38404A",(0,(1.2,1.25))),("inner_training_loss",BLUE,"-"),
                                     ("inner_validation_loss",ORANGE,"--")):
                ax.plot(epoch,[float(r[mode]) for r in record],color=color,ls=style,lw=1.55 if mode=="historical_training_loss" else 1.15,
                        zorder=3 if mode=="historical_training_loss" else 2)
            best=int(record[0]["best_epoch"])
            last=int(record[0]["last_epoch"])
            ax.axvline(last,color=GRAY,ls=":",lw=.7)
            ax.scatter(best,float(record[best-1]["inner_validation_loss"]),marker="D",s=14,color=RIDGE,zorder=3,clip_on=False)
            ax.set(yscale="log",ylim=(low,high),xlim=(0,31.6),xticks=[1,10,20,30],
                   title=(f"Replicate {fold}" if letter=="A" else CONDITION[fold])+f" | {best}/{last}")
            ax.yaxis.set_major_locator(FixedLocator([1,3,10,30]))
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.tick_params(which="minor",length=0)
            if i%cols:
                ax.tick_params(axis="y",labelleft=False)
            axis_grid(ax,"y")
    # Center a shared label over each plotting grid, excluding titles and ticks.
    for axes in grid.values():
        anchor = axes[0]
        lower = min(ax.get_position().y0 for ax in axes)
        upper = max(ax.get_position().y1 for ax in axes)
        center = (lower + upper) / 2
        pos = anchor.get_position()
        x = (.023 - pos.x0) / pos.width
        y = (center - pos.y0) / pos.height
        anchor.text(x, y, "Reconstruction loss (log axis)", transform=anchor.transAxes,
                    fontsize=9.2, rotation=90, rotation_mode="anchor",
                    va="center", ha="center", clip_on=False)
    fig.text(.52,.099,"Epoch",fontsize=9.2,ha="center")
    fig.legend(handles=[
        Line2D([],[],color=BLUE,lw=1.1,label="Inner training"),
        Line2D([],[],color=ORANGE,lw=1.1,ls="--",label="Inner validation"),
        Line2D([],[],color="#38404A",lw=1.55,ls=(0,(1.2,1.25)),label="Canonical training only"),
        Line2D([],[],color=RIDGE,marker="D",ms=4,lw=0,label="Selected")],
        frameon=False,loc="center",bbox_to_anchor=(.52,.045),ncol=4,columnspacing=1,handletextpad=.35)
    save(fig,"S6")

if __name__=="__main__":
    expression()
    ablations()
