"""Replace only the approved panels in copied release-vector artwork."""
from io import BytesIO
import shutil

from pypdf import PdfReader, PdfWriter, Transformation
from common import RELEASE, FIG, TABLE, OUT, sha, write
from plot_common import *

def historical_path(figure):
    return RELEASE/f"figures/Figure{figure}.pdf"

def panel_2d(w,h):
    fig=plt.figure(figsize=(w/72,h/72))
    fig.text(.044,.976,"D",fontweight="bold",fontsize=11.5,va="top")
    ax=add(fig,.16,.255,.362,.525)
    detail=add(fig,.647,.255,.313,.525)
    s8=TABLE/"Table_S8/Figure_2D_exact_coordinates.csv"
    points=read(s8)
    assert points==panel("2","D") and len(points)==6
    coordinates=[]
    def draw_point(site,xy,method):
        if method=="Top2All":
            return site.scatter(*xy,marker="o",c=BLUE,s=11.5,linewidths=0,clip_on=False,zorder=3)
        if method=="kNN1":
            # The kNN1 square surrounds the nearly coincident kNN3 triangle
            # on the full axis while retaining the original marker color.
            return site.scatter(*xy,marker="s",facecolors="none",edgecolors=COLORS[method],
                                s=33,linewidths=1,clip_on=False,zorder=4)
        return mark(site,*xy,method,11.5,clip_on=False)
    for r in points:
        raw=r["method"]
        method="Top2All" if raw.startswith("seed") else "kNN"+raw[-1]
        xy=(float(r["samplewise_pearson"]),float(r["genewise_pearson"]))
        coordinates.append(xy)
        main=draw_point(ax,xy,method)
        zoom=draw_point(detail,xy,method)
        assert (main.get_paths()[0].vertices==zoom.get_paths()[0].vertices).all()
        assert (main.get_facecolors()==zoom.get_facecolors()).all()
        assert (main.get_edgecolors()==zoom.get_edgecolors()).all()
        assert not main.get_clip_on() and not zoom.get_clip_on()
    axes=[ax,detail]
    assert all(len(a.collections)==6 for a in axes)
    for site in axes:
        assert [tuple(c.get_offsets()[0]) for c in site.collections]==coordinates
        site.set(ylim=(.74,.922),yticks=[.75,.80,.85,.90])
        site.tick_params(length=2.3,pad=1.7,labelsize=8)
        axis_grid(site,"y")
    ax.set(xlim=(0,1),xticks=[0,.5,1],xticklabels=["0","0.5","1"],ylabel="Gene-wise Pearson r")
    ax.set_title("Full x-axis",fontsize=8.4)
    detail.set(xlim=(.99472,.99675),xticks=[.995,.996],xticklabels=["0.995","0.996"])
    detail.set_title("Zoomed x-axis",fontsize=8.4)
    for spine in detail.spines.values():
        spine.set_visible(True)
        spine.set_color(GRAY)
    fig.text(.55,.117,"Sample-wise Pearson r",fontsize=9.2,ha="center")
    knn1=handle("kNN1")
    knn1.set_markerfacecolor("none")
    fig.legend(handles=[handle("Top2All"),knn1,handle("kNN3"),handle("kNN5")],
        loc="lower center",bbox_to_anchor=(.55,-.002),ncol=4,frameon=False,columnspacing=.75,handletextpad=.3)
    return fig

def panel_3c(w,h):
    fig=plt.figure(figsize=(w/72,h/72))
    fig.text(.045,.993,"C",fontweight="bold",fontsize=11.5,va="top")
    ax=add(fig,.17,.25,.77,.56)
    data=panel("3","C")
    ks=[int(r["k"]) for r in data]
    ceilings=[float(r["ceiling"]) for r in data]
    obs=[float(r["legacy_observed_fraction"]) for r in data]
    ax.plot(ks,obs,marker="o",ms=3.6,color=INK,lw=.95,zorder=3)
    ax.axhline(.125,ls="--",color=GRAY,lw=.8,zorder=1)
    for k,value in zip(ks,ceilings):
        ax.plot([k-.20,k+.20],[value,value],color=BLUE,linestyle=":",lw=1.4,zorder=2)
        ax.scatter(k,value,marker="D",facecolors="none",edgecolors=BLUE,s=44,lw=1.05,zorder=4)
        offset={1:(4,3),3:(3,5),5:(-5,5)}[k]
        ax.annotate(f"{value:.3f}",(k,value),xytext=offset,textcoords="offset points",
                    color=BLUE,fontsize=8,ha="right" if k==5 else "left")
    ax.annotate("0.653 observed", (3,obs[1]),xytext=(-4,-17),textcoords="offset points",
                color=INK,fontsize=8,ha="center",arrowprops=dict(arrowstyle="-",color=INK,lw=.65,shrinkA=1,shrinkB=4))
    ax.set(xlim=(.55,5.45),ylim=(0,1.11),xticks=ks,yticks=[0,.5,1.0],xlabel="Number of neighbors, k",ylabel="Match fraction")
    ax.tick_params(length=2.3,pad=2)
    ax.text(5.36,.135,"Chance 0.125",va="bottom",ha="right",fontsize=8,color=GRAY)
    ax.legend(handles=[Line2D([],[],marker="o",ms=4,color=INK,lw=1,label="Observed"),
        Line2D([],[],marker="D",fillstyle="none",color=BLUE,lw=1,ls=":",label="Ceiling")],
        loc="upper right",bbox_to_anchor=(1,.99),frameon=False,ncol=2,handletextpad=.32,columnspacing=.6,borderpad=.15)
    return fig

def panel_5a(w,h):
    fig=plt.figure(figsize=(w/72,h/72))
    fig.text(.052,.967,"A",fontsize=11.5,fontweight="bold",va="top")
    data=panel("5","A")
    for j,(name,title,limit,ticks) in enumerate((
        ("slope","(i) Shift slope",(0,.20),[0,.1,.2]),
        ("pred_true_sd_ratio","(ii) Pred./meas. SD",(0,.55),[0,.25,.5]),
    )):
        ax=add(fig,.15+.43*j,.30,.34,.45)
        rr=[r for r in data if r["metric"]==name]
        assert len(rr)==3
        for k,r in enumerate(rr):
            ax.scatter(k,float(r["median_over_eight_conditions"]),c=SEED_COLORS[k],s=25,
                       marker=("o","s","^")[k],zorder=3)
        ax.set(title=title,xlim=(-.45,2.45),ylim=limit,xticks=[0,1,2],xticklabels=["42","43","44"],yticks=ticks)
        ax.tick_params(length=2.3,pad=2)
        axis_grid(ax,"y")
    fig.text(.52,.115,"Reconstruction seed",fontsize=9.2,ha="center")
    return fig

# Boundaries are frozen to the three released vector streams, with hashes verified
# before removal. The spans are top-level panel drawing groups in that stream.
PATCHES={
    "2":("b705258d680cfe0717680576cf839ddcf3709745894a47e1de143a60dfc8222c",1163,1491),
    "3":("ccd0d06b4f9856864088522e3cf6d45bc3065018bf1a4e853fb29cba707de0fd",1360,1602),
    "5":("4343ee25c8d54139887bd3ffae304aa8f20d4f9141bb4e56b3b1e785e3648cc2",14,334),
}

def depth_at(operations):
    return sum((op==b"q")-(op==b"Q") for _,op in operations)

def remove_panel(page,number):
    expected,left,right=PATCHES[number]
    assert sha(historical_path(number))==expected
    content=page.get_contents()
    ops=content.operations
    lead,discarded,tail=ops[:left],ops[left:right],ops[right:]
    assert discarded and depth_at(ops)==0
    # Preserve the live graphics stack when an axis bracket is cut and the
    # following original drawing group resets the relevant graphics parameters.
    balance=depth_at(lead)+depth_at(tail)
    boundary=[([],b"q")]*(-balance) if balance<0 else [([],b"Q")]*balance
    kept=lead+boundary+tail
    assert depth_at(kept)==0
    content.operations=kept
    page.replace_contents(content)
    xobjects=page["/Resources"].get("/XObject")
    if xobjects:
        names={oper[0] for oper,op in kept if op==b"Do"}
        resource=xobjects.get_object()
        for name in set(resource)-names:
            del resource[name]
    return dict(figure=number,original_sha256=expected,removed_operations=len(discarded),
                removed_text_show_operations=sum(op in (b"Tj",b"TJ",b"'",b'"') for _,op in discarded),
                retained_operations=len(kept),method="Remove complete original panel operations before merging replacement")

def assemble(number,painter,replace_bottom,patch_depth):
    clean=PdfWriter()
    original=clean.add_page(PdfReader(historical_path(number)).pages[0])
    w,h=map(float,(original.mediabox.width,original.mediabox.height))
    receipt=remove_panel(original,number)
    raw=BytesIO()
    fig=painter(w,patch_depth)
    fig.savefig(raw,format="pdf",metadata={"Title":f"Figure {number} revised panel"})
    plt.close(fig)
    raw.seek(0)
    replacement=PdfReader(raw).pages[0]
    writer=PdfWriter()
    page=writer.add_blank_page(width=w,height=h)
    page.merge_page(original)
    page.merge_transformed_page(replacement,Transformation().translate(0,0 if replace_bottom else h-patch_depth))
    writer.add_metadata({"/Title":f"Top2All Figure {number}"})
    with (FIG/f"Figure_{number}.pdf").open("wb") as stream:
        writer.write(stream)
    return receipt

if __name__=="__main__":
    assemble("2",panel_2d,True,150)
    assemble("3",panel_3c,True,124)
    assemble("5",panel_5a,False,130)
