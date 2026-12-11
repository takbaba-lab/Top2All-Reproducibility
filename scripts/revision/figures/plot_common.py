"""Shared publication typography and immutable display conventions."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import FIG, read, panel_file

FONT_ROOT=Path("/System/Library/Fonts/Supplemental")
for filename in ("Arial.ttf","Arial Bold.ttf"):
    font = Path(os.environ.get("TOP2ALL_ARIAL_DIR", str(FONT_ROOT))) / filename
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
FONT = "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "Liberation Sans" if any(f.name == "Liberation Sans" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family":FONT,"font.size":8.5,"pdf.fonttype":42,
    "mathtext.fontset":"custom","mathtext.rm":FONT,"mathtext.it":FONT+":italic","mathtext.bf":FONT+":bold",
    "axes.labelsize":9.2,"axes.titlesize":9.2,"axes.spines.top":False,"axes.spines.right":False,
    "axes.linewidth":0.65,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,
    "xtick.major.size":2.6,"ytick.major.size":2.6,"text.color":"#20262D",
    "axes.labelcolor":"#20262D","xtick.color":"#303841","ytick.color":"#303841",
    "figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white"})

INK="#20262D"
MUTED="#57636E"
BLUE="#0072B2"
GOLD="#E69F00"
ORANGE="#D55E00"
GREEN="#009E73"
RIDGE="#703C78"
GRAY="#646E77"
GRID="#D9E0E5"
PINK="#CC79A7"
TEXTS={
 "GlobalMean":"Global mean","SameConditionMean":"Same-condition mean*",
 "Top2All":"Top2All","Top2AllNoLabel":"Top2All (no label)","Ridge":"Ridge",
 "RidgeMatched":"RidgeMatched","MLP":"Compact MLP","kNN1":"kNN1","kNN3":"kNN3","kNN5":"kNN5",
 "S3_Top2All":"Top2All (S3)",
}
COLORS={"Top2All":BLUE,"Top2AllNoLabel":BLUE,"S3_Top2All":BLUE,"Ridge":RIDGE,"RidgeMatched":RIDGE,
        "MLP":"#395D63","kNN1":ORANGE,"kNN3":GOLD,"kNN5":PINK,"SameConditionMean":GREEN,"GlobalMean":GRAY}
MARKERS={"Top2All":"o","Top2AllNoLabel":"o","S3_Top2All":"o","Ridge":"D","RidgeMatched":"P",
         "MLP":"X","kNN1":"s","kNN3":"^","kNN5":"d","SameConditionMean":"v","GlobalMean":"x"}
OPEN={"Top2AllNoLabel","RidgeMatched","S3_Top2All"}
SEED_COLORS=(BLUE,ORANGE,GREEN)

def fig_mm(width,height):
    return plt.figure(figsize=(width/25.4,height/25.4),facecolor="white")

def add(fig,x,y,w,h):
    return fig.add_axes((x,y,w,h))

def heading(fig,x,y,letter,title):
    fig.text(x,y,letter,fontsize=11.5,fontweight="bold",va="top")
    if title:
        fig.text(x+0.034,y-0.003,title,fontsize=9.5,fontweight="bold",va="top")

def axis_grid(ax,axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color=GRID,lw=.6)

def mark(ax,x,y,method,size=36,**kwargs):
    text=MARKERS[method]
    color=COLORS[method]
    if text=="x":
        return ax.scatter(x,y,marker=text,s=size,color=color,linewidths=1.15,zorder=3,**kwargs)
    return ax.scatter(x,y,marker=text,s=size,edgecolors=color,facecolors="white" if method in OPEN else color,
                      linewidths=1.12,zorder=3,**kwargs)

def handle(method,label=None):
    return Line2D([],[],label=label or TEXTS[method],marker=MARKERS[method],color=COLORS[method],lw=0,
                  markersize=5.2,markerfacecolor="white" if method in OPEN else COLORS[method],markeredgewidth=1.05)

def panel(figure,letter):
    return read(panel_file(figure,letter))

def save(fig,figure):
    FIG.mkdir(exist_ok=True)
    path=FIG/f"Figure_{figure}.pdf"
    fig.savefig(path,format="pdf",metadata={"Title":f"Top2All Figure {figure}","Creator":"Top2All reproducible vector plotting"})
    plt.close(fig)
    return path

def error(ax,x,c,lo,hi,color=RIDGE,marker="D",orientation="vertical"):
    if orientation=="vertical":
        ax.errorbar(x,c,yerr=[[c-lo],[hi-c]],fmt=marker,color=color,ms=4.7,capsize=2.7,lw=1.15,zorder=4)
    else:
        ax.errorbar(c,x,xerr=[[c-lo],[hi-c]],fmt=marker,color=color,ms=4.7,capsize=2.7,lw=1.15,zorder=4)
