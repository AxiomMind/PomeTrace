"""Print-friendly, aggregate-only figures for the approved retrospective report."""
from io import BytesIO
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np

from .supplement import FACTORS, effects, scaled

INK = "#153541"
BLUE = "#116e80"
GOLD = "#b55728"
LIGHT = "#e8f0f2"
MUTED = "#496371"


def setup():
    for path in (Path(os.environ.get("WINDIR","."))/"Fonts/msyh.ttc", Path("/System/Library/Fonts/PingFang.ttc")):
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(path)).get_name()
            break
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC","Source Han Sans CN","sans-serif"]
    plt.rcParams.update({"font.size":11,"axes.unicode_minus":False,"text.color":INK,
                         "axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":INK,
                         "axes.spines.left":False,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.bottom":False,"xtick.major.size":0,"ytick.major.size":0})


def save(fig):
    data = BytesIO()
    fig.savefig(data,format="png",dpi=165,facecolor="white",bbox_inches="tight",pad_inches=.24)
    plt.close(fig)
    return data.getvalue()


def title(fig,main,sub):
    fig.text(.035,.956,main,fontsize=19,weight="bold",va="top")
    fig.text(.035,.887,sub,fontsize=11,color=MUTED,va="top")


def dot(ax,i,vals,color,marker="o"):
    a,b,c = vals
    ax.plot([a,c],[i,i],color=color,lw=2.4,solid_capstyle="round")
    ax.plot(b,i,marker=marker,color=color,markersize=7,mec="white",mew=.8)


def forest(ax,labels):
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.5,-.5)
    ax.axvline(0,color=MUTED,lw=1.3,ls="--",zorder=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=LIGHT)
    for i in range(1,len(labels),2):
        ax.axhspan(i-.5,i+.5,color="#f5f8f9",zorder=-1)


def lag(full,short):
    fig,axes = plt.subplots(1,2,figsize=(13.8,6.6))
    fig.subplots_adjust(left=.119,right=.974,top=.69,bottom=.175,wspace=.31)
    title(fig,"上周天气与本周病害阶段","首轮审定样本    /    点为后验中位数，线为 95% 可信区间。虚线表示系数为零。")
    for j,ax in enumerate(axes):
        forest(ax,list(FACTORS.values()))
        ax.set_xlim(-.93,.84)
        ax.set_xticks(np.arange(-.8,.81,.2))
        ax.set_title(("缩短观测期","全期的周间与周内分解")[j],fontsize=14,weight="bold",pad=36)
        legends = ("完整 14 周","前 10 周") if not j else ("周间中位数","单果周内偏差")
        ax.legend([Line2D([],[],color=c,marker=m,lw=2) for c,m in [(BLUE,"o"),(GOLD,"D")]],
                  legends,loc="lower center",bbox_to_anchor=(.5,.993),ncol=2,frameon=False)
        for i,f in enumerate(FACTORS):
            if not j:
                ref = full[f+"/lag/0"]
                x = ref["intervals"][f+"_lag"]
                y = scaled(short[f+"/lag/0"],ref,f+"_lag")
            else:
                ref = full[f+"/lagparts/0"]["intervals"]
                x,y = ref["between"],ref["within"]
            dot(ax,i-.135,x,BLUE)
            dot(ax,i+.135,y,GOLD,"D")
        ax.set_xlabel("每增加一个全期标准差的累积对数优势变化",labelpad=8)
    fig.text(.035,.032,"10 棵树、20 颗果实。左图为同一批果实的两段重叠观测。右图将上周的两个分量同时纳入模型。",
             color=MUTED,fontsize=10)
    return save(fig)


def risks(full):
    fig,ax = plt.subplots(figsize=(12.4,7.25))
    fig.subplots_adjust(left=.23,right=.735,top=.768,bottom=.168)
    title(fig,"上周未达最高阶段的果实中，哪一组更常加重？",
          "首轮审定样本    /    按因子中位数分组。点为高组减低组的风险差，线为按树重采样的 95% 置信区间。")
    labels = [f"{title}    {when}" for title in FACTORS.values() for when in ("同期","滞后")]
    forest(ax,labels)
    ax.set_xlim(-28,28)
    ax.set_xticks([-25,-20,-15,-10,-5,0,5,10,15,20,25])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_:f"{n:g}"))
    ax.set_xlabel("风险差（百分点）",labelpad=8)
    for i,(f,mode) in enumerate((f,m) for f in FACTORS for m in ("now","lag")):
        v = full["risks"][f+"/"+mode]
        lo,hi = v["ci"]
        d = v["difference"]
        dot(ax,i,np.array([lo,d,hi])*100,BLUE if mode=="now" else GOLD,"o" if mode=="now" else "D")
        ax.text(1.035,i,f"{100*d:+.1f}    [{100*lo:+.1f}, {100*hi:+.1f}]",
                transform=ax.get_yaxis_transform(),va="center",fontsize=10.5)
        ax.text(1.38,i,str(v["n"]),transform=ax.get_yaxis_transform(),va="center",ha="right")
    for xpos,name in ((1.035,"差值及区间"),(1.38,"有效配对")):
        ax.text(xpos,1.03,name,transform=ax.transAxes,color=MUTED,ha="left" if xpos<1.1 else "right")
    fig.text(.035,.035,"等于中位数者归入低组。各组未调整周次与既往阶段，不能据此确定气象风险阈值。",
             color=MUTED,fontsize=10.5)
    return save(fig)


def deletions(fits):
    fig,ax = plt.subplots(figsize=(12.3,10.6))
    fig.subplots_adjust(left=.205,right=.9,top=.833,bottom=.11)
    fig.text(.035,.973,"逐周剔除后，关联方向是否保持？",va="top",fontsize=19,weight="bold")
    fig.text(.035,.925,"每列删去一周，并移除使用该周作为前值的配对。右侧为区间不含零次数 / 可估计次数。",
             va="top",color=MUTED)
    grid,labels = [],[]
    for f,title_cn in FACTORS.items():
        for mode,t,name in effects(f):
            labels.append(name)
            line = []
            for gap in range(1,15):
                m = fits[f"{f}/{mode}/{gap}"]
                if "reason" in m:
                    line.append(3)
                else:
                    a,_,b = m["intervals"][t]
                    line.append(0 if b<0 else 2 if a>0 else 1)
            grid.append(line)
    colors = [BLUE,LIGHT,GOLD,"#d8d3c9"]
    ax.imshow(grid,cmap=ListedColormap(colors),vmin=0,vmax=3,aspect="auto",interpolation="nearest")
    ax.set_yticks(range(24),labels,fontsize=10)
    ax.set_xticks(range(14),[f"第{i}周" for i in range(1,15)],fontsize=10)
    ax.xaxis.tick_top()
    ax.tick_params(pad=7)
    for i in range(15):
        ax.axvline(i-.5,color="white",lw=2)
    for i in range(25):
        ax.axhline(i-.5,color="white",lw=6 if i%6==0 else 2)
    for i,title_cn in enumerate(FACTORS.values()):
        ax.text(-.142,i*6+2.5,title_cn,transform=ax.get_yaxis_transform(),weight="bold",
                ha="right",va="center",fontsize=11.5)
    for i,line in enumerate(grid):
        ax.text(1.018,i,f"{line.count(0)+line.count(2)} / {14-line.count(3)}",
                transform=ax.get_yaxis_transform(),va="center",fontsize=10)
        for j,v in enumerate(line):
            if v!=1:
                ax.text(j,i,["−","","+","×"][v],color="white" if v!=3 else INK,
                        va="center",ha="center",weight="bold",fontsize=12)
    ax.legend([Patch(color=c) for c in colors],
              ["95% 可信区间低于零","覆盖零","高于零","缺少变异，无法估计"],
              loc="upper center",bbox_to_anchor=(.5,-.018),frameon=False,ncol=4)
    fig.text(.035,.025,"首轮审定样本。每行的多次分析共享大部分数据，色块数量仅描述结论对观测周的敏感程度。",
             color=MUTED,fontsize=10.5)
    return save(fig)


def render_figures(full,short):
    with matplotlib.rc_context():
        setup()
        return {"lag-comparison.png":lag(full["fits"],short["fits"]),
                "risk-difference.png":risks(full),"omit-weeks.png":deletions(full["fits"])}
