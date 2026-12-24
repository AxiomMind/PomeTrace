"""Six exposure designs by four factors. Plot matched summaries with explicit provenance."""
import numpy as np

from .data import FIELDS
from .plots import mpl, plt, TEAL, INK, GRAY, RED, FAINT

FACTORS = dict(temp="气温",rh="相对湿度",precip_rate="降水率",solar_rad="太阳辐射")
PANELS = (("now",None,"同期"),("parts","between","同期周间中位数"),("parts","within","同期周内偏差"),
          ("lag",None,"滞后一周"),("lagparts","between","上周周间中位数"),
          ("lagparts","within","上周周内偏差"))


def index(rows):
    wanted = {(f,mode,term or f+("_lag" if mode=="lag" else ""))
              for mode,term,_ in PANELS for f in FIELDS}
    actual = {(r["factor"],r["mode"],r["term"]):r for r in rows}
    if len(actual)!=len(rows) or set(actual)!=wanted:
        raise ValueError("Missing or duplicate coefficient")
    for r in rows:
        if r.get("reason"):
            continue
        for kind in ("pilot","extension_on_pilot_sd"):
            a,b,c = r[kind]
            if not np.isfinite([a,b,c]).all() or not a<=b<=c:
                raise ValueError("Bad coefficient or interval")
    return actual


def plot(rows,out,*,simulated):
    if type(simulated) is not bool:
        raise ValueError("Must identify simulated or reviewed output")
    records = index(rows)
    extent = max([.1]+[abs(x) for r in rows if not r.get("reason")
                       for k in ("pilot","extension_on_pilot_sd") for x in r[k]])
    lim = np.ceil(11*extent)/10
    with mpl.rc_context({"font.family":"sans-serif",
            "font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","SimHei","DejaVu Sans"],
            "font.size":11,"text.color":INK,"axes.labelcolor":GRAY,"axes.edgecolor":FAINT,
            "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False,
            "xtick.color":GRAY,"ytick.color":INK,"xtick.major.size":0,"ytick.major.size":0,
            "axes.unicode_minus":False,"svg.hashsalt":"C2-10"}):
        fig,axes = plt.subplots(2,3,figsize=(12,7.4))
        fig.subplots_adjust(left=.107,right=.967,bottom=.124,top=.805,wspace=.20,hspace=.42)
        fig.text(.043,.929,"同一观测期的气象关联比较",size=21,weight="bold")
        fig.text(.962,.935,"全部为模拟数据，仅核验流程" if simulated else "审定样本的事后分析",
                 ha="right",color=RED if simulated else GRAY,weight="bold")
        fig.text(.045,.867,"第 1 至 10 周，控制周次与上周阶段。点为后验中位数，线为 95% 可信区间。",color=GRAY)
        colors = (TEAL,"#a95326")
        labels = ("参考组","扩展组")
        for i,(mode,term,title) in enumerate(PANELS):
            ax = axes.flat[i]
            ax.axvline(0,ls="--",color=GRAY,lw=.9)
            for j,f in enumerate(FIELDS):
                y = 3-j
                ax.axhline(y,color=FAINT,lw=.7,zorder=0)
                row = records[f,mode,term or f+("_lag" if mode=="lag" else "")]
                if row.get("reason"):
                    ax.text(0,y,"NA",color=GRAY,ha="center",va="center",
                            bbox=dict(facecolor="white",edgecolor="none"))
                    continue
                for a,k in enumerate(("pilot","extension_on_pilot_sd")):
                    lo,mid,hi = row[k]
                    z = y+.14-.28*a
                    ax.plot([lo,hi],[z,z],lw=1.8,color=colors[a],solid_capstyle="round")
                    ax.plot(mid,z,marker=("o","s")[a],ms=6,color=colors[a],mec="white",mew=.7)
            ax.set(xlim=(-lim,lim),ylim=(-.47,3.55),yticks=range(4),
                   yticklabels=[FACTORS[f] for f in reversed(FIELDS)] if i%3==0 else [""]*4)
            ax.set_title(title,fontsize=13,fontweight="bold",loc="left",pad=7)
        lines = [plt.Line2D([],[],color=c,lw=1.8,marker=m) for c,m in zip(colors,("o","s"))]
        fig.legend(lines,labels,ncols=2,loc="center right",bbox_to_anchor=(.975,.878),frameon=False)
        fig.text(.044,.038,"横轴为每增加一个参考组标准差的累积对数优势变化。虚线表示零。NA 表示两组无法直接比较。",color=GRAY)
        name = "SIMULATED-comparison" if simulated else "comparison"
        for ext in ("svg","png"):
            fig.savefig(out/(name+"."+ext),dpi=180,metadata={"Date":None} if ext=="svg" else None)
        plt.close(fig)
