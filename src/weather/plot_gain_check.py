"""Aggregate simulation display. Refuse to relabel a formal result as a simulation."""
import argparse
from pathlib import Path

from matplotlib.lines import Line2D
from .extra_plots import setup, save, plt, BLUE, GOLD, INK, MUTED, LIGHT
from .gain import CONTRASTS, require
from .verify_gain import read, same


def rows_for(report):
    require(report.get("mode")=="smoke" and report.get("simulation") is True,
            "Only explicitly simulated audits may use this diagnostic figure")
    main = {(r["week"],r["model"],r["reference"]):r for r in report["contrasts"]}
    checks = {(r["week"],r["model"],r["reference"]):r for r in report["sensitivity"]}
    require(len(main)==len(report["contrasts"])==24 and len(checks)==len(report["sensitivity"])==12,
            "incomplete or duplicated contrasts")
    for week in range(11,15):
        for pair in CONTRASTS[:3]:
            p,q = main[week,*pair],checks[week,*pair]
            for key in ("n","trees","delta_macro_f1"):
                same(p[key],q[key])
            require(p["n"]+p["missing"]==report["n"] and p["trees"]<=report["trees"] and
                    p["draws"]==5000 and sum(p["support"])==p["n"] and
                    q["drop_valid"]==q["drop_positive"]+q["drop_zero"]+q["drop_negative"],
                    "incorrect effective denominators")
            if p["lo95"] is not None:
                require(p["hi95"]>=p["lo95"] and p["delta_macro_f1"] is not None,
                        "invalid paired interval")
    return main,checks


def make(report):
    main,checks = rows_for(report)
    weeks = list(range(11,15))
    primary = [main[w,*CONTRASTS[0]] for w in weeks]
    extra = [checks[w,*CONTRASTS[0]] for w in weeks]
    color = [BLUE,GOLD,"#74829b"]
    markers = ["o","D","s"]
    def val(x):
        return f"{x:+.3f}" if x is not None else "NA"
    def legend(ax,items):
        handles = [Line2D([],[],color=c,marker=m,lw=0,markersize=7)
                   for m,c in zip(markers,color)]
        ax.legend(handles,items,ncol=3,frameon=False,handletextpad=.2,columnspacing=1,
                  loc="lower center",bbox_to_anchor=(.5,1.02),fontsize=10)
    with plt.rc_context():
        setup()
        fig,(left,right) = plt.subplots(1,2,figsize=(14,8.65))
        fig.subplots_adjust(left=.124,right=.96,top=.713,bottom=.337,wspace=.235)
        fig.text(.048,.942,"气象配对流程核验",fontsize=22,weight="bold",color=INK)
        fig.text(.954,.947,"模拟数据    /    不用于判断真实预测增益",color="#974125",fontsize=13,
                 weight="bold",ha="right")
        fig.text(.048,.883,f"第 10 周末预测    ·    五折留出，共 {report['n']} 个窗口、"
                 f"{report['trees']} 棵树    ·    三个种子先平均概率，再分类    ·    横轴为 Macro-F1 差值",
                 color=MUTED,fontsize=12)
        for ax in (left,right):
            for i in (1,3):
                ax.axhspan(i-.5,i+.5,color="#f3f7f9",zorder=-2)
            ax.axvline(0,color=MUTED,lw=1.1,ls="--",zorder=0)
            ax.grid(axis="x",color=LIGHT)
            ax.set_axisbelow(True)
            ax.set_ylim(3.5,-.5)
            ax.margins(x=.08)
            ax.locator_params(axis="x",nbins=5)
            ax.tick_params(axis="x",pad=9)
        left.set_title("三项对照与 95% 配对区间",pad=48,fontsize=15,weight="bold")
        right.set_title("气象增益对统计口径的敏感性",pad=48,fontsize=15,weight="bold")
        left.set_yticks(range(4),[f"第 {p['week']} 周\n{p['n']} 果 / {p['trees']} 树"
                                 for p in primary],fontsize=10)
        right.set_yticks(range(4),[f"第 {w} 周" for w in weeks],fontsize=10)
        legend(left,["气象 − 无气象","气象 − 打乱","打乱 − 无气象"])
        legend(right,["按果汇总","每树等权","四周均有记录"])
        for i,(p,e) in enumerate(zip(primary,extra)):
            for j,c in enumerate(CONTRASTS[:3]):
                r = main[p["week"],*c]
                y = i+(j-1)*.23
                if r["lo95"] is not None:
                    left.plot([r["lo95"],r["hi95"]],[y,y],color=color[j],lw=2.4,
                              solid_capstyle="round")
                if r["delta_macro_f1"] is not None:
                    left.plot(r["delta_macro_f1"],y,marker=markers[j],color=color[j],mec="white",ms=8)
            if e["drop_valid"]:
                right.plot([e["drop_min"],e["drop_max"]],[i,i],color="#97b3bf",lw=4,
                           marker="|",ms=12,mew=1.8)
            for j,key in enumerate(("delta_macro_f1","equal_tree_delta","common_delta")):
                if e[key] is not None:
                    right.plot(e[key],i+(j-1)*.2,marker=markers[j],color=color[j],mec="white",ms=9)
        table = fig.add_axes([.048,.104,.91,.143])
        table.axis("off")
        cols = ["预测周","按果汇总","每树等权","四周均有记录","逐树剔除范围","负 / 零 / 正","有效重采样"]
        pos = [.01,.158,.292,.435,.618,.797,.932]
        for x,txt in zip(pos,cols):
            table.text(x,.95,txt,ha="left" if x<.1 else "center",weight="bold",fontsize=10)
        for i,(p,e) in enumerate(zip(primary,extra)):
            row = [f"第 {p['week']} 周",val(p["delta_macro_f1"]),val(e["equal_tree_delta"]),
                   val(e["common_delta"]),f"{val(e['drop_min'])} 至 {val(e['drop_max'])}",
                   f"{e['drop_negative']} / {e['drop_zero']} / {e['drop_positive']}",
                   f"{p['valid']:,} / {p['draws']:,}"]
            for x,txt in zip(pos,row):
                table.text(x,.72-.218*i,txt,ha="left" if x<.1 else "center",fontsize=10.5)
        fig.text(.048,.043,"左图按树配对重采样 5,000 次。右图和表格比较加入气象与无气象，横线为逐树剔除范围。"
                 f"四周均有记录的果实共 {extra[0]['common_n']} 颗。负 / 零 / 正按可估计的删树次数统计。",
                 color=MUTED,fontsize=10)
        return save(fig)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("gain_json",type=Path)
    path = cli.parse_args().gain_json
    path.with_name("simulation-check.png").write_bytes(make(read(path)))
