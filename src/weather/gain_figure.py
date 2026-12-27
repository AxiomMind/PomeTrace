"""Table 5 and its four paired contrasts, from verified in-memory aggregates only."""
import csv
import math
import re

from .gain import require

SELECTED = (
    ("weather","加入气象"),
    ("within_week","原始气象减同周置换"),
    ("weather_with_defects","缺陷分支下加入气象"),
    ("weather_by_defects","两种设置的气象增益之差"),
)


def select(result):
    simulated = result["simulation"]
    require(type(simulated) is bool and result["mode"]==("smoke" if simulated else "real"),
            "Inconsistent mode")
    if not simulated:
        require(all(re.fullmatch("[a-f0-9]{64}",result.get(k) or "") for k in
                    ("config_sha256","truth_sha256","predictions_sha256")),"Missing frozen run digests")
    rows = result["ablations"]
    index = {(r["week"],r["effect"]):r for r in rows}
    require(len(rows)==len(index)==48,"Incomplete ablations")
    columns = {}
    for week in range(11,15):
        group = [index[week,k] for k,_ in SELECTED]
        for row in group:
            require(row["week"]==row["horizon"]+10
                    and row["n"]+row["missing"]==result["n"]
                    and row["n"]==row["n0"]+row["n1"]+row["n2"]
                    and 0<=row["trees"]<=row["all_trees"]==result["trees"]
                    and all(row[k]==group[0][k] for k in ("n","trees","n0","n1","n2","valid","active_valid","state"))
                    and row["state"] in ("report_interval","missing_class","one_tree","low_valid_fraction")
                    and row["draws"]==5000,"Noncomparable cohorts or draw counts")
            if row["state"]=="report_interval":
                require(row["trees"]>=2 and row["valid"]>=4500 and row["active_valid"]>=4500
                        and all(type(row[k]) in (int,float) and math.isfinite(row[k])
                                for k in ("lo95","hi95","delta_macro_f1"))
                        and row["lo95"]<=row["hi95"],"Invalid paired interval")
        if group[3]["delta_macro_f1"] is not None:
            require(math.isclose(group[3]["delta_macro_f1"],
                                 group[2]["delta_macro_f1"]-group[0]["delta_macro_f1"],
                                 abs_tol=1e-12),"Wrong four-arm contrast")
        columns[week]=group
    return columns


def render(result,out):
    from .extra_plots import setup, plt, BLUE, GOLD, INK, MUTED, LIGHT
    from matplotlib.ticker import MaxNLocator
    setup()
    plt.rcParams["svg.hashsalt"]="task2-effect-table"
    data = select(result)
    mock = result["simulation"]
    stem = "SIMULATED-table5" if mock else "table5"
    with (out/(stem+".csv")).open("w",encoding="utf-8-sig",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["mode","week","n","trees","valid","active_valid","draws","state",
                    *(f"{k}_{field}" for k,_ in SELECTED for field in ("delta","lo95","hi95"))])
        for week,rows in data.items():
            r=rows[0]
            values=[result["mode"],week,r["n"],r["trees"],r["valid"],r["active_valid"],5000,r["state"]]
            for z in rows:
                values.append(z["delta_macro_f1"])
                values.extend([z["lo95"],z["hi95"]] if z["state"]=="report_interval" else [None,None])
            w.writerow(values)
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.6))
    fig.subplots_adjust(left=.16,right=.962,top=.79,bottom=.17,hspace=.53,wspace=.21)
    fig.text(.037,.921,"四周预测中的气象增益与配对消融",size=20,weight="bold")
    fig.text(.96,.924,"模拟数据，仅作流程核验" if mock else "锁定回测的聚合结果",
             size=12,ha="right",color=GOLD if mock else MUTED,weight="bold")
    fig.text(.04,.858,"横轴为宏平均 F1 差。圆点为配对差值，横线为按树重采样的 95% 置信区间。",color=MUTED)
    extent=max([.01]+[abs(r[k]) for values in data.values() for r in values
                      for k in ("lo95","hi95","delta_macro_f1") if r[k] is not None])
    for j,(ax,(_,title)) in enumerate(zip(axes.flat,SELECTED)):
        ax.set_title(title,loc="left",size=13,weight="bold",color=INK,pad=8)
        ax.axvline(0,ls="--",color=MUTED,lw=.9)
        ax.set(xlim=(-1.15*extent,1.15*extent),ylim=(-.5,3.5),yticks=range(4))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,symmetric=True))
        ax.set_yticklabels([f"第 {w} 周   {data[w][0]['n']} 果 / {data[w][0]['trees']} 树"
                            if j%2==0 else f"第 {w} 周" for w in (14,13,12,11)],size=10)
        for week,rows in data.items():
            r=rows[j]
            y=14-week
            ax.axhline(y,color=LIGHT,lw=.7,zorder=0)
            if r["state"]=="report_interval":
                ax.plot([r["lo95"],r["hi95"]],[y,y],color=BLUE,lw=2)
            if r["delta_macro_f1"] is None:
                ax.text(0,y,"NA",va="center",ha="center",color=MUTED,
                        bbox=dict(facecolor="white",edgecolor="none"))
            else:
                ax.plot(r["delta_macro_f1"],y,"o",color=BLUE if r["state"]=="report_interval" else GOLD,
                        mec="white",ms=8)
    fig.text(.04,.077,"每轮沿用同一组抽样权重。橙点仅报告点估计，NA 表示缺少真实类别。",color=MUTED,size=10)
    counts="      ".join(f"第 {week} 周 {r[0]['valid']:,} 次" for week,r in data.items())
    fig.text(.04,.033,"各周有效重采样次数（共 5,000 次）    "+counts,color=MUTED,size=10)
    for ext in ("png","svg"):
        fig.savefig(out/(stem+"."+ext),dpi=170,metadata={"Date":None} if ext=="svg" else None)
    plt.close(fig)
