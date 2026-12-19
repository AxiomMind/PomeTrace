"""Aggregate plots only. All labels are simulated."""
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.stats import gaussian_kde

from ..history import FIELDS

INK, TEAL, GOLD, RED, GRAY = "#172e43", "#06776f", "#d89021", "#b34449", "#587085"
FAINT = "#dfe7ec"
NAMES = ["健康期", "初发期", "发病期"]


def canvas(title, subtitle):
    fig = plt.figure(figsize=(12, 6.6), facecolor="white")
    fig.text(.06, .932, "PomeTrace    /    C2     气象关联方法验证", size=11, color=TEAL, weight="bold")
    fig.text(.955, .932, "模拟阶段   ·   仅供程序验证", ha="right", size=11, color=RED, weight="bold")
    fig.text(.06, .847, title, size=23, weight="bold", color=INK)
    fig.text(.06, .792, subtitle, size=11, color=GRAY)
    return fig


def save(fig, out, name, note):
    fig.text(.06, .046, note, color=GRAY, size=10)
    fig.savefig(out/(name+".svg"), metadata={"Date": None})
    fig.savefig(out/(name+".png"), dpi=125)
    plt.close(fig)


def stages(report, out):
    d = report["description"]
    weeks = d["weekly"]
    fig = canvas("阶段占比与相邻周转移", "横轴为采集周次。加重率以连续两周均有模拟阶段的果实为分母，首周无前值。")
    t = np.arange(1, 15)
    ax = fig.add_axes([.08,.43,.48,.27])
    ax.set_title("每周阶段占比", loc="left")
    base = np.zeros(14)
    for j, color in enumerate([TEAL,GOLD,RED]):
        frac = np.array([v["shares"][j] for v in weeks])
        ax.bar(t, frac, bottom=base, width=.8, color=color, label=NAMES[j])
        base += frac
    ax.set(xticks=t, xlim=(.35,14.65), yticks=[0,.5,1], ylim=(0,1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncols=3, loc="lower right", bbox_to_anchor=(1.02,1.01), frameon=False,
              borderaxespad=0, handlelength=1, columnspacing=1.3)
    ax = fig.add_axes([.08,.145,.48,.15])
    ax.set_title("加重率", loc="left")
    ax.plot(t,[w["rate"] for w in weeks], color=RED, marker='o', markersize=5, lw=2)
    ax.set(xticks=t, xlim=(.35,14.65), ylim=(0,1), yticks=[0,.5,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y",color=FAINT)
    mat = np.array(d["transition_prob"], dtype=float)
    ax = fig.add_axes([.665,.22,.29,.48])
    ax.set_title("上周 → 本周    /    按行归一化", loc="left", pad=16)
    ax.pcolormesh(np.arange(4)-.5, np.arange(4)-.5, mat, vmin=0, vmax=.65,
                  cmap=LinearSegmentedColormap.from_list("green", ["#f2f8f6", TEAL]))
    ax.invert_yaxis()
    ax.set_aspect("equal")
    labels = [f"{k}\nn={sum(row)}" for k,row in zip(NAMES,d["transitions"])]
    ax.set(xticks=range(3), xticklabels=NAMES, yticks=range(3), yticklabels=labels)
    for i,j in np.ndindex(mat.shape):
        value = mat[i,j]
        text = "NA" if np.isnan(value) else f"{value:.1%}\n{d['transitions'][i][j]} 对"
        ax.text(j,i,text,ha="center",va="center",size=12,
                color="white" if value>.37 else INK)
    save(fig,out,"stages",f"首轮 20 颗试标果  /  刻意遮去 {report['masked']} 个模拟阶段  /  有效相邻记录 {report['n_pairs']} 对。格内为转移比例及配对数。")


def effects(report, out):
    models = report["models"]
    fig = canvas("同期与滞后一周的气象系数", "每次只加入一个气象因子。点为后验中位数，横线为 95% 等尾可信区间，虚线表示零。")
    ax = fig.add_axes([.145,.205,.42,.475])
    labels = ["气温", "相对湿度", "降水率", "太阳辐射"]
    for j, f in enumerate(FIELDS):
        for i, (name, label, color) in enumerate([(f,"同期",TEAL),(f+"_lag","滞后一周",GOLD)]):
            m = models[f"{f}_{3+i}"]
            lo, mid, hi = m["intervals"][name]
            y = 3-j+(.13 if not i else -.13)
            ax.plot([lo,hi],[y,y],color=color,lw=2.5)
            ax.scatter(mid,y,color=color,s=55,edgecolors="white",zorder=4,label=label if not j else None)
    ax.axvline(0,ls="--",color=GRAY,lw=1)
    ax.set(yticks=range(4), yticklabels=labels[::-1], ylim=(-.5,3.5),
           xlabel="每升高 1 个标准差的累积对数优势变化")
    ax.legend(ncols=2,frameon=False,loc="lower left",bbox_to_anchor=(-.04,1.002))
    ax = fig.add_axes([.655,.205,.288,.475])
    ax.set_title("气温系数的后验密度", loc="left",pad=16)
    for name, spec, color in [("temp",3,TEAL),("temp_lag",4,GOLD)]:
        with np.load(out/f"temp_{spec}.npz") as archive:
            z = archive[name]
        grid = np.linspace(z.min(),z.max(),220)
        y = gaussian_kde(z)(grid)
        ax.fill_between(grid,y,color=color,alpha=.18)
        ax.plot(grid,y,lw=2,color=color)
    ax.axvline(0,ls="--",color=GRAY,lw=1)
    ax.set(yticks=[],xlabel="标准化系数")
    save(fig,out,"effects","阶段模拟器未加入天气项。图中区间只用于检验代码，不能推断实际病害风险。")


def sensitivity(report, out):
    models = report["models"]
    fig = canvas("去掉一周后，气温系数如何变化", "删去所有涉及该周的相邻记录，重新计算周中位数、周内偏差和标准差，再独立采样。")
    for j, (term, title, color) in enumerate([("between","周间变化",TEAL),("within","周内偏差",RED)]):
        ax = fig.add_axes([.09+j*.47,.21,.385,.455])
        ax.set_title(title+"    /    后验中位数与 95% 可信区间", loc="left",pad=15)
        names = ["temp_5","complete"] + [f"omit_{i:02}" for i in range(1,15)]
        for i,name in enumerate(names):
            m = models[name]
            lo, mid, hi = np.array(m["intervals"][term])/m["design"]["sd"][term]
            c = INK if i<2 else color
            ax.plot([i,i],[lo,hi],lw=2,color=c,alpha=.7)
            ax.scatter(i,mid,s=37,color=c,zorder=4)
        ax.axhline(0,lw=1,ls="--",color=GRAY)
        ax.axvline(1.5,lw=1,color=FAINT)
        ax.set(xticks=range(16),xticklabels=["全","整"]+list(map(str,range(1,15))),
               xlabel="移除的周次",ylabel="每升高 1 °C 的系数")
    save(fig,out,"sensitivity","全 = 全部可用配对，整 = 仅 14 周完整序列。各次拟合均换算回原始气温单位。")


def render(out):
    report = json.loads((out/"summary.json").read_text(encoding="utf-8"))
    if report.get("simulated") is not True:
        raise ValueError("仅支持 C2 模拟结果")
    with mpl.rc_context({"font.family":"sans-serif", "font.sans-serif":
                         ["Microsoft YaHei","Noto Sans CJK SC","SimHei","DejaVu Sans"],
                         "font.size":10, "text.color":INK,"axes.labelcolor":GRAY,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.edgecolor":FAINT,
                         "axes.titlesize":12, "axes.titleweight":"bold",
                         "xtick.color":GRAY,"ytick.color":GRAY, "xtick.major.size":0,
                         "ytick.major.size":0, "axes.labelpad":9,"svg.fonttype":"none",
                         "svg.hashsalt":"PomeTrace-C2","axes.unicode_minus":False}):
        for plot in (stages, effects, sensitivity):
            plot(report, out)
