"""Aggregate plots only. Keep simulation and retrospective plots distinct."""
import hashlib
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


def canvas(title, subtitle, report):
    fig = plt.figure(figsize=(12, 6.6), facecolor="white")
    fig.text(.06, .932, "PomeTrace    /    C2     气象关联方法验证", size=11, color=TEAL, weight="bold")
    fig.text(.955, .932, "模拟阶段   ·   仅供程序验证", ha="right", size=11, color=RED, weight="bold")
    fig.text(.06, .847, title, size=23, weight="bold", color=INK)
    fig.text(.06, .792, subtitle, size=11, color=GRAY)
    if not report["simulated"]:
        fig.texts[0].set_text("PomeTrace    /    任务二     气象关联分析")
        fig.texts[1].set_text("首轮审定样本   ·   事后分析")
        fig.texts[3].set_text(subtitle.replace("模拟阶段", "审定阶段"))
    return fig


def save(fig, out, name, note):
    fig.text(.06, .046, note, color=GRAY, size=10)
    fig.savefig(out/(name+".svg"), metadata={"Date": None})
    svg = out / (name+".svg")
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines)+"\n", encoding="utf-8", newline="\n")
    fig.savefig(out/(name+".png"), dpi=125)
    plt.close(fig)


def stages(report, out):
    d = report["description"]
    weeks = d["weekly"]
    fig = canvas("阶段占比与相邻周转移", "横轴为采集周次。加重率以连续两周均有模拟阶段的果实为分母，首周无前值。", report)
    t = np.arange(1, 15)
    ax = fig.add_axes([.08,.43,.48,.27])
    ax.set_title("每周阶段占比", loc="left")
    base = np.zeros(14)
    for j, color in enumerate([TEAL,GOLD,RED]):
        frac = np.array([v["shares"][j] for v in weeks], dtype=float)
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
    ax.pcolormesh(np.arange(4)-.5, np.arange(4)-.5, mat, vmin=0, vmax=.65 if report['simulated'] else 1,
                  cmap=LinearSegmentedColormap.from_list("green", ["#f2f8f6", TEAL]))
    ax.invert_yaxis()
    ax.set_aspect("equal")
    labels = [f"{k}\nn={sum(row)}" for k,row in zip(NAMES,d["transitions"])]
    ax.set(xticks=range(3), xticklabels=NAMES, yticks=range(3), yticklabels=labels)
    for i,j in np.ndindex(mat.shape):
        value = mat[i,j]
        text = "NA" if np.isnan(value) else f"{value:.1%}\n{d['transitions'][i][j]} 对"
        ax.text(j,i,text,ha="center",va="center",size=12,
                color="white" if value>(.37 if report['simulated'] else .56) else INK)
    save(fig,out,"stages","首轮 20 颗试标果，280 条审定阶段，260 对相邻记录。格内为转移比例及配对数。" if not report["simulated"] else f"首轮 20 颗试标果  /  刻意遮去 {report['masked']} 个模拟阶段  /  有效相邻记录 {report['n_pairs']} 对。格内为转移比例及配对数。")


def effects(report, out):
    models = report["models"]
    fig = canvas("同期与滞后一周的气象系数", "每次只加入一个气象因子。点为后验中位数，横线为 95% 等尾可信区间，虚线表示零。", report)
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
    save(fig,out,"effects","各模型控制周次、上周阶段和树及果实随机截距。区间反映统计关联，不能解释为因果。" if not report["simulated"] else "阶段模拟器未加入天气项。图中区间只用于检验代码，不能推断实际病害风险。")


def sensitivity(report, out):
    models = report["models"]
    fig = canvas("删去一周后，哪些系数还能估计？",
                 "点为后验中位数，线为 95% 可信区间。按全部配对的对应分量标准差统一换算，每行共用纵轴范围。", report)
    fig.set_size_inches(12, 10.5)
    fig.text(.34, .741, "周间变化", color=TEAL, weight="bold", ha="center", size=14)
    fig.text(.755, .741, "周内偏差", color=RED, weight="bold", ha="center", size=14)
    for row, (factor, label) in enumerate(zip(FIELDS, ["气温", "相对湿度", "降水率", "太阳辐射"])):
        names = [f"{factor}_5", f"{factor}_complete"] + [
            f"{factor}_omit_{i:02}" for i in range(1, 15)]
        y = .592 - .158*row
        fig.text(.046, y+.05, label, fontsize=12, weight="bold", color=INK)
        left = None
        for j, (term, color) in enumerate([("between", TEAL), ("within", RED)]):
            ax = fig.add_axes([.15+j*.418, y, .38, .124], sharey=left)
            if not j:
                left = ax
            reference_sd = models[names[0]]["design"]["sd"][term]
            for i, name in enumerate(names):
                if name in report["unavailable"]:
                    ax.axvspan(i-.45, i+.45, color="#f7ead4")
                    ax.text(i, .47, "NA", transform=ax.get_xaxis_transform(),
                            color="#7b4d16", ha="center", fontsize=8, weight="bold")
                    continue
                m = models[name]
                scale = reference_sd / m["design"]["sd"][term]
                lo, mid, hi = np.array(m["intervals"][term])*scale
                c = INK if i < 2 else color
                ax.plot([i, i], [lo, hi], lw=1.7, color=c, alpha=.76)
                ax.scatter(i, mid, s=25, color=c, zorder=4)
            ax.axhline(0, lw=.8, ls="--", color=GRAY, zorder=0)
            ax.axvline(1.5, lw=1, color=FAINT)
            ax.set(xticks=range(16), xticklabels=["全","整"]+list(map(str,range(1,15))),
                   xlim=(-.75, 15.75))
            ax.tick_params(labelsize=9)
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4, symmetric=True))
    save(fig, out, "sensitivity",
         "全 = 全部配对，整 = 14 周完整序列，1–14 = 移除的周次。NA 表示周间项不再变化，无法估计完整的分解模型。")


def render(out, *, reviewed=False):
    summary = (out/"summary.json").read_bytes()
    report = json.loads(summary)
    if report.get("simulated") is not (not reviewed):
        raise ValueError("输入类型与绘图用途不符")
    if "unavailable" not in report or "failed" not in report:
        raise ValueError("旧版记录不含四因子敏感性分析，请用新目录重新运行")
    if report["failed"] or not all(m["diagnostic"]["passed"] for m in report["models"].values()):
        raise ValueError("含未通过采样诊断的拟合，停止出图")
    for spec in (3, 4, 5):
        with np.load(out/f"temp_{spec}.npz") as archive:
            model = report["models"][f"temp_{spec}"]
            for key, interval in model["intervals"].items():
                z = archive[key]
                if (z.size != model["draws"] * report["chains"]
                        or not np.allclose(np.quantile(z, [.025, .5, .975]),
                                           interval, rtol=1e-10, atol=1e-12)):
                    raise ValueError("后验样本与运行记录不匹配")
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
    if reviewed:
        # Bind the actual PNGs consumed by task2, rather than inferring their
        # origin from an SVG with a similar name.
        pins = {"summary.json": hashlib.sha256(summary).hexdigest()}
        for name in ("stages", "effects", "sensitivity"):
            for ext in ("png", "svg"):
                file = out / f"{name}.{ext}"
                pins[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        (out/"figures.json").write_text(json.dumps(pins, indent=2), encoding="utf8")
