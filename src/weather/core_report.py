"""Table 5 for verified outer predictions. No individual records are exported."""
import csv

from .gain import CORE, CORE_PAIRS, require


def rows(result):
    first = result["scope"] == "first_outer"
    require(result["scope"] in ("first_outer", "five_outer")
            and result["suite"] == "core" and set(result["scores"]) == set(CORE)
            and result["mode"] in ("real", "smoke")
            and result["simulation"] is (result["mode"] == "smoke"),
            "expected a verified four-arm outer run")
    require([f["fold"] for f in result["folds"]] == ([1] if first else [1, 2, 3, 4, 5])
            and result["d_paired_verified"] == (0 if first else 12),
            "unverified outer scope")
    pairs = {(r["horizon"], r["model"], r["reference"]): r for r in result["contrasts"]}
    require(len(pairs) == len(result["contrasts"]) == 12, "missing or repeated paired contrast")
    output = []
    for h in range(1, 5):
        a, b, c = [pairs[(h, *pair)] for pair in CORE_PAIRS]
        points = [result["scores"][name][h-1] for name in CORE]
        require(all(x["n"] == a["n"] and x["support"] == a["support"] and x["horizon"] == h
                    for x in [*points, b, c]), "different support across models")
        n0, n1, n2 = a["support"]
        if not a["n"]:
            state = "no_labels"
        elif not min(a["support"]):
            state = "missing_class"
        elif first:
            state = "first_descriptive"
        elif a["trees"] < 2:
            state = "one_tree"
        elif not a["stable_interval"]:
            state = "low_valid_fraction"
        else:
            state = "report_interval"
        show = state == "report_interval"
        output.append(dict(mode=result["mode"], scope=result["scope"],
                           seeds="/".join(map(str, result["seeds"])), week=h+10,
                           n=a["n"], trees=a["trees"], n0=n0, n1=n1, n2=n2,
                           **{f"m{i}": p["macro_f1"] for i, p in enumerate(points, 1)},
                           d21=c["delta_macro_f1"], d32=b["delta_macro_f1"],
                           d43=a["delta_macro_f1"], lo95=a["lo95"] if show else None,
                           hi95=a["hi95"] if show else None, valid=None if first else a["valid"],
                           active_valid=None if first else a["active"]["valid"], state=state))
    return output


def render(result, out):
    from .extra_plots import BLUE, GOLD, INK, MUTED, plt, setup

    data = rows(result)
    out.mkdir(parents=True, exist_ok=True)
    stem = "SIMULATED-table5-core" if result["simulation"] else "table5-core"
    with (out / (stem + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    setup()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 4.65))
    fig.subplots_adjust(left=.065, right=.97, top=.72, bottom=.22, wspace=.26)
    scope = "首折外层 · 仅作描述" if result["scope"] == "first_outer" else "五折外层合并"
    label = "模拟数据，仅供核验" if result["simulation"] else "正式外层回测"
    fig.text(.035, .92, f"{label}   |   {scope}", fontsize=17, weight="bold", color=INK)
    fig.text(.035, .85, "随机种子 " + data[0]["seeds"] + "    ·    横轴标明目标周与有效果数",
             color=MUTED)
    weeks = [r["week"] for r in data]
    for ax in (left, right):
        ax.set_xticks(weeks, [f"第{w}周\nn={r['n']}" for w, r in zip(weeks, data)])
        ax.set_xlim(10.7, 14.3)
        ax.grid(axis="y", color="#e0e8eb", linewidth=.7)
        ax.set_axisbelow(True)
    left.set_title("三类宏平均 F1", loc="left", weight="bold", color=INK)
    for i, (color, marker) in enumerate(zip(("#778898", "#6e5991", GOLD, BLUE), "os^D"), 1):
        left.plot(weeks, [r[f"m{i}"] for r in data], color=color, label=f"M{i}",
                  marker=marker, linewidth=1.8)
    left.set_ylim(-.03, 1.03)
    left.legend(loc="upper center", bbox_to_anchor=(.5, 1.02), ncol=4, fontsize=9, frameon=False)
    right.set_title("加入历史气象后的差值   M4 − M3", loc="left", weight="bold", color=INK)
    right.axhline(0, color=MUTED, lw=1, ls="--")
    for r in data:
        w, delta = r["week"], r["d43"]
        if delta is not None:
            right.scatter(w, delta, color=BLUE, s=40, zorder=3)
        if r["lo95"] is not None:
            right.vlines(w, r["lo95"], r["hi95"], color=BLUE, lw=1.4)
            right.hlines([r["lo95"], r["hi95"]], w-.065, w+.065, color=BLUE, lw=1.4)
    right.margins(y=.16)
    note = ("首折不估计跨树区间。" if result["scope"] == "first_outer" else
            "竖线为按树配对的 95% 置信区间。有效树或有效重采样次数不足时省略区间。")
    fig.text(.035, .045, note + "没有有效标签或真实类别不齐时，F1 和差值留空。", color=MUTED, fontsize=10)
    for ext in ("png", "svg"):
        fig.savefig(out / (stem + "." + ext), dpi=210, facecolor="white")
    plt.close(fig)
