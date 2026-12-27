"""Export one authorized outer batch without joining independent experiments."""
import csv

from .gain import require, staged_pairs

ARMS = ("week_only", "last", "history", "order_shuffle", "calendar", "weather", "defects", "full")
WEATHER = (("weather","calendar","base"), ("full","defects","residual"))


def rows(result):
    """Four target weeks. An unavailable model or interval is never encoded as zero."""
    scores = result["scores"]
    first = result["scope"]=="first_outer"
    require(result["suite"]=="staged" and result["mode"] in ("smoke","real")
            and result["simulation"] is (result["mode"]=="smoke")
            and result["scope"] in ("first_outer","five_outer")
            and [r["fold"] for r in result["folds"]]==([1] if first else [1,2,3,4,5]),
            "expected one verified staged D2 batch")
    pairs = staged_pairs(scores)
    index = {(r["horizon"],r["model"],r["reference"]):r for r in result["contrasts"]}
    require(len(index)==len(result["contrasts"])==4*len(pairs)
            and set(index)=={(h,a,b) for h in range(1,5) for a,b in pairs},
            "unexpected staged contrasts")
    output = []
    for h in range(4):
        ref = next(iter(scores.values()))[h]
        n, support = ref["n"], ref["support"]
        trees = result["active_trees"][h]
        require(all(v[h]["horizon"]==h+1 and v[h]["n"]==n and v[h]["support"]==support
                    for v in scores.values()),"model support mismatch")
        row = dict(mode=result["mode"],scope=result["scope"],seeds="/".join(map(str,result["seeds"])),
                   week=h+11,n=n,trees=trees,n0=support[0],n1=support[1],n2=support[2])
        row.update({a:scores[a][h]["macro_f1"] if a in scores else None for a in ARMS})
        for model,control,tag in WEATHER:
            r = index.get((h+1,model,control))
            if r is None:
                state = "no_pair"
            elif not n:
                state = "no_labels"
            elif not min(support):
                state = "missing_class"
            elif first:
                state = "first_descriptive"
            elif trees<2:
                state = "one_tree"
            elif not r["stable_interval"]:
                state = "low_valid_fraction"
            else:
                state = "report_interval"
            show = state=="report_interval"
            row[tag+"_delta"] = r["delta_macro_f1"] if r else None
            row[tag+"_lo95"] = r["lo95"] if show else None
            row[tag+"_hi95"] = r["hi95"] if show else None
            row[tag+"_valid"] = r["valid"] if r and not first else None
            row[tag+"_active_valid"] = r["active"]["valid"] if r and not first else None
            row[tag+"_state"] = state
        row["config_sha256"] = result["config_sha256"]
        row["predictions_sha256"] = result["predictions_sha256"]
        output.append(row)
    return output


def render(result,out):
    data = rows(result)
    out.mkdir(parents=True,exist_ok=True)
    stem = ("SIMULATED-" if result["simulation"] else "")+"table5-staged"
    with (out/(stem+".csv")).open("w",encoding="utf-8-sig",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    observed = [tag for _,_,tag in WEATHER if data[0][tag+"_state"]!="no_pair"]
    if not observed:  # A standalone week-only baseline has no weather contrast.
        return
    from .extra_plots import BLUE, GOLD, INK, MUTED, setup, plt
    setup()
    fig,axes = plt.subplots(1,len(observed),squeeze=False,sharey=True,figsize=(10,4.3))
    fig.subplots_adjust(left=.085,right=.965,bottom=.235,top=.715,wspace=.10)
    head = "模拟数据，仅用于接口核对" if result["simulation"] else "历史气象的配对增益"
    scope = "首折外层，仅描述" if result["scope"]=="first_outer" else "五折外层合并"
    fig.text(.04,.91,head,fontsize=16,color=INK,weight="bold")
    fig.text(.04,.825,scope+"    ·    随机种子 "+data[0]["seeds"]+
             "    ·    正值表示加入气象后宏平均 F1 较高",fontsize=10.5,color=MUTED)
    for ax,tag in zip(axes[0],observed):
        simple = tag=="base"
        ax.set_title("视觉与周次" if simple else "视觉、周次与缺陷信息",color=INK,fontsize=12)
        color = BLUE if simple else GOLD
        ax.set_xlim(10.55,14.45)
        ax.set_xticks([11,12,13,14],[f"第{r['week']}周\nn={r['n']}" for r in data])
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dde7ea",linewidth=.6)
        ax.axhline(0,color=MUTED,ls="--",lw=1)
        for r in data:
            w,delta = r["week"],r[tag+"_delta"]
            if delta is None:
                ax.text(w,.5,"不可估",transform=ax.get_xaxis_transform(),ha="center",
                        va="center",color=MUTED,fontsize=9,backgroundcolor="white")
                continue
            ax.scatter(w,delta,s=42,color=color,zorder=3)
            lo,hi = r[tag+"_lo95"],r[tag+"_hi95"]
            if lo is not None:
                ax.vlines(w,lo,hi,color=color,lw=1.5)
                ax.hlines([lo,hi],w-.065,w+.065,color=color,lw=1.5)
        ax.margins(y=.18)
    axes[0,0].set_ylabel("宏平均 F1 差值")
    note = ("首折不估计跨树区间。" if result["scope"]=="first_outer" else
            "竖线表示 95% 整树配对区间。有效树数或有效抽样次数不足时省略。")
    fig.text(.04,.04,note+"各周按相同真值掩码配对，缺少任一真实阶段时不估计差值。",fontsize=9.5,color=MUTED)
    for ext in ("png","svg"):
        fig.savefig(out/(stem+"."+ext),facecolor="white",dpi=200)
    plt.close(fig)
