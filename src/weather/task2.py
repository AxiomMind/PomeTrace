"""Build a private task 2 report from the frozen C2 retrospective run."""
import argparse
from pathlib import Path
import zipfile

from .task2_inputs import FACTORS, load_inputs


def interval(m, term):
    lo, mid, hi = m["intervals"][term]
    return f"{mid:.3f} [{lo:.3f}, {hi:.3f}]"


def build(src, out, stability=None):
    r, lag, images = load_inputs(src)
    m = r["models"]
    fits = [*m.values(), *lag.values()]
    diags = [v["diagnostic"] for v in fits]
    weeks = r["description"]["weekly"]
    worse = sum(w["worse"] for w in weeks)

    def below_zero(f):
        return sum(lag[f"{f}_{i}"]["intervals"][f+"_lag"][2] < 0 for i in range(1, 15))

    def negative(index, suffix):
        return "、".join(title for f,title in FACTORS.items()
                         if m[f"{f}_{index}"]["intervals"][f+suffix][2]<0) or "无"
    concurrent = all(m[f+"_3"]["intervals"][f][0] <= 0 <= m[f+"_3"]["intervals"][f][2]
                     for f in FACTORS)
    missing = "、".join(str(int(k[-2:])) for k in r["unavailable"] if k.startswith("precip_rate_omit"))
    lines = [f"""# 任务二　气象因素与石榴病害阶段的关联

**主要发现**　{"控制周次和上周阶段后，四项同期气象系数的可信区间均包含零。" if concurrent else "同期区间见下表。"}滞后一周时，区间整体低于零的因子为{negative(4,"_lag")}。逐周剔除后，湿度有 {below_zero('rh')}/14 次、降水率有 {below_zero('precip_rate')}/14 次的区间仍低于零。结果仅反映本季样本的条件关联，不能据此推断提高湿度或增加降水能降低病害风险。

## 数据来源与样本范围

本次采用 B 对附件 1 首轮试标果的审定阶段，以果实编号和采集周次匹配附件 2 的气象记录。同期对应本周拍照时点，滞后一周对应同一果实上周拍照时点，未使用七日平均值或整周累计降水。任务一全量分期表冻结后，仍需在获准范围内核对对应果周，确认最终分期与本次输入是否一致。

首轮审定样本来自 10 棵树，每树 2 颗果实，连续观测 14 周。280 次分期中，健康、初发、发病分别为 {"、".join(str(sum(w["counts"][i] for w in weeks)) for i in range(3))} 次。第 1 周有 {weeks[0]["counts"][2]} 颗处于发病期，第 14 周为 {weeks[-1]["counts"][2]} 颗。相邻周阶段升高 {worse}/260 次（{worse/260:.1%}），分母包括上周已发病的果实。阶段回落可能受拍摄角度和判读波动影响，不能直接解释为病害消退。

![每周阶段比例、加重率与转移矩阵](stages.png)

## 控制时间趋势和既往阶段

以健康、初发、发病依次编码 0、1、2。贝叶斯累积有序 Logistic 回归设树与树内果实两级随机截距。先拟合线性周次，再加入上周阶段。在同时纳入周次和上周阶段的 260 对基线模型中，两者系数分别为 {interval(m['temp_2'],'week')} 和 {interval(m['temp_2'],'stage_lag')}。各列按拟合样本标准化。正系数表示进入更高阶段的累积对数优势随变量增加而上升。

随后每次加入一个同期或上一周气象因子，使用相同的果周配对。相对湿度末周有两条缺测，同期和滞后共同排除这两对。各列报告因子每升高一个样本标准差时，累积对数优势变化的后验中位数和 95% 等尾可信区间。同期、滞后和同期分解来自三个分别拟合的模型，未直接检验系数之差。

| 因子 | 相邻对 | 同期 | 滞后一周 | 周间中位数 | 周内偏差 |
|---|---:|---:|---:|---:|---:|"""]
    for f, title in FACTORS.items():
        a,b,c = [m[f"{f}_{i}"] for i in (3,4,5)]
        lines.append(f"|{title}|{a['pairs']}|{interval(a,f)}|{interval(b,f+'_lag')}|{interval(c,'between')}|{interval(c,'within')}|")
    lines.append("""
![同期与滞后系数及气温后验](effects.png)

## 周内与周间差异

这里先分解同期天气。先计算当周所有有观测值的试标果的气象中位数，作为周间水平。各果实测值减去该中位数得到周内偏差。模型同时纳入这两项。每次移除一周及以该周为前值的配对，独立重新标准化，并将中位数换算到全样本标准差。

| 因子 | 完整果数及配对 | 完整序列周间 / 周内中位数 | 删周周间范围 | 删周周内范围 | 可估计次数 |
|---|---:|---:|---:|---:|---:|""")
    for f, title in FACTORS.items():
        full, comp = m[f+"_5"], m[f+"_complete"]
        runs = [v for k,v in m.items() if k.startswith(f+"_omit_")]
        def scale(v,t):
            return v["intervals"][t][1]*full["design"]["sd"][t]/v["design"]["sd"][t]
        def span(t):
            a = [scale(v,t) for v in runs]
            return f"{min(a):.3f} 至 {max(a):.3f}"
        lines.append(f"|{title}|{comp['fruits']} 果，{comp['pairs']} 对|{scale(comp,'between'):.3f} / {scale(comp,'within'):.3f}|{span('between')}|{span('within')}|{len(runs)}/14|")
    lines.append("\n气温、降水率和太阳辐射的完整序列与全部配对包含相同的果周。两次拟合的细微差异来自独立采样。湿度的完整序列仅保留 14 周均有记录的果实。")
    if missing:
        lines.append(f"\n剔除第 {missing} 周时（每次仅删一周），第 9 周不再作为响应周参与拟合。它是第 2 至 14 周中唯一降水率中位数非零的周，因此周间项变为常数，无法估计完整分解模型，记为 NA。")
    if m["rh_5"]["intervals"]["between"][2]<0 and m["rh_5"]["intervals"]["within"][0]<0<m["rh_5"]["intervals"]["within"][2]:
        lines.append("\n在同期分解中，相对湿度的周间系数区间低于零，周内偏差系数区间覆盖零。单凭同期分解无法给单颗果实划定湿度风险阈值。")
    lines.append("""
![完整序列和逐周剔除](sensitivity.png)

## 滞后结果的稳定性

根据主分析结果，对上周湿度和降水率追加探索性删周检查。系数统一换算到全部配对的相应滞后因子标准差。以下次数为描述性稳定性指标，14 组删周样本高度重叠。
""")
    for f in ("rh","precip_rate"):
        t = f+"_lag"
        runs = [lag[f+"_"+str(i)] for i in range(1,15)]
        mids = [v["intervals"][t][1]*m[f+"_4"]["design"]["sd"][t]/v["design"]["sd"][t] for v in runs]
        neg = below_zero(f)
        lines.append(f"- 上周{FACTORS[f]}标准化回归系数的后验中位数范围为 {min(mids):.3f} 至 {max(mids):.3f}，其中 {neg}/14 次的区间整体低于零。")
    lines.append("\n若删去个别周后可信区间跨零，说明结果依赖有限的观测周。滞后分析不能排除季节变化与其他未测因素的影响。")
    lines.append(f"""
## 采样和适用范围

固定系数采用 Normal(0, 0.75)，树、果实随机截距的尺度为 HalfNormal(0.5)。切点中心采用 Normal(0, 1.5)，半间距采用 LogNormal(0, 0.5)。PyMC 建模，NUTS 四链，目标接受率 0.93，每链预热 800 次、保留 1,200 次。诊断未达标时加长至 1,600 和 3,600 次。主流程 {len(m)} 组可估计，{len(r['unavailable'])} 组不可估计。计入先前两项探索性滞后检查后共 {len(fits)} 组有效拟合，其中 {sum('initial' in v for v in fits)} 组加长。最终最大 R-hat 为 {max(d['rhat_max'] for d in diags):.6f}，最小 bulk / tail ESS 为 {min(d['ess_bulk_min'] for d in diags):.1f} / {min(d['ess_tail_min'] for d in diags):.1f}，无发散。

主流程可估计设计中，标准化自变量的最大绝对相关系数为 {max(v["design"]["max_abs_r"] for v in m.values()):.3f}，最大条件数为 {max(v["design"]["condition"] for v in m.values()):.3f}。同期降水率只有 {m['precip_rate_3']['varying_weeks']} 个响应周存在周内差异，分解结果需谨慎解读。

同一季节仅 13 个响应周，果实共享周次天气。模型没有覆盖所有共同周冲击，且比较多个因子及滞后，区间可能偏窄。样本为首轮试标果，不能外推全果园或作因果解释。

## 预测增益待核验

事后面板仅用于关联分析。预测增益须另取 D 的正式留出结果，在相同树折、果周和有效标签上，比较视觉加周次与再加入天气的四步 Macro-F1，并按树配对重采样。同周打乱天气仅检验周内匹配信息。未获得正式回测前不报告增益。""")
    if stability is not None:
        from . import supplement
        from .extra_plots import render_figures
        full,short = supplement.load(src,stability,r)
        addition = supplement.render(full,short)
        lines[-1] = lines[-1].replace("## 预测增益待核验",addition+"\n## 预测增益待核验")
        lines.append("""
第 10 周末只能使用第 8、9、10 周相应照片的气温、相对湿度、降水率和太阳辐射。每折只用许可过滤后的训练历史果周估计均值和标准差，重叠窗口中的同一果周计一次。第 11 至 14 周实测天气排除在预测输入之外。

保留原五折树分组，按实际留出树和各跨度有效标签统计。先在相同留出果实上平均三个种子的类别概率，再分类。主对照为加入气象与仅用视觉和周次的 Macro-F1 之差。另比较同周打乱气象，从全部实际留出树中整树有放回抽样 5,000 次，按跨度另报有有效标签的树数和仅抽取这些树的敏感性区间。缺类时三分类宏平均值记为缺失。模拟运行仅检查上述流程，不计入本报告的真实结果。""")
        images.update(render_figures(full,short))
        images["effect-details.csv"] = supplement.estimates(full,short)
        lines[0] = lines[0].replace("**主要发现**","**首轮审定样本分析 · 待完成最终分期核对与正式回测**\n\n**主要发现**")
    files = {"task2.md": ("\n".join(lines)+"\n").encode("utf8"), **images}
    out.mkdir(exist_ok=True, parents=True)
    for name, raw in files.items():
        (out/name).write_bytes(raw)
    with zipfile.ZipFile(out/"任务二-组内报告及图表.zip", "w") as archive:
        for name, raw in files.items():
            archive.writestr(name, raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--stability",type=Path)
    args = parser.parse_args()
    build(args.source,Path("final"),args.stability)
