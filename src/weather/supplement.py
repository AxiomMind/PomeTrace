"""Validate C2's optional private supplements and render only aggregate results."""
import csv
from hashlib import sha256
from io import StringIO
import json
import math

from .task2_inputs import FACTORS, check_fit, require

MODES = {"now":3,"lag":4,"parts":5,"lagparts":5}
TERMS = (("now",None,"同期"),("lag",None,"滞后"),("parts","between","同期周间"),
         ("parts","within","同期周内"),("lagparts","between","滞后周间"),
         ("lagparts","within","滞后周内"))


def effects(f):
    for mode,term,name in TERMS:
        yield mode,term or (f if mode=="now" else f+"_lag"),name


def validate(report,r,period):
    cfg,models = report["config"],report["fits"]
    gaps = list(range(15)) if period==14 else [0]
    require(report.get("complete") is True and cfg["weeks"]==list(range(1,period+1))
            and cfg["omit"]==(period==14) and cfg["reuse"]==(period==14)
            and cfg["trees"]==10 and cfg["fruits"]==20 and cfg["rows"]==20*period
            and cfg["pairs"]==20*(period-1) and cfg["tune"]==800 and cfg["draws"]==1200
            and cfg["worse"]==sum(w["worse"] for w in r["description"]["weekly"][:period])
            and all(cfg["source"].get(k)==v for k,v in r["source"].items()),
            "追加模型的面板、分析范围或配置不符")
    require(set(models)=={f"{f}/{mode}/{gap}" for f in FACTORS for mode in MODES for gap in gaps}
            and set(report["risks"])=={f"{f}/{mode}" for f in FACTORS for mode in ("now","lag")},
            "补充分析不完整")
    for f in FACTORS:
        for mode,spec in MODES.items():
            for gap in gaps:
                v = models[f"{f}/{mode}/{gap}"]
                weeks = set(range(2,period+1))-{gap,gap+1}
                n = len(weeks)*20-2*(f=="rh" and 14 in weeks)
                require((v["pairs"],v["trees"],v["fruits"],v["weeks"])==(n,10,20,len(weeks)),
                        "追加分析有效分母不符")
                if "reason" in v:
                    require(mode=="parts" and f=="precip_rate" and gap in (8,9)
                            and "between" in v["reason"],"追加模型未通过")
                    continue
                check_fit(v,f,spec,n)
                for m,term,_ in effects(f):
                    if m==mode:
                        sd = v["design"]["sd"][term]
                        require(term in v["intervals"] and math.isfinite(sd) and sd>0,"缺失系数或标准差")
                if not gap and period==14 and mode!="lagparts":
                    require(v["intervals"]==r["models"][f"{f}_{spec}"]["intervals"],
                            "主分析与追加系数不一致")
        for mode in ("now","lag"):
            v = report["risks"][f+"/"+mode]
            (n0,e0),(n1,e1) = v["counts"]
            require(0<=e0<=n0 and 0<=e1<=n1 and 0<n0 and 0<n1 and
                    n0+n1==v["n"]<=models[f+"/now/0"]["pairs"] and e0+e1<=cfg["worse"]
                    and math.isclose(e1/n1-e0/n0,v["difference"],abs_tol=1e-12)
                    and 2<=v["trees"]<=10 and v["trees"]<=v["fruits"]<=20 and 0<v["weeks"]<=period-1
                    and 4500<=v["valid"]<=v["draws"]==5000 and -1<=v["ci"][0]<=v["ci"][1]<=1,
                    "风险差或重采样分母不符")


def load(src,folder,r):
    index = json.loads((folder/"index.json").read_bytes())
    reports = []
    for key,path in (("summary.json",src/"summary.json"),("lag.json",src/"lag.json"),
                     ("pilot14",folder/"pilot14/models.json"),("pilot10",folder/"pilot10/models.json")):
        raw = path.read_bytes()
        require(sha256(raw).hexdigest()==index[key],"补充分析摘要不符")
        if key.startswith("pilot"):
            report = json.loads(raw)
            validate(report,r,int(key[-2:]))
            reports.append(report)
    require(reports[0]["config"]["source"]["summary_sha256"]==index["summary.json"],
            "补充分析基准不符")
    return reports


def scaled(v,full,term):
    ratio = full["design"]["sd"][term]/v["design"]["sd"][term]
    return [x*ratio for x in v["intervals"][term]]


def estimates(full,short):
    buf = StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(["时间范围","因子","效应","剔除周（0为未剔除）","相邻对","果实","树","响应周数",
                "本次标准差","14周参考标准差","后验中位数","95%下限","95%上限","Rhat最大值",
                "bulk ESS最小值","tail ESS最小值","发散次数","状态"])
    for period,report in ((14,full),(10,short)):
        for f,title in FACTORS.items():
            for mode,t,name in effects(f):
                ref = full["fits"][f"{f}/{mode}/0"]
                for gap in range(15 if period==14 else 1):
                    v = report["fits"][f"{f}/{mode}/{gap}"]
                    row = [f"前{period}周",title,name,gap,v["pairs"],v["fruits"],v["trees"],v["weeks"]]
                    if "reason" in v:
                        w.writerow(row+[""]*9+[v["reason"]])
                    else:
                        lo,mid,hi = scaled(v,ref,t)
                        d = v["diagnostic"]
                        w.writerow(row+[v["design"]["sd"][t],ref["design"]["sd"][t],mid,lo,hi,
                            d["rhat_max"],d["ess_bulk_min"],d["ess_tail_min"],d["divergences"],"通过"])
    return buf.getvalue().encode("utf-8-sig")


def fmt(vals):
    a,m,b = vals
    return f"{m:.3f} [{a:.3f}, {b:.3f}]"


def omit_counts(fits,f,mode,t):
    runs = [fits[f"{f}/{mode}/{i}"] for i in range(1,15)]
    intervals = [v["intervals"][t] for v in runs if "reason" not in v]
    return f"{sum(a>0 or b<0 for a,_,b in intervals)}/{len(intervals)}"


def render(full,short):
    a,b = full["fits"],short["fits"]
    lines = ["""
## 上周天气的周间和周内差异

将上周天气分为上周所有可用试标果的中位数，以及单果偏离中位数的部分。先在获准面板中算中位数，再按同果相邻周配对。两项同时进入有序回归，仍控制线性周次和上一阶段。每个因子使用 10 棵树、20 颗果实、13 个响应周。表中为后验中位数和 95% 可信区间，最后一列按周间、周内顺序给出逐周剔除后区间不含零的次数。

| 上周因子 | 有效相邻对 | 周间中位数效应 | 单果周内偏差效应 | 删周后不含零 |
|---|---:|---:|---:|---:|"""]
    for f,title in FACTORS.items():
        m = a[f+"/lagparts/0"]
        counts = "、".join(omit_counts(a,f,"lagparts",t) for t in ("between","within"))
        lines.append(f"|{title}|{m['pairs']}|{fmt(m['intervals']['between'])}|{fmt(m['intervals']['within'])}|{counts}|")
    between = [title for f,title in FACTORS.items()
               if a[f+"/lagparts/0"]["intervals"]["between"][2]<0]
    within = [title for f,title in FACTORS.items()
              if not spans_zero(a[f+"/lagparts/0"]["intervals"]["within"])]
    if between==[FACTORS["rh"]] and not within:
        lines.append("\n上周湿度较高的周，下一周病害阶段倾向较低。该关联主要出现在周与周之间。"
                     "同一周内，四种因子的单果偏差区间都覆盖零。仅凭这组数据，无法把湿度信号与其他随时间变化的条件分开。"
                     "上周降水率拆分后，两项区间都覆盖零，原滞后关联对模型设定敏感。")
    cfg = short["config"]
    lines.append(f"""
## 同一批 20 颗果实在前 10 周的结果

首轮样本限制到第 1 至 10 周后，保留 {cfg['rows']} 个果周、{cfg['pairs']} 对相邻周、9 个响应周和 {cfg['worse']} 次阶段加重。以下系数均换算为对应因子在 14 周分析中的一个标准差。前 10 周与全期观测重叠，本表只检查日历范围的影响。

| 因子 | 前 10 周同期 | 前 10 周滞后 | 14 周滞后 | 同期 / 滞后删周后不含零 |
|---|---:|---:|---:|---:|""")
    for f,title in FACTORS.items():
        now = scaled(b[f+"/now/0"],a[f+"/now/0"],f)
        lag = scaled(b[f+"/lag/0"],a[f+"/lag/0"],f+"_lag")
        long = a[f+"/lag/0"]["intervals"][f+"_lag"]
        counts = "、".join([omit_counts(a,f,"now",f),omit_counts(a,f,"lag",f+"_lag")])
        lines.append(f"|{title}|{fmt(now)}|{fmt(lag)}|{fmt(long)}|{counts}|")
    if b["rh/lag/0"]["intervals"]["rh_lag"][2]<0 and spans_zero(
            b["precip_rate/lag/0"]["intervals"]["precip_rate_lag"]):
        lines.append("\n缩短时间后，滞后湿度仍为负向，滞后降水率的区间已覆盖零。"
                     "气温和太阳辐射的滞后区间在两个时间范围内均覆盖零。")
    lines.append("""
![时间范围与上周气象分解](lag-comparison.png)

![四项因子与六种效应的删周检查](omit-weeks.png)

删除第 t 周时，同时排除把该周作为上一周的配对。首尾周删除后保留 12 个响应周，中间周删除后保留 11 个。每次重新拟合。图中的色块只表示区间相对零的位置，删周次数不可作为独立显著性检验。

## 上一周仍可加重的果实

上周已处于最高阶段的果实不能再升高，本节只保留上周健康或初发的配对。按每项因子在这些配对中的中位数分组，等于中位数归入低组。表中两组列为加重数 / 可加重对数。以高组减低组，单位为百分点。按树整组有放回抽样 5,000 次，每次两组共用同一次抽样，固定原样本阈值，取差值的 2.5% 与 97.5% 分位数。

| 因子与时点 | 中位数 | 低组 | 高组 | 风险差及 95% 置信区间 | 有效抽样 |
|---|---:|---:|---:|---:|---:|""")
    for f,title in FACTORS.items():
        for mode,name in (("now","同期"),("lag","滞后")):
            v = full["risks"][f+"/"+mode]
            (n0,e0),(n1,e1) = v["counts"]
            lo,hi = v["ci"]
            lines.append(f"|{title} · {name}|{v['cut']:g}|{e0}/{n0}|{e1}/{n1}|"
                         f"{100*v['difference']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]|{v['valid']:,}|")
    z = full["risks"]["rh/lag"]
    lines.append(f"""
每一行覆盖 {z['trees']} 棵树、{z['fruits']} 颗有风险果实和 {z['weeks']} 个响应周。相对湿度有效 {z['n']} 对，其他因子各 {full['risks']['temp/now']['n']} 对。滞后湿度高组与低组的风险差为 {z['difference']*100:+.1f} 个百分点。这一未调整差异同时受到季节和既往阶段构成影响。抽样仅反映树间不确定性，不能消除所有树共同经历的周次冲击。中位数仅用于描述本样本，不能用作农事阈值。

![可加重果实的两组风险差](risk-difference.png)

## 扩展样本与最终分期核对

第二批冻结记录目前仅用于指定人员核对，未纳入 C 的真实统计。待 B 单独许可后，先核对版本、范围和果周唯一性，再分别分析首轮前 10 周和新增非试标果。保持相同响应周、因子和参考标准差，比较方向、区间与删周敏感性。缺周不跨越，缺失不补成健康。共享树与日历周使两组相关，不能从区间是否重叠直接推断组间差异。

A 的最终分期尚未核对。获准后只比较重叠果周，报告覆盖率、三阶段交叉表、完全一致率与线性加权 κ，保留缺失和分歧清单，不覆盖原判。
""")
    added = [v for v in [*a.values(),*b.values()] if not v.get("frozen") and "reason" not in v]
    diags = [v["diagnostic"] for v in added]
    lines.append(f"补充分析新增 {len(added)} 组有效拟合，其中 {sum('initial' in v for v in added)} 组加长采样。"
                 f"最终最大 R-hat 为 {max(d['rhat_max'] for d in diags):.6f}，最小 bulk / tail ESS 为 "
                 f"{min(d['ess_bulk_min'] for d in diags):.1f} / {min(d['ess_tail_min'] for d in diags):.1f}，无发散。"
                 "已复用的主分析和原删周结果未重复计数。完整分母、区间及无法估计的原因见[统计明细](effect-details.csv)。\n")
    return "\n".join(lines)


def spans_zero(interval):
    return interval[0]<=0<=interval[2]
