"""Verify C2's reviewed run before publishing any part of the local report."""
import hashlib
import json
import math

FACTORS = dict(temp="气温", rh="相对湿度", precip_rate="降水率", solar_rad="太阳辐射")
FIGURES = ("effects", "sensitivity", "stages")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_fit(fit, factor, spec, n):
    require((fit["factor"], fit["spec"], fit["pairs"]) == (factor, spec, n),
            "模型因子、设计或有效分母不符")
    d = fit["diagnostic"]
    require(d["passed"] is True and 0 < d["rhat_max"] < 1.01 and d["divergences"] == 0
            and d["ess_bulk_min"] >= 400 and d["ess_tail_min"] >= 400, "诊断未通过")
    for lo, mid, hi in fit["intervals"].values():
        require(math.isfinite(lo) and lo <= mid <= hi and math.isfinite(hi), "区间异常")


def check_models(r, lag):
    m, na = r["models"], r["unavailable"]
    require(not set(m).intersection(na) and len(m)+len(na) == 76 and len(lag) == 28,
            "实验配置缺失或重复")
    # The frozen panel has two missing RH readings at week 14 only. Both
    # concurrent and lagged controls use the same matched pairs.
    for f in FACTORS:
        n = 258 if f == "rh" else 260
        for spec in range(1 if f in ("temp", "rh") else 3, 6):
            check_fit(m[f"{f}_{spec}"], f, spec, n)
        check_fit(m[f+"_complete"], f, 5, 234 if f == "rh" else 260)
        for week in range(1, 15):
            expected = 240 if week in (1, 14) else 220
            if f == "rh" and week < 13:
                expected -= 2
            key = f"{f}_omit_{week:02d}"
            if key in na:
                require(f == "precip_rate" and "between" in na[key]["reason"]
                        and na[key]["pairs"] == expected, "不可估计项不符")
            else:
                check_fit(m[key], f, 5, expected)
            if f in ("rh", "precip_rate"):
                fit = lag[f"{f}_{week}"]
                require(fit["omitted_week"] == week, "追加模型的剔除周错位")
                check_fit(fit, f, 4, expected)


def check_counts(desc):
    weekly = desc["weekly"]
    require(len(weekly) == 14, "周数错误")
    for i, w in enumerate(weekly, 1):
        require(w["week"] == i and w["n"] == sum(w["counts"]) == 20
                and w["paired"] == (0 if i == 1 else 20)
                and 0 <= w["worse"] <= w["paired"], "分周分母不符")
    t = desc["transitions"]
    require(sum(sum(row) for row in t) == 260 and
            sum(w["worse"] for w in weekly) == t[0][1]+t[0][2]+t[1][2], "加重数不符")
    for j in range(3):
        require(sum(t[j]) == sum(w["counts"][j] for w in weekly[:-1])
                and sum(row[j] for row in t) == sum(w["counts"][j] for w in weekly[1:]),
                "转移矩阵边际分母不符")


def load_inputs(src):
    pins = json.loads((src/"figures.json").read_bytes())

    def checked(name):
        raw = (src/name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == pins[name], f"图表与汇总不匹配 {name}")
        return raw

    r = json.loads(checked("summary.json"))
    extra = json.loads((src/"lag.json").read_bytes())
    require(extra["summary_sha256"] == pins["summary.json"], "追加实验并非来自同一主分析")
    require(r["simulated"] is False and r["n_rows"] == 280 and r["n_pairs"] == 260
            and r["masked"] == 0 and r["failed"] == [] and r.get("source", {}).get("panel_sha256"),
            "要求完整的审定面板")
    lag = extra["models"]
    check_counts(r["description"])
    check_models(r, lag)
    images = {}
    for name in FIGURES:
        svg = checked(name+".svg").decode("utf8")
        png = checked(name+".png")
        require("模拟" not in svg and "首轮审定样本" in svg and png.startswith(b"\x89PNG\r\n\x1a\n"),
                "需要审定分析图表")
        images[name+".png"] = png
    return r, lag, images
