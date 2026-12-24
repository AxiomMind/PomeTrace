"""Exploratory deletion checks for two lagged weather signals."""
import hashlib
import json

from .reviewed import panel_for
from .retrospective import handoff
from .__main__ import compile_model, estimate


def checked_summary(out, source):
    raw = (out / "summary.json").read_bytes()
    report = json.loads(raw)
    if (report.get("simulated") is not False or report.get("failed") != []
            or not source or report.get("source") != source):
        raise ValueError("主分析未通过或使用了不同的审定面板")
    return hashlib.sha256(raw).hexdigest()


def main():
    out, _, pairs, source = handoff()
    pin = checked_summary(out, source)
    dest = out / "lag.json"
    if dest.exists():
        raise FileExistsError("已有滞后结果，未覆盖")
    compiled = compile_model(pairs)
    output = {}
    for f in ("rh", "precip_rate"):
        for week in range(1, 15):
            panel = panel_for(pairs, f, omit=week)
            fit, _ = estimate(compiled, panel, f, 4, 217+len(output), 800, 1200)
            fit["omitted_week"] = week
            output[f+"_"+str(week)] = fit
            print(f, week, fit["diagnostic"]["passed"], flush=True)
    if checked_summary(out, source) != pin:
        raise ValueError("主分析文件在计算期间发生变化")
    with dest.open("x", encoding="utf8") as fp:
        json.dump(dict(summary_sha256=pin, models=output), fp, allow_nan=False, indent=2)
    if any(not fit["diagnostic"]["passed"] for fit in output.values()):
        raise RuntimeError("滞后检查诊断失败，已保留记录，不生成图表")
    from .plots import render
    render(out, reviewed=True)


if __name__ == "__main__":
    main()
