"""Run the C2 pilot simulation. No real disease labels accepted."""
import argparse
import json
from pathlib import Path
import platform
from importlib.metadata import version

import numpy as np

from .data import (FIELDS, ROOT, Unidentifiable, consecutive, describe, panel_for,
                   pilot_weather, simulate)
from .model import compile_model, fit


def jobs(pairs):
    # Matched controls for each different complete-case set.
    baseline = {}
    for factor in FIELDS:
        p = panel_for(pairs, factor)
        keys = frozenset(zip(p.fruit, p.week))
        if keys not in baseline:
            baseline[keys] = factor
            for spec in (1, 2):
                yield f"{factor}_{spec}", p, factor, spec, factor
        for spec in (3, 4, 5):
            yield f"{factor}_{spec}", p, factor, spec, baseline[keys]
    for factor in FIELDS:
        yield f"{factor}_complete", panel_for(pairs, factor, complete=True), factor, 5, None
        for t in range(1, 15):
            yield f"{factor}_omit_{t:02}", panel_for(pairs, factor, omit=t), factor, 5, None


def estimate(compiled, p, factor, spec, seed, tune, draws):
    result, values = fit(compiled, p, factor, spec, draws=draws, tune=tune, seed=seed)
    result.update(draws=draws, tune=tune)
    if not result["diagnostic"]["passed"]:
        first = result
        result, values = fit(compiled, p, factor, spec, draws=3*draws,
                             tune=2*tune, seed=seed+1000)
        result.update(draws=3*draws, tune=2*tune, initial=first)
    return result, values


def run(out, seed, tune, draws):
    frame = simulate(pilot_weather(), seed)
    return fit_panel(out, seed, tune, draws, frame, consecutive(frame), simulated=True)


def fit_panel(out, seed, tune, draws, frame, pairs, *, simulated, source=None):
    if simulated == (source is not None):
        raise ValueError("仅审定分析须提供面板来源")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(simulated=simulated, seed=seed, chains=4, tune=tune, draws=draws,
                  target_accept=.93, environment={"python": platform.python_version(),
                  **{k: version(k) for k in ("numpy", "pandas", "scipy", "pymc", "arviz",
                                             "pytensor", "nutpie", "matplotlib", "numba")}},
                  n_rows=len(frame), masked=int(frame.stage.isna().sum()), n_pairs=len(pairs),
                  description=describe(frame, pairs), models={}, unavailable={})
    if source is not None:
        report["source"] = source
    print("模拟标签" if simulated else "审定标签", flush=True)
    compiled = compile_model(pairs)
    for i, (name, p, factor, spec, reference) in enumerate(jobs(pairs)):
        try:
            result, values = estimate(compiled, p, factor, spec, seed+i, tune, draws)
        except Unidentifiable as exc:
            if reference is not None:
                raise
            report["unavailable"][name] = dict(reason=str(exc), pairs=len(p),
                                               weeks=p.week.nunique(), fruits=p.fruit.nunique())
            print(name, "NA", exc, flush=True)
            continue
        result["baseline_group"] = reference
        exposure = factor+"_lag" if spec == 4 else factor
        if spec >= 3:
            result["varying_weeks"] = int((p.groupby("week")[exposure].nunique() > 1).sum())
        report["models"][name] = result
        if name in ("temp_3", "temp_4", "temp_5"):
            np.savez_compressed(out / (name+".npz"), **values)
        print(name, len(p), result["diagnostic"], flush=True)
    failed = [k for k,v in report["models"].items() if not v["diagnostic"]["passed"]]
    report["failed"] = failed
    (out/"summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                allow_nan=False), encoding="utf-8")
    if failed:
        raise RuntimeError("加长采样后诊断仍未通过，已保存记录并停止出图 " + ", ".join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="c2_verified", help="new folder name under local/")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--tune", type=int, default=800)
    parser.add_argument("--draws", type=int, default=1200)
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    if Path(args.out).name != args.out or args.out in ("", ".", "..") or ":" in args.out:
        parser.error("仅允许 local/ 下的单个目录名")
    name = args.out.rstrip(" .").casefold()
    if name in {"c2-reviewed", "c2_interface", "c2_formal"} or name.startswith("c2_formal_"):
        parser.error("模拟输出不能使用审定包或组内读取器目录")
    if args.tune < 50 or args.draws < 50 or args.seed < 0:
        parser.error("每链至少预热 50 次并保留 50 次，种子不得为负")
    out = ROOT / "local" / args.out
    if not args.plots_only:
        run(out, args.seed, args.tune, args.draws)
    from .plots import render
    render(out)


if __name__ == "__main__":
    main()
