"""Exploratory deletion checks for two lagged weather signals."""
import json
import argparse
from .reviewed import ROOT, load_reviewed, panel_for
from .__main__ import compile_model, estimate


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--version", required=True)
    cli.add_argument("--manifest-sha256", required=True)
    args = cli.parse_args()
    _, pairs = load_reviewed(args.version, args.manifest_sha256)
    compiled = compile_model(pairs)
    output = {}
    for f in ("rh", "precip_rate"):
        for week in range(1, 15):
            panel = panel_for(pairs, f, omit=week)
            fit, _ = estimate(compiled, panel, f, 4, 217+len(output), 800, 1200)
            output[f+"_"+str(week)] = fit
            print(f, week, fit["diagnostic"]["passed"], flush=True)
    with (ROOT/"local/c2_formal/lag.json").open("x", encoding="utf8") as fp:
        json.dump(output, fp, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
