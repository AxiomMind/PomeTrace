"""Additional retrospective fits. The original pilot directory is always read-only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .data import FIELDS, ROOT, consecutive, design, Unidentifiable
from .reviewed import load_reviewed
from .retrospective import provenance
from .__main__ import estimate, compile_model

SPECS = {"now": 3, "lag": 4, "parts": 5, "lagparts": 5}


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    temp.replace(path)


def pairs_for(frame):
    # Calculate the reference in the entire permitted panel before dropping gaps.
    out = consecutive(frame)
    med = frame.groupby("week")[list(FIELDS)].median()
    for f in FIELDS:
        out[f+"_prev_median"] = (out.week-1).map(med[f])
    return out


def select(pairs, f, mode, omit=0):
    # Matched sample across all four designs, including the lagged decomposition.
    p = pairs.dropna(subset=[f, f+"_lag"]).copy()
    if omit:
        p = p[~p.week.isin([omit, omit+1])].copy()
    lag = mode == "lagparts"
    p["between"] = p[f+("_prev_median" if lag else "_median")]
    p["within"] = p[f+("_lag" if lag else "")]-p.between
    return p.reset_index(drop=True)


def risk_stats(p, key, draws=5000):
    """Unadjusted worsening risk by exposure, with paired whole-tree resampling."""
    risk = p[p.stage_lag < 2].copy()
    if risk.empty:
        return {"n": 0, "reason": "no at-risk observations"}
    cut = float(risk[key].median())
    risk["high"] = risk[key] > cut
    risk["worse"] = risk.stage > risk.stage_lag
    trees = sorted(risk.tree.unique())
    table = np.array([[(int(a.sum()), int((a & risk.worse).sum()))
                       for a in ((risk.tree==t) & ~risk.high, (risk.tree==t) & risk.high)]
                      for t in trees])
    totals = table.sum(axis=0)
    d = dict(n=len(risk), trees=len(trees), fruits=int(risk.fruit.nunique()),
             weeks=int(risk.week.nunique()), cut=cut, counts=totals.tolist(), draws=draws)
    if len(trees) < 2 or (totals[:,0] == 0).any():
        return dict(d, reason="insufficient exposure or trees")
    rate = totals[:,1]/totals[:,0]
    w = np.random.default_rng(17).multinomial(len(trees), np.full(len(trees),1/len(trees)), draws)
    boot = (w@table.reshape(len(trees),-1)).reshape(-1,2,2)
    boot = boot[(boot[:,:,0]>0).all(axis=1)]
    diff = np.diff(boot[:,:,1]/boot[:,:,0], axis=1).ravel()
    ci = np.quantile(diff,[.025,.975]).tolist() if len(diff) >= .9*draws else None
    return dict(d, difference=float(rate[1]-rate[0]), valid=len(diff), ci=ci)


def validate_entry(entry, p, f, spec, data):
    """Check loaded and newly generated fits against the actual design, including exclusions."""
    if any(entry[k]!=v for k,v in data.items()):
        raise ValueError("Denominator mismatch")
    if len(p)<5 or data["trees"]<2 or data["weeks"]<2:
        if entry.get("reason")!="insufficient effective data":
            raise ValueError("Insufficient panel was estimated")
        return
    try:
        _, cols, checks = design(p,spec,f)
    except Unidentifiable as e:
        if entry.get("reason")!=str(e):
            raise ValueError("Missing explicit nonidentifiability reason") from e
        return
    if (entry.get("factor")!=f or entry.get("spec")!=spec or
            any(not np.isclose(entry["design"]["sd"][c],checks["sd"][c]) for c in cols)):
        raise ValueError("Checkpoint design mismatch")
    d = entry["diagnostic"]
    passed = (0<d["rhat_max"]<1.01 and min(d["ess_bulk_min"],d["ess_tail_min"])>=400
              and d["divergences"]==0)
    if d["passed"]!=passed or entry.get("reason")!=(None if passed else "diagnostic failure"):
        raise ValueError("Inconsistent diagnostics")
    for c in cols:
        a,b,z = entry["intervals"][c]
        if not (np.isfinite([a,b,z]).all() and a<=b<=z):
            raise ValueError("Invalid posterior interval")


def analyze(frame, out, source, *, omit=True, reuse=None, seed=311, tune=800, draws=1200):
    """Fit each observed period, with checkpointing isolated by cohort and settings."""
    if frame.empty or frame.duplicated(["fruit","week"]).any() or frame.stage.isna().any():
        raise ValueError("Expected a nonempty, unique, approved panel")
    weeks = sorted(map(int, frame.week.unique()))
    pairs = pairs_for(frame)
    if pairs.empty or pairs.tree.nunique()<2:
        raise ValueError("Insufficient same-fruit calendar pairs")
    config = dict(source=source, weeks=weeks, omit=omit, seed=seed, tune=tune, draws=draws,
                  rows=len(frame), fruits=int(frame.fruit.nunique()), trees=int(frame.tree.nunique()),
                  pairs=len(pairs), worse=int((pairs.stage>pairs.stage_lag).sum()),
                  reuse=bool(reuse))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out/"models.json"
    if path.exists():
        report = json.loads(path.read_bytes())
        if report["config"] != config:
            raise ValueError("Resume requires identical reviewed panel and settings")
    else:
        report = dict(config=config, fits={}, risks={}, complete=False)
    compiled = None
    serial = 0
    for f in FIELDS:
        p0 = select(pairs, f, "now")
        for mode in ("now","lag"):
            report["risks"][f+"/"+mode] = risk_stats(p0, f if mode=="now" else f+"_lag")
        for mode, spec in SPECS.items():
            for gap in [0]+(weeks if omit else []):
                name = f"{f}/{mode}/{gap}"
                serial += 1
                p = select(pairs, f, mode, gap)
                data = dict(pairs=len(p), fruits=int(p.fruit.nunique()),
                            trees=int(p.tree.nunique()), weeks=int(p.week.nunique()))
                old = report["fits"].get(name)
                if reuse and name in reuse:
                    fit = reuse[name]
                    if any(fit[k] != v for k,v in data.items() if k in fit):
                        raise ValueError("Mismatched frozen denominator")
                    entry = {**data, **fit, "frozen":True}
                    if old is not None and old!=entry:
                        raise ValueError("Frozen entry changed")
                elif old is not None:
                    entry = old
                elif len(p)<5 or data["trees"]<2 or data["weeks"]<2:
                    entry = dict(data, reason="insufficient effective data")
                else:
                    if compiled is None:
                        compiled = compile_model(pairs)
                    try:
                        entry, _ = estimate(compiled, p, f, spec, seed+serial, tune, draws)
                    except Unidentifiable as error:
                        entry = dict(data, reason=str(error))
                    if "diagnostic" in entry and not entry["diagnostic"]["passed"]:
                        # No selective seed search. Retain both failed attempts and exclude from claims.
                        entry["reason"] = "diagnostic failure"
                    print(name, len(p), entry.get("reason","OK"), flush=True)
                validate_entry(entry,p,f,spec,data)
                if old is not None:
                    continue
                report["fits"][name] = entry
                write(path, report)
    if len(report["fits"])!=serial:
        raise ValueError("Unexpected extra fits")
    report["complete"] = True
    write(path, report)
    return report


def pilot(frame, source, src, dest):
    files = {"summary.json":src/"summary.json","lag.json":src/"lag.json",
             "pilot14":dest/"pilot14/models.json","pilot10":dest/"pilot10/models.json"}
    index = dest/"index.json"
    def hashes():
        return {name:sha256(file.read_bytes()).hexdigest() for name,file in files.items()}
    if index.exists() and json.loads(index.read_bytes())!=hashes():
        raise ValueError("Completed cohort or reference changed")
    summary = (src/"summary.json").read_bytes()
    report = json.loads(summary)
    lag = json.loads((src/"lag.json").read_bytes())
    pin = sha256(summary).hexdigest()
    if (report["source"] != source or report["simulated"] is not False or report["failed"]
            or pin != lag["summary_sha256"] or pin != json.loads((src/"figures.json").read_bytes())["summary.json"]):
        raise ValueError("Base pilot is not the same approved run")
    reuse = {}
    for f in FIELDS:
        for mode in ("now","lag","parts"):
            reuse[f"{f}/{mode}/0"] = report["models"][f"{f}_{SPECS[mode]}"]
        for t in range(1,15):
            k = f"{f}_omit_{t:02d}"
            reuse[f"{f}/parts/{t}"] = {**report["models"],**report["unavailable"]}[k]
            if f in ("rh","precip_rate"):
                reuse[f"{f}/lag/{t}"] = lag["models"][f"{f}_{t}"]
    analyze(frame, dest/"pilot14", dict(source,summary_sha256=pin), reuse=reuse)
    # Freeze the same first ten weeks as a secondary reference for batch 2.
    analyze(frame[frame.week<=10].copy(), dest/"pilot10", source, omit=False, seed=711)
    write(index,hashes())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--version", required=True)
    cli.add_argument("--manifest-sha256", required=True)
    args = cli.parse_args()
    frame, _ = load_reviewed(args.version,args.manifest_sha256)
    pilot(frame, provenance(args.version,args.manifest_sha256,frame),
          ROOT/"local/c2_formal_verified", ROOT/"local/c2_stability")
