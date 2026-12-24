"""Proposed interface for a future, separately permitted C retrospective panel.

It does not accept primary submissions, A/D verification exports or the pilot grant.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..history import fruit_id, week_number
from .data import FIELDS, ROOT, consecutive, describe, rows
from .readiness import converted, coverage, deletion_stability
from .retrospective import provenance
from .stability import analyze, write


def unique(items):
    d = dict(items)
    if len(items)!=len(d):
        raise ValueError("Repeated field or key")
    return d


def pinned(path, digest):
    if (path.is_symlink() or getattr(path,"is_junction",lambda:False)()
            or path.resolve()!=path.absolute() or type(digest) is not str or not re.fullmatch("[a-f0-9]{64}",digest)):
        raise ValueError("Expected a local file and its SHA-256")
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("Wrong independent pin or changed file")
    return json.loads(raw,object_pairs_hook=unique)


def load_extension(version, digest, root=ROOT):
    folder = root/"local/c2-extension"
    meta = pinned(folder/"manifest.json", digest)
    if (not isinstance(meta,dict) or not isinstance(version,str) or not version.strip()
            or set(meta)!={"version","recipient","purpose","reviewed","files"}
            or meta["version"]!=version or meta["recipient"]!="C"
            or meta["purpose"]!="retrospective_weather_only" or meta["reviewed"] is not True
            or not isinstance(meta["files"],dict) or set(meta["files"])!={"scope.json","stages.json"}):
        raise ValueError("Separate reviewed C retrospective-only permission required")
    scope = pinned(folder/"scope.json",meta["files"]["scope.json"])
    if not isinstance(scope,list) or not scope:
        raise ValueError("Empty permitted scope")
    def key(r):
        return fruit_id(r["fruit_id"]),week_number(r["week"])
    allowed = set()
    for item in scope:
        if not isinstance(item,dict) or set(item)!={"fruit_id","week"} or key(item) in allowed or key(item)[1]>10:
            raise ValueError("Repeated or out-of-period permission")
        allowed.add(key(item))
    template = list(rows(root/"protocol/labels_template.jsonl"))
    if len({key(r) for r in template})!=len(template):
        raise ValueError("Duplicate protocol key")
    excluded = {r["fruit_id"] for r in template if r["co_review"] is not None}
    excluded.update(r["fruit_id"] for r in rows(root/"protocol/targets_11_14.jsonl"))
    valid = {key(r) for r in template if r["fruit_id"] not in excluded}
    if not allowed<=valid or {t for _,t in allowed}!=set(range(1,11)):
        raise ValueError("Require a separate nonpilot cohort covering weeks 1 through 10")
    stages = {}
    entries = pinned(folder/"stages.json",meta["files"]["stages.json"])
    if not isinstance(entries,list):
        raise ValueError("Expected a list of reviewed stages")
    for item in entries:
        if (not isinstance(item,dict) or set(item)!={"fruit_id","week","stage"} or key(item) in stages or key(item) not in allowed
                or type(item["stage"]) is not int or item["stage"] not in (0,1,2)):
            raise ValueError("Invalid or unauthorized reviewed stage")
        stages[key(item)] = item["stage"]
    if set(stages)!=allowed:
        raise ValueError("Missing reviewed stages")
    weather = {}
    for r in rows(root/"local/weather_all.jsonl"):
        k = key(r)
        if k not in allowed:
            continue
        if k in weather:
            raise ValueError("Repeated weather observation")
        values = [r[f] for f in FIELDS]
        if any(v is not None and (type(v) not in (int,float) or not np.isfinite(v)) for v in values):
            raise ValueError("Invalid weather reading")
        weather[k] = [np.nan if v is None else float(v) for v in values]
    if set(weather)!=allowed:
        raise ValueError("Missing permitted weather key")
    return pd.DataFrame([(fid,int(fid.split("_")[0]),t,*weather[fid,t],stages[fid,t])
                         for fid,t in sorted(allowed)],
                        columns=["fruit","tree","week",*FIELDS,"stage"])


def compare(pilot, expansion):
    """Descriptive stability on a common scale. No independent-groups test on shared trees."""
    if not (pilot["complete"] is True and expansion["complete"] is True and
            pilot["config"]["weeks"]==expansion["config"]["weeks"]==list(range(1,11))):
        raise ValueError("Only complete, calendar-matched comparisons")
    contrasts = []
    for f in FIELDS:
        for mode,terms in [("now",[f]),("lag",[f+"_lag"]),
                           ("parts",["between","within"]),("lagparts",["between","within"])]:
            key = f"{f}/{mode}/0"
            a,b = pilot["fits"][key],expansion["fits"][key]
            for term in terms:
                row = dict(factor=f,mode=mode,term=term,
                           effective=[{k:v[k] for k in ("pairs","trees","fruits","weeks")} for v in (a,b)])
                if a.get("reason") or b.get("reason") or (a["weeks"],b["weeks"])!=(9,9):
                    row.update(reason=a.get("reason") or b.get("reason") or "different response weeks")
                else:
                    sd = a["design"]["sd"][term]
                    ref = converted(a,term,sd)
                    alt = converted(b,term,sd)
                    def side(x):
                        return 1 if x[0]>0 else -1 if x[2]<0 else 0
                    row.update(pilot=ref,extension_on_pilot_sd=alt,reference_sd=sd,
                               shift_of_medians=alt[1]-ref[1],
                               extension_omit=deletion_stability(expansion,f,mode,term,sd),
                               same_median_sign=bool(ref[1]*alt[1]>0),
                               interval_sides=[side(ref),side(alt)])
                contrasts.append(row)
    return contrasts


def comparison_csv(path, comparison):
    """One row per comparable weather term, with missing cells left empty."""
    columns = ("factor","mode","term","reason","reference_sd","shift_of_medians","same_median_sign")
    sizes = ("pairs","fruits","trees","weeks")
    themes = ("attempted","valid","negative","positive","spans_zero")
    with path.open("w",encoding="utf-8-sig",newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow([*columns,*(name+"_"+k for name in ("pilot","extension")
                          for k in (*sizes,"lo95","median","hi95")),
                         *("omit_"+k for k in themes),"omit_median_min","omit_median_max"])
        for row in comparison:
            cells = [row.get(k) for k in columns]
            for size,source in zip(row["effective"],("pilot","extension_on_pilot_sd"),strict=True):
                cells.extend(size[k] for k in sizes)
                cells.extend(row.get(source,[None]*3))
            omit = row.get("extension_omit") or {}
            writer.writerow([*cells,*(omit.get(k) for k in themes),
                             *(omit.get("median_range") or [None,None])])


def process(frame, source, root, *, check_only=False, expected_rows=None, expected_fruits=None):
    """Run only after load_extension has verified the separate C retrospective grant."""
    if source.get("simulated",False) is not False:
        raise ValueError("Refusing a simulation in the reviewed output path")
    detail = coverage(frame,expected_rows=expected_rows,expected_fruits=expected_fruits)
    if check_only:
        return detail
    if not detail["pairs_sufficient"]:
        raise ValueError("Insufficient adjacent pairs for analysis")
    index = json.loads((root/"index.json").read_bytes(),object_pairs_hook=unique)
    pilot = pinned(root/"pilot10/models.json",index["pilot10"])
    if (pilot["config"]["rows"]!=200 or pilot["config"]["fruits"]!=20 or
            pilot["config"]["weeks"]!=list(range(1,11)) or pilot["complete"] is not True or
            pilot["config"]["source"].get("simulated",False) is not False or
            pilot["config"]["source"]["version"]==source["version"]):
        raise ValueError("Need the frozen pilot10 and a distinct grant")
    ident = sha256(json.dumps([index["pilot10"],source],sort_keys=True).encode()).hexdigest()
    dest = root/("extension-"+ident[:20])
    if dest.resolve()!=dest.absolute():
        raise ValueError("Redirected expansion output")
    dest.mkdir(parents=True,exist_ok=True)
    write(dest/"coverage.json",dict(reference=index["pilot10"],source=source,**detail))
    result = analyze(frame,dest,source,seed=911)
    comparison = compare(pilot,result)
    description = describe(frame,consecutive(frame))
    description["weekly"] = [r for r in description["weekly"] if r["week"]<=10]
    write(dest/"comparison.json",dict(reference=index["pilot10"],source=source,
          contrasts=comparison,description=description))
    comparison_csv(dest/"comparison.csv",comparison)
    from .contrast_plot import plot
    from .paper_tables import export
    from .stratified import stratified
    from .transition_risk import transition_risks
    export(dest,comparison,result,detail,simulated=False)
    write(dest/"DRAFT-stratified.json",dict(mode="DRAFT",source=source,
          reference=index["pilot10"],**stratified(frame)))
    write(dest/"DRAFT-transition-risk.json",dict(mode="DRAFT",source=source,
          reference=index["pilot10"],**transition_risks(frame)))
    plot(comparison,dest,simulated=False)
    return dict(panel=detail["panel"],pairs=detail["pairs"],comparison_terms=len(comparison),
                unavailable=sum("reason" in r for r in comparison),directory=dest.name)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--version",required=True)
    cli.add_argument("--manifest-sha256",required=True)
    cli.add_argument("--expect-rows",type=int)
    cli.add_argument("--expect-fruits",type=int)
    cli.add_argument("--check-only",action="store_true",help="coverage only, no estimation or output files")
    args = cli.parse_args()
    frame = load_extension(args.version,args.manifest_sha256)
    source = provenance(args.version,args.manifest_sha256,frame)
    report = process(frame,source,ROOT/"local/c2_stability",check_only=args.check_only,
                     expected_rows=args.expect_rows,expected_fruits=args.expect_fruits)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
