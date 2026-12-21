"""Proposed interface for a future, separately permitted C retrospective panel.

It does not accept primary submissions, A/D verification exports or the pilot grant.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..history import fruit_id, week_number
from .data import FIELDS, ROOT, consecutive, describe, rows
from .retrospective import provenance
from .stability import analyze, write


def unique(items):
    d = dict(items)
    if len(items)!=len(d):
        raise ValueError("Repeated field or key")
    return d


def pinned(path, digest):
    if (path.is_symlink() or getattr(path,"is_junction",lambda:False)()
            or path.resolve()!=path.absolute() or not re.fullmatch("[a-f0-9]{64}",digest)):
        raise ValueError("Expected a local file and its SHA-256")
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("Wrong independent pin or changed file")
    return json.loads(raw,object_pairs_hook=unique)


def load_extension(version, digest, root=ROOT):
    folder = root/"local/c2-extension"
    meta = pinned(folder/"manifest.json", digest)
    if (not version.strip() or set(meta)!={"version","recipient","purpose","reviewed","files"}
            or meta["version"]!=version or meta["recipient"]!="C"
            or meta["purpose"]!="retrospective_weather_only" or meta["reviewed"] is not True
            or set(meta["files"])!={"scope.json","stages.json"}):
        raise ValueError("Separate reviewed C retrospective-only permission required")
    scope = pinned(folder/"scope.json",meta["files"]["scope.json"])
    if not isinstance(scope,list) or not scope:
        raise ValueError("Empty permitted scope")
    def key(r):
        return fruit_id(r["fruit_id"]),week_number(r["week"])
    allowed = set()
    for item in scope:
        if set(item)!={"fruit_id","week"} or key(item) in allowed or key(item)[1]>10:
            raise ValueError("Repeated or out-of-period permission")
        allowed.add(key(item))
    template = list(rows(root/"protocol/labels_template.jsonl"))
    excluded = {r["fruit_id"] for r in template if r["co_review"] is not None}
    excluded.update(r["fruit_id"] for r in rows(root/"protocol/targets_11_14.jsonl"))
    valid = {key(r) for r in template if r["fruit_id"] not in excluded}
    if not allowed<=valid or {t for _,t in allowed}!=set(range(1,11)):
        raise ValueError("Require a separate nonpilot cohort covering weeks 1 through 10")
    stages = {}
    for item in pinned(folder/"stages.json",meta["files"]["stages.json"]):
        if (set(item)!={"fruit_id","week","stage"} or key(item) in stages or key(item) not in allowed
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
    if not (pilot["complete"] and expansion["complete"] and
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
                if a.get("reason") or b.get("reason") or min(a["weeks"],b["weeks"])!=9:
                    row.update(reason=a.get("reason") or b.get("reason") or "different response weeks")
                else:
                    ref = a["intervals"][term]
                    ratio = a["design"]["sd"][term]/b["design"]["sd"][term]
                    alt = [x*ratio for x in b["intervals"][term]]
                    def side(x):
                        return 1 if x[0]>0 else -1 if x[2]<0 else 0
                    row.update(pilot=ref,extension_on_pilot_sd=alt,
                               same_median_sign=bool(ref[1]*alt[1]>0),
                               interval_sides=[side(ref),side(alt)])
                contrasts.append(row)
    return contrasts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--version",required=True)
    cli.add_argument("--manifest-sha256",required=True)
    args = cli.parse_args()
    root = ROOT/"local/c2_stability"
    index = json.loads((root/"index.json").read_bytes())
    pilot = pinned(root/"pilot10/models.json",index["pilot10"])
    if (pilot["config"]["rows"]!=200 or pilot["config"]["fruits"]!=20 or
            pilot["config"]["source"]["version"]==args.version):
        raise ValueError("Need the frozen pilot10 and a distinct grant")
    frame = load_extension(args.version,args.manifest_sha256)
    source = provenance(args.version,args.manifest_sha256,frame)
    dest = root/("extension-"+source["panel_sha256"][:16])
    result = analyze(frame,dest,source,seed=911)
    comparison = compare(pilot,result)
    write(dest/"comparison.json",dict(reference=index["pilot10"],source=source,
          contrasts=comparison,description=describe(frame,consecutive(frame))))


if __name__=="__main__":
    main()
