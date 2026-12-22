"""Aggregate drafts for paper Tables 3 and 4. Never touch the manuscript or load labels."""
import csv

from .contrast_plot import FACTORS, index
from .data import FIELDS
from .readiness import converted


def interval(prefix, values):
    return {f"{prefix}_{name}":value for name,value in
            zip(("lo95","median","hi95"),values if values is not None else [None]*3,strict=True)}


def direction(row):
    """How often does a valid deletion interval lie strictly on the original median's side?"""
    if row.get("reason"):
        return None,None,None,row["reason"]
    deletion = row["extension_omit"]
    if not deletion or deletion["attempted"]!=10:
        raise ValueError("Ten leave-week-out attempts required")
    valid = deletion["valid"]
    pos,neg,zero = (deletion[k] for k in ("positive","negative","spans_zero"))
    if (any(type(v) is not int or v<0 for v in (pos,neg,zero,valid))
            or pos+neg+zero!=valid or valid+len(deletion["omitted_unavailable"])!=10):
        raise ValueError("Deletion counts disagree")
    median = row["extension_on_pilot_sd"][1]
    if not valid or median==0:
        return None,valid,10,"no valid deletions" if not valid else "zero reference direction"
    return pos if median>0 else neg,valid,10,None


def assemble(terms, result, coverage, *, simulated):
    cfg = result["config"]
    mode = "SIMULATED" if simulated else "DRAFT"
    if (type(simulated) is not bool or cfg["source"].get("simulated",False) is not simulated
            or result["complete"] is not True or cfg["omit"] is not True
            or cfg["weeks"]!=list(range(1,11)) or cfg["rows"]!=coverage["panel"]["n"]
            or cfg["fruits"]!=coverage["panel"]["fruits"]):
        raise ValueError("Incompatible source, calendar or coverage for the paper tables")
    idx = index(terms)
    table3,table4 = [],[]
    for f in FIELDS:
        details = coverage["factors"][f]
        expected = details["eligible"]
        split = dict(mode=mode,factor=FACTORS[f],pairs=expected["n"],
                     trees=expected["trees"],fruits=expected["fruits"],
                     varying_weeks=details["varying_weeks"],
                     lag_varying_weeks=details["lag_varying_weeks"])
        for timing,key,term,parts in [("同期","now",f,"parts"),("滞后","lag",f+"_lag","lagparts")]:
            r = idx[f,key,term]
            a,b = r["effective"]
            fit = result["fits"][f"{f}/{parts}/0"]
            for size in (b,fit):
                if any(size[k]!=expected["n" if k=="pairs" else k]
                       for k in ("pairs","fruits","trees","weeks")):
                    raise ValueError("Cohort mismatch in matched designs")
            stable,valid,total,reason = direction(r)
            table3.append(dict(mode=mode,factor=FACTORS[f],timing=timing,
                pilot_pairs=a["pairs"],extension_pairs=b["pairs"],
                reference_sd=r.get("reference_sd"),**interval("pilot",r.get("pilot")),
                **interval("extension_on_pilot_sd",r.get("extension_on_pilot_sd")),
                same_direction=stable,valid_deletions=valid,attempted=total,reason=reason))
            # Table 4 describes the extension alone, even if the pilot term is unidentified.
            split[parts+"_reason"] = fit.get("reason")
            for col in ("between","within"):
                value = None if fit.get("reason") else converted(fit,col,fit["design"]["sd"][col])
                split.update(interval(parts+"_"+col,value))
        table4.append(split)
    return table3,table4


def export(out, terms, result, coverage, *, simulated):
    tables = assemble(terms,result,coverage,simulated=simulated)
    for n,rows in enumerate(tables,3):
        with (out/f"{rows[0]['mode']}-table{n}.csv").open("w",encoding="utf-8-sig",newline="") as fp:
            writer = csv.DictWriter(fp,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
