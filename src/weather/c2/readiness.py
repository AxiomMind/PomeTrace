"""Local aggregate coverage and matched-sample sensitivity for granted C2 panels."""
from collections import Counter
import numpy as np

from .data import FIELDS
from .stability import pairs_for, select


def size(panel):
    return dict(n=len(panel), trees=int(panel.tree.nunique()), fruits=int(panel.fruit.nunique()),
                weeks=int(panel.week.nunique()))


def coverage(frame, *, expected_rows=None, expected_fruits=None):
    """No stage values, identifiers, effect estimates or model runs in the output."""
    if (frame.empty or frame.duplicated(["fruit","week"]).any()
            or frame[["fruit","tree","week","stage"]].isna().any().any()
            or not frame.stage.isin([0,1,2]).all() or not frame.tree.isin(range(1,11)).all()
            or (frame.groupby("fruit").tree.nunique()!=1).any()
            or set(frame.week)!=set(range(1,11))):
        raise ValueError("Require reviewed unique fruit-weeks and a matched ten-week calendar")
    panel = size(frame)
    for expected,n in ((expected_rows,panel["n"]),(expected_fruits,panel["fruits"])):
        if expected is not None and (type(expected) is not int or expected!=n):
            raise ValueError("Counts disagree with the independent delivery note")
    pairs = pairs_for(frame)
    keys = set(zip(frame.fruit,frame.week))
    expected = {(fid,t) for fid,t in keys if (fid,t-1) in keys}
    if set(zip(pairs.fruit,pairs.week))!=expected or len(pairs)!=len(expected):
        raise ValueError("Nonconsecutive or duplicated pair")
    weekly = []
    for t in range(1,11):
        cur = frame[frame.week==t]
        joint = pairs[pairs.week==t]
        weekly.append(dict(week=t, **size(cur), adjacent=len(joint),
                           missing={f:int(cur[f].isna().sum()) for f in FIELDS}))
    factors = {}
    for f in FIELDS:
        now = pairs[f].notna()
        lag = pairs[f+"_lag"].notna()
        selected = select(pairs,f,"now")
        prev = select(pairs,f,"lagparts")
        if not selected[["fruit","week"]].equals(prev[["fruit","week"]]):
            raise ValueError("Lag and concurrent cohorts differ")
        lost = []
        for t in range(1,11):
            omit = selected[~selected.week.isin([t,t+1])]
            lost.append(dict(omitted=t, removed=len(selected)-len(omit), **size(omit)))
        factors[f] = dict(eligible=size(selected), current_only=int((now&~lag).sum()),
                          previous_only=int((lag&~now).sum()), neither=int((~now&~lag).sum()),
                          by_response_week=[int((selected.week==t).sum()) for t in range(2,11)],
                          varying_weeks=int((selected.groupby("week")[f].nunique()>1).sum()),
                          lag_varying_weeks=int((prev.groupby("week")[f+"_lag"].nunique()>1).sum()),
                          drop_week=lost)
    common = pairs.dropna(subset=[f+s for f in FIELDS for s in ("","_lag")])
    return dict(panel=panel,pairs=size(pairs),weekly=weekly,factors=factors,common=size(common),
                nonconsecutive_gaps=len(frame)-panel["fruits"]-len(pairs),
                pairs_sufficient=bool(pairs.tree.nunique()>=2 and pairs.week.nunique()>=2))


def converted(fit, term, reference_sd):
    """Convert standardized log-odds to a fixed unit, never rescale odds ratios."""
    scale = fit["design"]["sd"][term]
    v = np.asarray(fit["intervals"][term],dtype=float)
    if (not np.isfinite([scale,reference_sd]).all() or min(scale,reference_sd)<=0
            or v.shape!=(3,) or not np.isfinite(v).all() or not v[0]<=v[1]<=v[2]):
        raise ValueError("Non-comparable posterior summary")
    out = v*(reference_sd/scale)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite rescaled coefficient")
    return out.tolist()


def deletion_stability(report, factor, mode, term, reference_sd):
    """Keep unestimable weeks visible. Calendar t omission also removes t+1 responses."""
    if not report["config"].get("omit"):
        return None
    values, invalid, failed = [], [], Counter()
    for t in report["config"]["weeks"]:
        fit = report["fits"][f"{factor}/{mode}/{t}"]
        if fit.get("reason"):
            invalid.append(t)
            failed[fit["reason"]]+=1
            continue
        values.append(converted(fit,term,reference_sd))
    return dict(attempted=len(report["config"]["weeks"]),valid=len(values),
                omitted_unavailable=invalid,failures=dict(failed),
                negative=sum(v[2]<0 for v in values),positive=sum(v[0]>0 for v in values),
                spans_zero=sum(v[0]<=0<=v[2] for v in values),
                median_range=[min(v[1] for v in values),max(v[1] for v in values)] if values else None)
