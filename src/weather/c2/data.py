"""Prepare the pilot panel without reading anyone's annotations."""
from collections import Counter
import json
import random

import numpy as np
import pandas as pd

from ..history import FIELDS, ROOT, fruit_id, week_number


def rows(path):
    with path.open(encoding="utf-8-sig") as src:
        for line in src:
            yield json.loads(line)


def pilot_weather(root=ROOT):
    # Pilot fruit are excluded from B's blind-test and local-annotation pools.
    plan = []
    images = set()
    for r in rows(root / "protocol/labels_template.jsonl"):
        key = fruit_id(r["fruit_id"]), week_number(r["week"])
        if key in images:
            raise ValueError("试标范围核验失败，模板含重复的果实周")
        images.add(key)
        if r["co_review"] is not None:
            if r["co_review"] not in ("A", "B", "C", "D"):
                raise ValueError("复标人员不符")
            plan.append(key)
    ids = {k for k, _ in plan}
    trees = Counter(int(k.split("_")[0]) for k in ids)
    expected = {(k, t) for k in ids for t in range(1, 15)}
    if (trees != Counter({i: 2 for i in range(1, 11)}) or len(plan) != 280
            or set(plan) != expected):
        raise ValueError("首轮试标范围不符，必须每棵树 2 颗、每颗 14 周")
    # Recreate make_protocol.py's seed-21 selection. Counts alone cannot catch
    # replacement by another complete fruit on the same tree.
    counts = Counter(k for k, _ in images)
    rng = random.Random(21)
    for tree in range(1, 11):
        candidates = sorted(k for k, n in counts.items()
                            if n == 14 and int(k.split("_")[0]) == tree)
        if not set(rng.sample(candidates, 2)) <= ids:
            raise ValueError("试标名单与冻结抽样不符")
    targets = [(fruit_id(r["fruit_id"]), week_number(r["week"]))
               for r in rows(root / "protocol/targets_11_14.jsonl")]
    target_ids = {k for k, _ in targets}
    if target_ids & set(counts):
        raise ValueError("试标果与待预测果重叠")
    if (len(target_ids) != 17 or len(targets) != 68
            or set(targets) != {(k, t) for k in target_ids for t in range(11, 15)}):
        raise ValueError("待预测果清单缺失或重复")
    weather = {}
    for r in rows(root / "local/weather_all.jsonl"):
        if r["fruit_id"] not in ids:
            continue
        key = r["fruit_id"], week_number(r["week"])
        if key in weather:
            raise ValueError("试标果气象键重复")
        values = [r.get(f) for f in FIELDS]
        if any(f not in r for f in FIELDS) or any(
                v is not None and (type(v) not in (float, int) or not np.isfinite(v))
                for v in values):
            raise ValueError("气象字段必须存在且为有限数值或 null")
        weather[key] = [np.nan if v is None else float(v) for v in values]
    if set(weather) != expected:
        raise ValueError("试标果天气缺周")
    frame = pd.DataFrame([(k, int(k.split("_")[0]), t, *weather[k, t])
                          for k, t in sorted(expected)],
                         columns=["fruit", "tree", "week", *FIELDS])
    return frame


def simulate(frame, seed):
    """No weather term in the label generator. Mask four interior observations."""
    rng = np.random.default_rng(seed)
    out = frame.sort_values(["fruit", "week"]).reset_index(drop=True).copy()
    tree_effect = {t: rng.normal(0, .35) for t in out.tree.unique()}
    stages = []
    for _, group in out.groupby("fruit", sort=False):
        offset = tree_effect[group.tree.iloc[0]] + rng.normal(0, .45)
        last = 1
        for t in group.week:
            z = offset + .14*(t-7.5) + .65*(last-1) + rng.logistic()
            last = int(z > -1) + int(z > 1)
            stages.append(last)
    out["stage"] = np.asarray(stages, float)
    for k in rng.choice(out.fruit.unique(), 4, replace=False):
        out.loc[(out.fruit == k) & (out.week == rng.integers(2, 14)), "stage"] = np.nan
    return out


def consecutive(frame):
    """A lag means calendar t-1, never the previous surviving observation."""
    if frame.duplicated(["fruit", "week"]).any():
        raise ValueError("重复果实周")
    if not frame.stage.dropna().isin([0, 1, 2]).all():
        raise ValueError("阶段应为 0/1/2 或缺测")
    # Define exposure before looking at the outcome or demanding a valid lag.
    medians = frame.groupby("week")[list(FIELDS)].transform("median")
    current = frame.join(medians.add_suffix("_median"))
    prev = frame.copy()
    prev["week"] += 1
    pairs = current.merge(prev, on=["fruit", "tree", "week"], how="inner",
                        validate="one_to_one", suffixes=("", "_lag"))
    return pairs.dropna(subset=["stage", "stage_lag"]).reset_index(drop=True)


def describe(frame, pairs):
    weeks = []
    for t in range(1, 15):
        state = frame.loc[frame.week == t, "stage"].dropna()
        p = pairs[pairs.week == t]
        count = [int((state == c).sum()) for c in range(3)]
        worse = int((p.stage > p.stage_lag).sum())
        weeks.append(dict(week=t, n=len(state), counts=count,
                          shares=[v/len(state) for v in count] if len(state) else [None]*3,
                          paired=len(p), worse=worse, rate=worse/len(p) if len(p) else None))
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (pairs.stage_lag.astype(int), pairs.stage.astype(int)), 1)
    return dict(weekly=weeks, transitions=matrix.tolist(), transition_prob=[
        (row/row.sum()).tolist() if row.sum() else [None]*3 for row in matrix])


def panel_for(pairs, factor, omit=None, complete=False):
    p = pairs.dropna(subset=[factor, factor+"_lag"]).copy()
    if complete:
        p = p[p.groupby("fruit").week.transform("nunique") == 13].copy()
    if omit is not None:
        p = p[~p.week.isin([omit, omit+1])].copy()
    if p.empty:
        raise ValueError("无可比果实周")
    p["between"] = p[factor+"_median"]
    p["within"] = p[factor] - p.between
    return p.reset_index(drop=True)


class Unidentifiable(ValueError):
    """An explicit NA is preferable to fitting a prior-only weather term."""


def design(p, spec, factor):
    cols = {
        1: ["week"], 2: ["week", "stage_lag"],
        3: ["week", "stage_lag", factor],
        4: ["week", "stage_lag", factor+"_lag"],
        5: ["week", "stage_lag", "between", "within"],
    }[spec]
    raw = p[cols].to_numpy(dtype=float)
    sd = raw.std(axis=0)
    if not np.isfinite(raw).all():
        raise ValueError("设计矩阵仍有缺失或非有限数")
    if (sd < 1e-10).any():
        raise Unidentifiable("无变异列 " + ", ".join(c for c,s in zip(cols,sd) if s < 1e-10))
    x = (raw - raw.mean(axis=0))/sd
    if np.linalg.matrix_rank(x) < len(cols):
        raise Unidentifiable("设计矩阵秩不足")
    corr = np.atleast_2d(np.corrcoef(x.T))
    diag = dict(max_abs_r=float(np.abs(corr - np.eye(len(cols))).max()),
                condition=float(np.linalg.cond(x)), sd=dict(zip(cols, sd.tolist())))
    return x, cols, diag
