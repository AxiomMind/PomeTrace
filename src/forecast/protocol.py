"""Frozen week-10 experiment. Keep target lookups separate from inference inputs."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WEATHER = ("temp", "rh", "precip_rate", "solar_rad")


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def week(t):
    return f"week_{t:02d}"


def history_keys(row):
    t = int(row["origin"][-2:])
    expected = [week(i) for i in range(t - 2, t + 1)]
    if not 3 <= t <= 10 or row["origin"] != week(t) or row["history"] != expected:
        raise ValueError("Expected exactly three consecutive weeks ending at origin <= 10")
    return [(row["fruit_id"], w) for w in expected]


def load_protocol(base=ROOT / "protocol"):
    groups = json.loads((base / "folds.json").read_text(encoding="utf8"))
    if sorted(map(len, groups)) != [2] * 5 or sorted(sum(groups, [])) != list(range(1, 11)):
        raise ValueError("Expected five disjoint pairs of trees")
    images = {(r["fruit_id"], r["week"]) for r in read_rows(base / "labels_template.jsonl")}
    splits = []
    for name, count, total in (("train_joint", 1296, 4032), ("test_joint", 183, 708)):
        rows = read_rows(base / (name + ".jsonl"))
        if len(rows) != count or len({(r["fruit_id"], r["origin"]) for r in rows}) != count:
            raise ValueError(f"Missing or duplicate origins in {name}")
        for r in rows:
            fid, tree, fold = r["fruit_id"], r["tree"], r["fold"]
            if tree != int(fid.split("_")[0]) or not 1 <= fold <= 5 or tree not in groups[fold-1]:
                raise ValueError("Tree assignment disagrees with folds.json")
            if not set(history_keys(r)) <= images:
                raise ValueError("History contains unavailable images")
            t = int(r["origin"][-2:])
            if (name == "test_joint") != (t == 10):
                raise ValueError("Only backtests may start at week 10")
            cutoff = 14 if t == 10 else 10
            expected = [week(i) if i <= cutoff and (fid, week(i)) in images else None
                        for i in range(t + 1, t + 5)]
            if not any(expected) or r["target_weeks"] != expected:
                raise ValueError("Invalid target mask or time leakage")
        if sum(bool(w) for r in rows for w in r["target_weeks"]) != total:
            raise ValueError("Target count changed")
        splits.append(rows)

    keys = read_rows(base / "targets_11_14.jsonl")
    ids = {r["fruit_id"] for r in keys}
    expected = {(fid, week(t)) for fid in ids for t in range(11, 15)}
    if (len(ids) != 17 or len(keys) != 68 or ids.intersection(k for k, _ in images)
            or {(r["fruit_id"], r["week"]) for r in keys} != expected):
        raise ValueError("Invalid external targets or overlap with attachment 1")
    return groups, *splits, keys


def split_fold(train, test, fold):
    fit = [r for r in train if r["fold"] != fold]
    holdout = [r for r in test if r["fold"] == fold]
    fit_trees = {r["tree"] for r in fit}
    held_trees = {r["tree"] for r in holdout}
    if len(fit_trees) != 8 or len(held_trees) != 2 or fit_trees & held_trees:
        raise ValueError("Invalid leave-two-trees-out split")
    return fit, holdout


def weather_index(rows):
    index = {}
    for r in rows:
        key = (r["fruit_id"], r["week"])
        if key in index:
            raise ValueError("Duplicate fruit-week weather observation")
        index[key] = [r[k] for k in WEATHER]
    return index


def weather_batches(fit, holdout, weather):
    """Fit once per fold on unique training history keys. Missing cells remain NaN."""
    train_keys = [history_keys(r) for r in fit]
    test_keys = [history_keys(r) for r in holdout]
    unique = sorted({k for row in train_keys for k in row})
    ref = np.asarray([weather[k] for k in unique], dtype=float)
    mean, std = np.nanmean(ref, axis=0), np.nanstd(ref, axis=0)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Non-finite statistics or entirely missing training feature")

    def transform(batch):
        raw = np.asarray([[weather[k] for k in row] for row in batch], dtype=float)
        return ((raw - mean) / np.where(std == 0, 1, std)).astype(np.float32)

    return transform(train_keys), transform(test_keys)


def target_matrix(rows, stages):
    """Use only for fitting or scoring. stages maps (fruit_id, week) to 0/1/2 or -1."""
    return np.asarray([[stages.get((r["fruit_id"], w), -1) if w else -1
                        for w in r["target_weeks"]] for r in rows])
