"""Task-one OOF analysis only. Independent scoring permission, never a delivery grant."""
import argparse
import json
from pathlib import Path
import re
from statistics import fmean

from .a3 import FLAGS, FOLD, ROOT, score, scratch_errors
from .a3_delivery import sha, unique
from .a3_sheet_check import scope


def pinned(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError("digest mismatch")
    return json.loads(raw, object_pairs_hook=unique)


def index(rows):
    result = {}
    for row in rows:
        key = row["week"], row["fruit_id"]
        if (key in result or not re.fullmatch(r"week_(?:0[1-9]|1[0-4])", key[0])
                or not re.fullmatch(r"(?:[1-9]|10)_[1-9][0-9]*", key[1])
                or row.get("synthetic", False) is not False or row.get("example_only", False) is not False):
            raise ValueError("invalid, duplicated or simulated observation")
        result[key] = row
    if not result:
        raise ValueError("empty observations")
    return result


def authorized_rows(predictions, labels, keys, method, seed):
    """One method and seed per file. Never treat corrections as model predictions."""
    pred, truth = index(predictions), index(labels)
    if pred.keys() != truth.keys() or not pred.keys() <= keys:
        raise ValueError("OOF and approved scoring keys must match exactly")
    result = []
    for key, p in pred.items():
        y = truth[key]
        tree = int(key[1].split("_")[0])
        week = int(key[0][-2:])
        if (p.get("role", "eval") != "eval" or p["method"] != method
                or type(p["seed"]) is not int or p["seed"] != seed
                or type(p["fold"]) is not int or p["fold"] != FOLD[tree]
                or type(p["cutoff"]) is not int or p["cutoff"] != week
                or type(p["is_pilot"]) is not bool
                or y["scoring_allowed"] is not True or y["reviewed"] is not True
                or y["time_verified"] is not True or y["synthetic"] is not False
                or type(y["input_max_week"]) is not int or not 1 <= y["input_max_week"] <= week):
            raise ValueError("missing permission, mixed run or non-causal input")
        if (any(type(stage) is not int or stage not in range(3) for stage in (y["stage"], p["pred"]))
                or type(p.get("stage", -1)) is not int or p.get("stage", -1) not in (-1, y["stage"])
                or any(y.get(flag) is not None and type(y[flag]) is not bool
                       for flag in (*FLAGS, "rule_selection"))):
            raise ValueError("invalid stage, inconsistent truth or ambiguous flag")
        result.append(dict(week=key[0], fruit_id=key[1], tree=tree, fold=p["fold"],
                           truth=y["stage"], auto=p["pred"], is_pilot=p["is_pilot"],
                           **{k: y.get(k) for k in (*FLAGS, "rule_selection")}))
    return result


def summarize(rows):
    def subset(name, value):
        return score([r for r in rows if r[name] == value])

    trees = {tree: subset("tree", tree) for tree in FOLD}
    folds = {fold: subset("fold", fold) for fold in range(1, 6)}
    result = dict(overall=score(rows), trees=trees, folds=folds,
                  pilot=subset("is_pilot", True), non_pilot=subset("is_pilot", False),
                  outside_rule_selection=subset("rule_selection", False),
                  unknown_rule_selection=subset("rule_selection", None),
                  groups={k: subset(k, True) for k in FLAGS})
    for field in ("macro_f1", "onset_recall"):
        available = [t[field] for t in trees.values() if t[field] is not None]
        result["tree_mean_"+field] = dict(value=fmean(available) if available else None,
                                          contributing_trees=len(available), possible_trees=len(trees))
    result.update(scratch_errors(rows))
    return result


def run(approval, pin, oof, labels, version):
    grant = pinned(approval, pin)
    if (grant.get("approved") is not True or grant.get("purpose") != "task1_oof_scoring" or grant.get("scoring_allowed") is not True
            or grant.get("synthetic") is not False or not isinstance(grant.get("method"), str)
            or not grant["method"].strip() or type(grant.get("seed")) is not int
            or not re.fullmatch("[A-Za-z0-9_-]{1,64}", version)):
        raise ValueError("no matching task-one scoring permission")
    protocol = ROOT/"protocol"
    for name in ("folds.json", "labels_template.jsonl", "issues.jsonl"):
        if sha((protocol/name).read_bytes()) != grant[name]:
            raise ValueError("protocol changed")
    rows = authorized_rows(pinned(oof, grant["oof_sha256"]), pinned(labels, grant["labels_sha256"]),
                           scope(protocol), grant["method"], grant["seed"])
    result = dict(summarize(rows), approval_sha256=pin, method=grant["method"], seed=grant["seed"])
    folder = ROOT/"local"/"a3-errors"/version
    if folder.resolve() != folder:
        raise ValueError("redirected output")
    folder.mkdir(parents=True, exist_ok=False)
    for name, value in (("summary", result), ("errors", [r for r in rows if r["truth"] != r["auto"]])):
        with (folder/(name+".json")).open("x", encoding="utf8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("approval", "oof", "labels"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    print(run(args.approval, args.sha256, args.oof, args.labels, args.version))
