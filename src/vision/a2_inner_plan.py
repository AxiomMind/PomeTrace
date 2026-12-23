"""Offline W10 inner support planning. No image, feature or model access."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .a2_allowlist import _unique
from .a2_archive_plan import BYTES, GIB
from .a2_fold import ROOT, add_policy_args, config_digest, load_scope, support_keys
from .a2_plan import _limits, _tree, _week
from .a2_schedule import PILOT_SECONDS, SECONDS

INNER = (9, 6, 10, 7, 8)
TARGET = 1124


def inspect_frame(frozen, fold, fruit, week, held):
    _limits(fold, 10)
    tree = INNER[fold - 1]
    if tree in held or _tree(fruit) in held or _week(week) > 10:
        raise ValueError("Outer holdout or future frame")
    refs = support_keys(frozen, fold, 10, fruit, week)
    keep = []
    for key in refs:
        w, fid = key.split("__")
        source = _tree(fid)
        if source in held or fid == fruit or _week(w) > _week(week):
            raise ValueError("Invalid support")
        if source != tree:
            keep.append(key)
    if not keep or len(set(refs)) != len(refs):
        raise ValueError("Missing or duplicate support after isolation")
    return dict(role="inner_val" if _tree(fruit) == tree else "inner_train",
                affected=keep != refs, support=keep)


def reconcile(raw, pin, candidates, target=TARGET):
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Independent key list digest mismatch")
    doc = json.loads(raw, object_pairs_hook=_unique)
    if (doc["schema"] != "a2-inner-w10-v1" or doc["cutoff"] != 10
            or doc["trees"] != list(INNER) or not isinstance(doc["rows"], list)):
        raise ValueError("Wrong scope")
    selected = {}
    for row in doc["rows"]:
        f, x, w = row["fold"], row["fruit_id"], row["week"]
        _limits(f, 10)
        key = f, x, w
        info = candidates.get(key)
        if (not info or not info["affected"] or key in selected
                or row["role"] != info["role"]):
            raise ValueError("Unexpected, unchanged, repeated or misassigned frame")
        selected[key] = info
    if len(selected) != target:
        raise ValueError("Unexpected number of distinct fold-frame keys")
    return selected


def plan(policies, manifest=None):
    raw = (ROOT / "local/a1/frozen.json").read_bytes()
    frozen = json.loads(raw, object_pairs_hook=_unique)
    groups = json.loads((ROOT / "protocol/folds.json").read_bytes())
    candidates = {}
    scopes = []
    for fold, held in enumerate(groups, 1):
        scope = load_scope(ROOT, policies, fold=fold, cutoff=10)
        if scope.frozen_sha256 != hashlib.sha256(raw).hexdigest():
            raise ValueError("Frozen source changed")
        scopes.append(scope.digest)
        for fruit, week in sorted(scope.permitted):
            candidates[fold, fruit, week] = inspect_frame(frozen, fold, fruit, week, held)
    selected = reconcile(Path(manifest[0]).read_bytes(), manifest[1], candidates) if manifest else {}
    summary = []
    for fold, tree in enumerate(INNER, 1):
        rows = [r for k, r in candidates.items() if k[0] == fold]
        affected = Counter(r["role"] for r in rows if r["affected"])
        jobs = [[x, w, r] for (f, x, w), r in sorted(selected.items()) if f == fold]
        digest = config_digest(dict(fold=fold, tree=tree, scope=scopes[fold-1], jobs=jobs))
        summary.append(dict(fold=fold, tree=tree, outer_frames=len(rows),
                            affected=dict(affected), planned_frames=len(jobs) if manifest else None,
                            plan_id=digest if jobs else None))
    return dict(mode="metadata_only", folds=summary, target_frames=TARGET,
                manifest_sha256=manifest[1] if manifest else None,
                projected_gib=round(TARGET * BYTES / GIB, 3),
                estimated_minutes=[round(TARGET * t / 60, 1) for t in (SECONDS, PILOT_SECONDS)],
                extraction_allowed=False, training_allowed=False, publication_allowed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_args(parser)
    parser.add_argument("--manifest", nargs=2, metavar=("FILE", "SHA256"))
    args = parser.parse_args()
    print(json.dumps(plan(args.policy, args.manifest), indent=2))
