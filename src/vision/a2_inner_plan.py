"""Offline W10 inner support planning. No image, feature or model access."""
import argparse
from collections import Counter
import hashlib
import json
import zipfile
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


def read_keys(raw, pin, candidates, *, affected_only):
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Independent key list digest mismatch")
    doc = json.loads(raw, object_pairs_hook=_unique)
    if (doc["schema"] != "a2-inner-w10-v1" or type(doc["cutoff"]) is not int or doc["cutoff"] != 10
            or doc["trees"] != list(INNER) or any(type(t) is not int for t in doc["trees"]) or not isinstance(doc["rows"], list)):
        raise ValueError("Wrong scope")
    selected = {}
    for row in doc["rows"]:
        f, x, w = row["fold"], row["fruit_id"], row["week"]
        _limits(f, 10)
        _tree(x)
        _week(w)
        key = f, x, w
        info = candidates.get(key)
        if (not info or (affected_only and not info["affected"]) or key in selected
                or row["role"] != info["role"]):
            raise ValueError("Unexpected, unchanged, repeated or misassigned frame")
        selected[key] = info
    return selected


def reconcile(raw, pin, candidates, target=TARGET):
    selected = read_keys(raw, pin, candidates, affected_only=True)
    if len(selected) != target:
        raise ValueError("Unexpected number of distinct fold-frame keys")
    return selected


def verify_sets(full, selected, splits):
    expected = {key: info for key, info in full.items() if info["affected"]}
    if expected != selected:
        raise ValueError("Affected set differs from recomputed full scope")
    if set(splits) != set(range(1, 6)):
        raise ValueError("Require five splits including empty folds")
    for f, subset in splits.items():
        if subset != {k: v for k, v in selected.items() if k[0] == f}:
            raise ValueError("Fold split mismatch")


def check_bundle(paths, candidates):
    package, complete, pins_path = map(Path, paths)
    partial = "A2-inner-W10-1124.json"
    names = {partial, "README.txt", *(f"fold_{i}.json" for i in range(1, 6))}
    pairs = [line.split() for line in pins_path.read_text("utf-8-sig").splitlines() if line.strip()]
    pins = {name: pin for pin, name in pairs}
    if len(pairs) != 9 or set(pins) != names | {package.name, complete.name}:
        raise ValueError("Missing or duplicate digest")
    with package.open("rb") as stream:
        if hashlib.sha256(stream.read()).hexdigest() != pins[package.name]:
            raise ValueError("Package digest mismatch")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            if len(archive.namelist()) != len(names) or set(archive.namelist()) != names:
                raise ValueError("Unexpected package members")
            if hashlib.sha256(archive.read("README.txt")).hexdigest() != pins["README.txt"]:
                raise ValueError("README digest mismatch")
            full = read_keys(complete.read_bytes(), pins[complete.name], candidates, affected_only=False)
            selected = reconcile(archive.read(partial), pins[partial], candidates)
            splits = {}
            for fold in range(1, 6):
                name = f"fold_{fold}.json"
                splits[fold] = read_keys(archive.read(name), pins[name], candidates, affected_only=True)
    verify_sets(full, selected, splits)
    # Locked to the H38 handoff. Revalidate totals when the protocol changes.
    expected = [(405,315,90), (514,227,54), (540,155,21), (532,0,0), (491,227,35)]
    for f, (count, train, val) in enumerate(expected, 1):
        by_role = Counter(row["role"] for row in splits[f].values())
        if (sum(k[0] == f for k in full) != count or by_role["inner_train"] != train
                or by_role["inner_val"] != val):
            raise ValueError("H38 fold total or role count mismatch")
    return full, selected, pins[partial], pins[complete.name]


def plan(policies, manifest=None, bundle=None):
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
    if manifest and bundle:
        raise ValueError("Choose one scope input")
    full, selected, pin, full_pin = {}, {}, None, None
    if bundle:
        full, selected, pin, full_pin = check_bundle(bundle, candidates)
    elif manifest:
        pin = manifest[1]
        selected = reconcile(Path(manifest[0]).read_bytes(), pin, candidates)
    summary = []
    for fold, tree in enumerate(INNER, 1):
        rows = [r for k, r in candidates.items() if k[0] == fold]
        affected = Counter(r["role"] for r in rows if r["affected"])
        jobs = [[x, w, r] for (f, x, w), r in sorted(selected.items()) if f == fold]
        digest = config_digest(dict(fold=fold, tree=tree, scope=scopes[fold-1], jobs=jobs))
        summary.append(dict(fold=fold, tree=tree, outer_frames=len(rows),
                            affected=dict(affected), planned_frames=len(jobs) if pin else None,
                            full_frames=sum(k[0] == fold for k in full) if bundle else None,
                            planned_roles=dict(Counter(r["role"] for _, _, r in jobs)),
                            plan_id=digest if jobs else None))
    return dict(mode="metadata_only", folds=summary, target_frames=TARGET,
                manifest_sha256=pin, full_sha256=full_pin,
                projected_gib=round(TARGET * BYTES / GIB, 3),
                estimated_minutes=[round(TARGET * t / 60, 1) for t in (SECONDS, PILOT_SECONDS)],
                extraction_allowed=False, training_allowed=False, publication_allowed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_args(parser)
    parser.add_argument("--manifest", nargs=2, metavar=("FILE", "SHA256"))
    parser.add_argument("--bundle", nargs=3, metavar=("ZIP", "FULL_JSON", "PINS"))
    args = parser.parse_args()
    print(json.dumps(plan(args.policy, args.manifest, args.bundle), indent=2))
