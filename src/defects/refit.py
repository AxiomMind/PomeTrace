"""Build D3's separate joint fold_0 cache. No training, scoring or forecast export."""
import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from .bridge import _check_source, _check_versions, _joint_frame, _read_verified
from .d2_release import retained_keys
from .subspace import (NormalFrame, Scope, fingerprint, _fit_normal, parse_json, require,
                       tree, valid_sha, week_number)


BANK_SEED = 29
BANK_GROUPING = "origin_query_tree_v1"
APPROVALS = ("reviewed", "policies_confirmed", "fold_isolation_checked", "training_allowed",
             "refit_approved", "target_inference_allowed")
PROTOCOL = {"folds.json", "train_joint.jsonl", "targets_11_14.jsonl", "labels_template.jsonl"}


def _checked(path, pin):
    require(valid_sha(pin) and path.is_file() and path.resolve() == path.absolute(),
            f"Missing or redirected input: {path.name}")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, f"Digest mismatch: {path.name}")
    return raw


def _week(t):
    return f"week_{t:02d}"


def _check_sampling(plan, real):
    seed = plan.get("seed")
    require(type(seed) is int and seed >= 0 and (not real or seed == BANK_SEED),
            "Invalid normal bank seed")
    require(all(type(plan.get(k)) is int and plan[k] > 0 for k in ("rank", "per_fruit")),
            "Invalid normal bank sampling parameters")


def _plan(protocol, source, out, plan_sha256):
    plan = parse_json(_checked(source / "plan.json", plan_sha256))
    version = plan["version"]
    require(isinstance(version, str) and re.fullmatch("[A-Za-z0-9_-]+", version)
            and version == out.name and version != "b2-interface-only"
            and plan.get("refit_layout") == "joint_npz" and plan.get("final_variant") == "full",
            "Require a distinct version and joint_npz full refit")
    real = version != "synthetic"
    mode = "real" if real else "smoke"
    require(plan.get("mode", mode) == mode and plan.get("synthetic_bank") is (not real)
            and plan.get("normal_bank_allowed", False) is real
            and all(plan.get(flag) is real for flag in APPROVALS), "Missing or mixed approvals")
    # D2 locks this same manifest before any backtest. Its layout is independent of fold_0.
    layout = plan.get("layout", "legacy")
    require(layout in ("legacy", "a2"), "Invalid D2 backtest layout")
    if layout == "a2":
        folds = plan.get("folds", {})
        require(set(folds) == set("12345") and
                all(valid_sha(row.get(k)) for row in folds.values()
                    for k in ("index_sha256", "b2_sha256")), "Incomplete D2 index pins")
    _check_sampling(plan, real)
    require(set(plan["protocol"]) == PROTOCOL
            and set(plan["policies"]) == {"original.json", "candidate.json"}, "Incomplete pins")
    files = {name: _checked(protocol / name, pin) for name, pin in plan["protocol"].items()}
    if real:
        rows = list(map(parse_json, files["train_joint.jsonl"].splitlines()))
        require(len(rows) == 1296 and sum(w is not None for row in rows for w in row["target_weeks"]) == 4032,
                "Truncated D3 training protocol")
    policies = [(source / name, pin) for name, pin in plan["policies"].items()]
    raw = {p.name: _checked(p, pin) for p, pin in policies}
    _checked(source / "a1.json", plan["a1_sha256"])
    scope = Scope.for_refit(protocol, policies, plan["config_sha256"], a1_plan=source / "a1.json",
                            a1_plan_sha256=plan["a1_sha256"])
    raw["train.jsonl"] = _checked(source / "train.jsonl", plan["labels_sha256"])
    return plan, scope, files, raw


def _refit_scope(scope, plan):
    """Narrow development only. Preserve original policy pins, support and prediction cohort."""
    require(scope.fold == 0, "Expected independent refit scope")
    if "development_filter" not in plan:
        require("refit_windows_sha256" not in plan, "Missing refit development filter")
        return scope
    return replace(scope, permitted=retained_keys(scope, plan["development_filter"]))


def _supervision_pins(plan, scope, *, receipt=False):
    """D2/D3 consume the post-hold label panel, including fruit without a full window."""
    pins = dict(training_fruits=sorted({f for f, _ in scope.permitted}),
                training_keys_sha256=fingerprint(sorted(scope.permitted)),
                train_sha256=plan["labels_sha256"])
    for name, value in pins.items():
        if receipt or name in plan:
            require(plan.get(name) == value, f"Incorrect D3 supervision field: {name}")
    return pins


def _check_windows_pin(plan, development):
    if "development_filter" in plan:
        require(fingerprint(sorted(development)) == plan.get("refit_windows_sha256"),
                "Filtered refit windows disagree with plan")


def _windows(files, scope):
    """Mirror D3 approved_rows(training=True), including all non-null supervision weeks."""
    groups = parse_json(files["folds.json"])
    valid = {(r["fruit_id"], r["week"]) for r in
             map(parse_json, files["labels_template.jsonl"].splitlines())}
    seen, train = set(), []
    for row in map(parse_json, files["train_joint.jsonl"].splitlines()):
        f, t = row["fruit_id"], week_number(row["origin"])
        require(f not in scope.targets and 3 <= t < 10 and (f, t) not in seen
                and type(row["tree"]) is int and row["tree"] == tree(f)
                and type(row["fold"]) is int and 1 <= row["fold"] <= 5
                and tree(f) in groups[row["fold"]-1], "Invalid development origin or target leak")
        seen.add((f, t))
        history = [_week(i) for i in range(t-2, t+1)]
        future = [_week(i) if i <= 10 and (f, _week(i)) in valid else None
                  for i in range(t+1, t+5)]
        require(row["history"] == history and all((f, w) in valid for w in history)
                and any(future) and row["target_weeks"] == future, "Bad history or supervision")
        if all((f, w) in scope.permitted for w in history + future if w):
            train.append((f, t))
    require(train, "No eligible development windows")
    # No target histories or labels come from train_joint or an arbitrary user-provided list.
    return sorted(train), [(f, 10) for f in sorted(scope.targets)]


def _normal_masks(raw, scope, real):
    """Quality decisions are offsets in the A2 valid-patch sequence, before sampling."""
    labels, normal = set(), {}
    for r in map(parse_json, raw.splitlines()):
        key = r["fruit_id"], r["week"]
        scope.check(*key)
        require(key not in labels and r.get("reviewed") is True
                and r.get("training_allowed") is real and type(r.get("normal_eligible")) is bool
                and type(r["stage"]) is int and r["stage"] in (0, 1, 2)
                and type(r["scratch"]) is int and r["scratch"] in (0, 1),
                "Invalid, unreviewed or duplicate development label")
        labels.add(key)
        if r["normal_eligible"]:
            require(r["stage"] == r["scratch"] == 0, "Ineligible normal frame")
            # Older reviewed exports omit quality_status. A pending row cannot override its own hold.
            if real and "quality_status" in r:
                require(r["quality_status"] == "approved", "Normal frame quality not approved")
            blocked = r.get("excluded_patches", None if real else [])
            require(r.get("normal_bank_allowed", False) is real and isinstance(blocked, list)
                    and all(type(i) is int and i >= 0 for i in blocked)
                    and len(set(blocked)) == len(blocked), "Missing eligibility or bad patch exclusions")
            normal[key] = blocked
        elif "normal_bank_allowed" in r:
            require(type(r["normal_bank_allowed"]) is bool and (real or not r["normal_bank_allowed"]),
                    "Invalid normal bank permission")
    require(labels == scope.permitted and normal, "Missing development labels or empty bank")
    return normal


def _normal_keys(raw, scope, real):
    return set(_normal_masks(raw, scope, real))


def _quality_patches(x, blocked):
    if not blocked:
        return x
    require(max(blocked) < len(x) and len(blocked) < len(x), "Invalid quality exclusion")
    return np.delete(x, blocked, axis=0)


def _exclusions_pin(members, normal):
    return fingerprint([(f, w, normal[f, w]) for f, w in members])


def _check_use(row, real, role=None, *, normal=False):
    """Check source index (role=None) or one row. Missing mock flags are closed."""
    require(type(real) is bool and role in (None, "train", "inference")
            and not (normal and role == "inference"),
            "Invalid source role")
    train = real and role != "inference"
    infer = real and role != "train"
    bank = row.get("normal_bank_allowed", None if real else False)
    if role is None or normal:
        require(bank is real, "Missing or inconsistent bank permission")
    require(row.get("training_allowed", None if real else False) is train
            and row.get("target_inference_allowed", False) is infer
            and type(bank) is bool and (not bank or train)
            and row.get("evaluation_allowed", False) is False
            and row.get("scoring_allowed", False) is False
            and row.get("synthetic", not real) is (not real)
            and (row.get("purpose") not in ("synthetic", "verification_only", "review") if real
                 else row.get("purpose", "synthetic") == "synthetic"),
            "Incompatible fold_0 source permission")


def _sources(source, plan, scope, windows, normal):
    index = parse_json(_checked(source / "index.json", plan["index_sha256"]))
    _check_versions(index, scope)
    require(type(plan["synthetic_bank"]) is bool, "Invalid source mode")
    real = not plan["synthetic_bank"]
    _check_use(index, real)
    cfg = index["config"]
    require("inner_trees" not in cfg and cfg.get("revision") == "refit-v1"
            and cfg.get("synthetic") is plan["synthetic_bank"]
            and cfg.get("support_policy") == "training_tree_other_fruit_through_query_week",
            "Require dedicated refit features")
    required = {(f, _week(i)) for f, t in windows for i in range(t-2, t+1)} | normal
    entries = {}
    for r in index["entries"]:
        f, w = k = r["fruit_id"], r["week"]
        require(k in required and k not in entries, "Duplicate or unexpected refit frame")
        if f in scope.targets:
            require(8 <= week_number(w) <= 10, "Invalid target week")
            _check_source(r, scope, "inference")
        else:
            scope.check(f, w)
            _check_source(r, scope, "train")
        _check_use(r, real, r["role"], normal=k in normal)
        entries[k] = r
    require(entries.keys() == required, "Incomplete development or inference cache")
    return entries


def _groups(windows):
    """The query tree is excluded even for the prediction-only W10 windows."""
    groups = defaultdict(list)
    for f, t in windows:
        groups[t, tree(f)].append(f)
    return groups


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def _generate(dest, source, scope, plan, entries, normal, windows):
    banks, frames = {}, {}
    grants = {key: dict(fruit_id=key[0], week=key[1], role=r["role"], sha256=r["sha256"],
                        training_allowed=r.get("training_allowed", False),
                        normal_bank_allowed=r.get("normal_bank_allowed", False),
                        target_inference_allowed=r.get("target_inference_allowed", False))
              for key, r in entries.items()}
    groups = _groups(windows)
    for (t, held_tree), fruits in groups.items():
        through = t - 2
        context = replace(scope, origin=t)
        members = sorted((f, w) for f, w in normal
                         if tree(f) != held_tree and week_number(w) <= through)
        require(members and all(tree(f) == held_tree for f in fruits)
                and not any(f in scope.targets or f in fruits for f, _ in members),
                "No disjoint causal normal bank")
        normals = []
        for f, w in members:
            context.check(f, w)
            x, _ = _read_verified(source, entries[f, w], scope)
            grants[f, w]["valid_patches"] = len(x)
            x = _quality_patches(x, normal[f, w])
            normals.append(NormalFrame(f, w, 0, t, scope.config, x, 0, 0, True,
                                       plan["training_allowed"]))
        space = _fit_normal(normals, context, query_fruits=set(fruits) | scope.targets,
                           through=through, rank=plan["rank"], per_fruit=plan["per_fruit"],
                           seed=plan["seed"], synthetic_refit=plan["synthetic_bank"])
        del normals
        space.audit.update(synthetic=plan["synthetic_bank"], training_allowed=plan["training_allowed"],
                           excluded_tree=held_tree, index_sha256=plan["index_sha256"],
                           labels_sha256=plan["labels_sha256"],
                           exclusions_sha256=_exclusions_pin(members, normal))
        bank = fingerprint(space.audit)
        banks[bank] = dict(audit=space.audit, members=members)
        directory = dest / "fold_0" / _week(t)
        directory.mkdir(parents=True, exist_ok=True)
        for f in fruits:
            for i in range(t-2, t+1):
                w = _week(i)
                entry = entries[f, w]
                if f in scope.targets:
                    require(t == 10 and 8 <= i <= 10 and entry["role"] == "inference",
                            "Targets are prediction-only")
                else:
                    context.check(f, w)
                x, xy = _read_verified(source, entry, scope)
                last = max(week_number(r["week"]) for r in entry["support"])
                frame = _joint_frame(x, xy, fruit_id=f, week=w, support_max_week=last,
                                     scope=context, space=space, version=plan["version"])
                frame.update(role=entry["role"], synthetic_bank=plan["synthetic_bank"],
                             training_allowed=plan["training_allowed"] and entry["role"] == "train")
                path = directory / f"{f}__{w}.npz"
                with path.open("xb") as stream:
                    np.savez(stream, **frame)
                frames[path.relative_to(dest).as_posix()] = dict(
                    sha256=sha256(path.read_bytes()).hexdigest(), role=entry["role"],
                    source_sha256=entry["sha256"], bank_sha256=bank)
    require(len(banks) == len(groups), "Missing query-tree bank")
    require(len(frames) == 3 * len(windows)
            and sum(r["role"] == "inference" for r in frames.values()) == 51, "Incomplete export")
    _write(dest / "refit_audit.json", dict(frames=frames, banks=banks, grouping=BANK_GROUPING,
                                            sources=[grants[k] for k in sorted(grants)]))
    return sha256((dest / "refit_audit.json").read_bytes()).hexdigest()


def export_refit(*, protocol, source, out, plan_sha256):
    """Use independent pins. Stage on the same filesystem and publish only a complete new bundle."""
    protocol, source, out = map(Path, (protocol, source, out))
    require(not out.exists() and not out.is_symlink() and out.absolute() == out.resolve(),
            "Refusing existing or redirected destination")
    plan, scope, files, raw = _plan(protocol, source, out, plan_sha256)
    scope = _refit_scope(scope, plan)
    supervision = _supervision_pins(plan, scope)
    train, targets = _windows(files, scope)
    _check_windows_pin(plan, train)
    normal = _normal_masks(raw["train.jsonl"], scope, plan["training_allowed"])
    entries = _sources(source, plan, scope, train + targets, set(normal))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir(mode=0o700)
        audit = _generate(stage, source, scope, plan, entries, normal, train + targets)
        for name, data in raw.items():
            (stage / name).write_bytes(data)
        meta = dict(plan, **supervision, plan_sha256=plan_sha256, refit_audit_sha256=audit,
                    refit_windows=len(train), prediction_windows=len(targets))
        _write(stage / "manifest.json", meta)
        require(not out.exists() and not out.is_symlink(), "Output appeared during export")
        stage.rename(out)
    return meta


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "source", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    args = cli.parse_args()
    result = export_refit(**vars(args))
    print("joint_npz", result["refit_windows"], "development windows,",
          result["prediction_windows"], "inference windows")
    print("manifest SHA-256", sha256((args.out / "manifest.json").read_bytes()).hexdigest())
