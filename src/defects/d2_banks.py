"""Group D2 windows by origin and excluded tree. No access to outer labels."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from .bridge import _read_verified
from .d2_residuals import _source, at_origin
from .refit import _checked, _normal_keys
from .subspace import NormalFrame, fingerprint, fit_normal, parse_json, require, tree, valid_sha, week_number


def bank_groups(scope, windows, candidates, *, inner_trees, evaluation_keys=frozenset()):
    """Plan only. Candidate keys alone never grant access to a feature or a label."""
    require(at_origin(scope, 10) == scope, "Invalid W10 scope")
    inner_trees = tuple(inner_trees)
    require(all(type(i) is int and 1 <= i <= 10 and i not in scope.held for i in inner_trees),
            "Invalid inner validation trees")
    excluded = frozenset(inner_trees)
    require(isinstance(evaluation_keys, (set, frozenset))
            and evaluation_keys <= scope.held_candidates, "Unapproved evaluation keys")
    keys = set(candidates)
    require(keys and keys <= scope.permitted, "Out-of-scope normal candidates")
    seen, held = set(), set()
    grouped = defaultdict(set)
    for fid, t in windows:
        require(type(t) is int and 3 <= t <= 10 and (fid, t) not in seen
                and fid not in scope.targets, "Invalid, duplicate or target window")
        seen.add((fid, t))
        history = {(fid, f"week_{w:02d}") for w in range(t - 2, t + 1)}
        if t == 10:
            require(tree(fid) in scope.held and history <= evaluation_keys,
                    "W10 requires separately approved held history")
            held.update(history)
            group = t, None
        else:
            require(history <= scope.permitted and tree(fid) not in scope.held,
                    "Missing or forbidden development history")
            group = t, tree(fid)
        grouped[group].add(fid)
    require(grouped and held == evaluation_keys, "Empty plan or unexpected evaluation keys")
    groups = {}
    for (t, q), queries in sorted(grouped.items()):
        members = sorted((f, w) for f, w in keys if tree(f) != q and tree(f) not in excluded
                         and week_number(w) <= t - 2)
        require(members and all(f not in queries for f, _ in members),
                "No disjoint causal normal bank")
        groups[t, q] = (frozenset(queries), members)
    return groups


def build_banks(*, source, scope, plan_file, plan_sha256, labels_file):
    """Fit only a separately approved plan. Return banks keyed as export_residuals expects."""
    plan = parse_json(_checked(Path(plan_file), plan_sha256))
    require(plan.get("schema") == "b2-d2-banks-v1"
            and type(plan.get("fold")) is int and plan["fold"] == scope.fold
            and plan.get("allowlist_sha256") == scope.allowlist_sha256
            and all(plan.get(k) is True for k in ("normal_bank_allowed", "training_allowed",
                                                   "quality_reviewed", "fold_isolation_checked"))
            and plan.get("synthetic_bank") is False, "Missing bank approval or scope mismatch")
    require(type(plan.get("residual_export_allowed")) is bool, "Missing residual decision")
    pin = plan["index_sha256"]
    seed = plan["seed"]
    require(valid_sha(pin) and type(seed) is int and seed in (17, 29, 43), "Invalid index or seed")
    require(isinstance(plan.get("windows"), list) and isinstance(plan.get("evaluation_keys"), list)
            and all(isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                    for pair in plan["windows"] + plan["evaluation_keys"]), "Invalid key list")
    windows = [tuple(pair) for pair in plan["windows"]]
    require(all(isinstance(w, str) for _, w in plan["evaluation_keys"]), "Invalid week")
    evaluation = frozenset(tuple(pair) for pair in plan["evaluation_keys"])
    require(len(evaluation) == len(plan["evaluation_keys"])
            and plan.get("evaluation_allowed") is bool(evaluation), "Invalid evaluation approval")
    require(at_origin(scope, 10) == scope, "Invalid W10 scope")
    raw = _checked(Path(labels_file), plan["labels_sha256"])
    normal = _normal_keys(raw, scope, real=True)
    # A quality decision applies to the fitting pool only. Never drop query patches.
    masks = {}
    for r in map(parse_json, raw.splitlines()):
        if r["normal_eligible"]:
            blocked = r.get("excluded_patches")
            require(r.get("normal_bank_allowed") is True and isinstance(blocked, list)
                    and all(type(i) is int and i >= 0 for i in blocked)
                    and len(set(blocked)) == len(blocked), "Missing eligibility or bad patch exclusions")
            masks[r["fruit_id"], r["week"]] = blocked
    inner = plan.get("inner_trees")
    require(isinstance(inner, list) and len(inner) == len(set(inner)), "Invalid inner trees")
    groups = bank_groups(scope, windows, normal, inner_trees=inner, evaluation_keys=evaluation)
    source = Path(source)
    entries = _source(source, pin, scope, False, evaluation)
    required = {(f, f"week_{w:02d}") for f, t in windows for w in range(t - 2, t + 1)}
    fitting = {k for _, members in groups.values() for k in members}
    required.update(fitting)
    require(required <= entries.keys(), "Missing approved normal or query frames")
    require(all(entries[k].get("normal_bank_allowed") is True for k in fitting),
            "A2 frame not authorized for normal bank")
    windows_pin = fingerprint(sorted(windows))
    banks = {}
    for (t, q), (queries, members) in groups.items():
        frames = []
        for f, w in members:
            x, _ = _read_verified(source, entries[f, w], scope)
            blocked = masks[f, w]
            if blocked:
                require(max(blocked) < len(x) and len(blocked) < len(x), "Invalid quality exclusion")
                x = np.delete(x, blocked, axis=0)
            frames.append(NormalFrame(f, w, scope.fold, t, scope.config, x, 0, 0, True, True))
        bank = fit_normal(frames, at_origin(scope, t), query_fruits=queries, through=t - 2, seed=seed)
        del frames
        bank.audit.update(plan_sha256=plan_sha256, labels_sha256=plan["labels_sha256"],
                          index_sha256=pin, excluded_tree=q, inner_trees=sorted(inner),
                          windows_sha256=windows_pin, residual_export_allowed=plan["residual_export_allowed"])
        for fid in queries:
            banks[fid, t] = bank
    return banks
