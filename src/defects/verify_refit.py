"""Read-only verification of a B2 joint cache against an independently supplied manifest pin."""
import argparse
from io import BytesIO
from pathlib import Path
import re

import numpy as np

from .refit import (APPROVALS, BANK_GROUPING, _checked, _check_sampling, _check_use,
                    _check_windows_pin, _exclusions_pin, _groups, _normal_masks, _refit_scope,
                    _supervision_pins, _week)
from .subspace import Scope, fingerprint, parse_json, require, tree, valid_sha, week_number


def _inventory(root, frames):
    base = root / "fold_0"
    require(base.is_dir() and not base.is_symlink(), "Missing or redirected fold_0")
    windows, files = set(), set()
    for folder in base.iterdir():
        require(not folder.is_symlink() and folder.is_dir(), "Unexpected fold_0 entry")
        t = week_number(folder.name)
        require(t >= 3 and any(folder.iterdir()), "Invalid or empty origin")
        for path in folder.iterdir():
            key = path.relative_to(root).as_posix()
            require(key in frames and not path.is_symlink() and path.is_file(), "Unexpected frame")
            f, w = path.stem.split("__")
            tree(f)
            require(path.suffix == ".npz" and t-2 <= week_number(w) <= t, "Invalid history")
            windows.add((f, t))
            files.add(key)
    require(files == frames.keys() and len(files) == 3 * len(windows), "Incomplete history")
    return windows


def _grants(rows, real, windows, targets, normal):
    required = {(f, _week(i)) for f, t in windows for i in range(t-2, t+1)} | set(normal)
    sources = {}
    for r in rows:
        key = r["fruit_id"], r["week"]
        role = "inference" if key[0] in targets else "train"
        require(key in required and key not in sources and r["role"] == role
                and valid_sha(r["sha256"]), "Invalid source receipt")
        _check_use(r, real, role, normal=key in normal)
        sources[key] = r
    require(sources.keys() == required, "Missing source receipt")
    return sources


def _audit_groups(windows, audit, real):
    if audit.get("grouping") == BANK_GROUPING:
        return _groups(windows)
    # Historical simulation only. Its W10 queries shared one bank across all trees.
    require(not real and "grouping" not in audit, "Missing query-tree grouping")
    groups = _groups((f, t) for f, t in windows if t != 10)
    groups[10, None] = [f for f, t in windows if t == 10]
    return groups


def _verify_sampling(members, sources, normal, meta, record):
    """Replay the order and random draw, without loading any original patch vectors."""
    lengths = {}
    for f, w in members:
        count = sources[f, w].get("valid_patches")
        blocked = normal[f, w]
        require(type(count) is int and len(blocked) < count <= 5*1024
                and all(i < count for i in blocked), "Invalid quality exclusion")
        lengths.setdefault(f, []).append(count - len(blocked))
    n = min(meta["per_fruit"], min(map(sum, lengths.values())))
    require(record["per_fruit"] == n, "Sampling count does not reflect exclusions")
    rng = np.random.default_rng(meta["seed"])
    indices = []
    for f, sizes in lengths.items():
        chosen = np.sort(rng.choice(sum(sizes), size=n, replace=False))
        indices.append((f, sizes, chosen.tolist()))
    require(record["selection_sha256"] == fingerprint(indices), "Sampling digest mismatch")


def _verify_supervision(meta, scope, *, legacy):
    # Only the original ungrouped synthetic archive predates all three fields.
    fields = {"training_fruits", "training_keys_sha256", "train_sha256"}
    if legacy and fields.isdisjoint(meta):
        return
    _supervision_pins(meta, scope, receipt=True)


def verify_refit(root, manifest_sha256):
    root = Path(root)
    meta = parse_json(_checked(root / "manifest.json", manifest_sha256))
    real = root.name != "synthetic"
    mode = "real" if real else "smoke"
    require(meta["version"] == root.name and re.fullmatch("[A-Za-z0-9_-]+", root.name)
            and meta.get("mode", mode) == mode and valid_sha(meta["plan_sha256"])
            and root.name != "b2-interface-only" and meta["refit_layout"] == "joint_npz"
            and meta["final_variant"] == "full" and meta["synthetic_bank"] is (not real)
            and meta.get("normal_bank_allowed", False) is real
            and valid_sha(meta.get("index_sha256"))
            and all(meta.get(k) is real for k in APPROVALS), "Invalid version or approvals")
    _check_sampling(meta, real)
    audit = parse_json(_checked(root / "refit_audit.json", meta["refit_audit_sha256"]))
    frames, banks = audit["frames"], audit["banks"]
    windows = _inventory(root, frames)
    targets = frozenset(f for f, t in windows if t == 10)
    require(type(meta["prediction_windows"]) is int and type(meta["refit_windows"]) is int
            and len(targets) == meta["prediction_windows"] == 17
            and len(windows)-17 == meta["refit_windows"] > 0, "Incorrect cohort sizes")
    pins = meta["policies"]
    require(set(pins) == {"original.json", "candidate.json"}, "Invalid policies")
    policies = [parse_json(_checked(root / name, pin))["allowed"] for name, pin in pins.items()]
    require(all(targets.isdisjoint(p) for p in policies), "Target in policy")
    allowed = [frozenset((f, w) for f, weeks in p.items() for w in weeks) for p in policies]
    require(allowed[0] != allowed[1], "Duplicate policies")
    scope = Scope(0, 10, meta["config_sha256"], frozenset(), targets, allowed[0] & allowed[1])
    scope = _refit_scope(scope, meta)
    _check_windows_pin(meta, [(f, t) for f, t in windows if t != 10])
    normal = _normal_masks(_checked(root / "train.jsonl", meta["labels_sha256"]), scope, real)
    # Prior synthetic bundles had no permissions or per-patch quality overrides.
    legacy = (not real and "grouping" not in audit and "sources" not in audit and not any(normal.values())
              and all("exclusions_sha256" not in info["audit"] for info in banks.values()))
    _verify_supervision(meta, scope, legacy=legacy)
    sources = {} if legacy else _grants(audit.get("sources", []), real, windows, targets, normal)
    groups = _audit_groups(windows, audit, real)
    require(len(banks) == len(groups), "Missing or extra query-tree bank")
    used = set()
    for (t, held), fruits in groups.items():
        inference = t == 10
        members = sorted([f, w] for f, w in normal if tree(f) != held and week_number(w) <= t-2)
        bank = frames[f"fold_0/{_week(t)}/{fruits[0]}__{_week(t)}.npz"]["bank_sha256"]
        require(bank in banks and bank not in used and members
                and banks[bank]["members"] == members, "Wrong or reused bank members")
        used.add(bank)
        a = banks[bank]["audit"]
        require(type(a.get("excluded_tree")) is type(held)
                and all(type(a.get(k)) is int for k in
                        ("fold", "origin", "seed", "rank", "count", "per_fruit", "fruits",
                         "frames", "through", "normal_max_week")), "Invalid bank metadata")
        if not legacy:
            require(a.get("index_sha256") == meta["index_sha256"]
                    and a.get("labels_sha256") == meta["labels_sha256"]
                    and a.get("exclusions_sha256") == _exclusions_pin(members, normal),
                    "Unbound source, labels or patch exclusions")
            _verify_sampling(members, sources, normal, meta, a)
        allowlist = fingerprint([0, 10, a["groups_sha256"], meta["a1_sha256"], sorted(pins.values())])
        require(fingerprint(a) == bank and a["fold"] == 0 and a["origin"] == t
                and a["seed"] == meta["seed"] and a["rank"] == meta["rank"] < a["count"]
                and a["fruits"] == len({f for f, _ in members}) and 0 < a["per_fruit"] <= meta["per_fruit"]
                and a["count"] == a["fruits"] * a["per_fruit"] and a["allowlist_sha256"] == allowlist
                and valid_sha(a["selection_sha256"]) and valid_sha(a["vectors_sha256"])
                and a["excluded_tree"] == held and a["through"] == t-2 and a["config"] == scope.config
                and a["keys_sha256"] == fingerprint(members) and a["frames"] == len(members)
                and a["normal_max_week"] == max(week_number(w) for _, w in members)
                and a["policy_pins"] == sorted(pins.values()) and a["frozen_sha256"] == meta["a1_sha256"]
                and a["policy_sha256"] == fingerprint(sorted(scope.permitted))
                and a["query_fruits_sha256"] == fingerprint(sorted(set(fruits) | targets))
                and a["synthetic"] is (not real) and a["training_allowed"] is real, "Invalid bank audit")
        for f in fruits:
            for i in range(t-2, t+1):
                w = _week(i)
                key = f"fold_0/{_week(t)}/{f}__{w}.npz"
                entry = frames[key]
                if not inference:
                    scope.check(f, w)
                require(entry["role"] == ("inference" if inference else "train")
                        and entry["bank_sha256"] == bank and valid_sha(entry["source_sha256"])
                        and (legacy or sources[f, w]["sha256"] == entry["source_sha256"]),
                        "Invalid role, bank or source")
                with np.load(BytesIO(_checked(root / key, entry["sha256"])), allow_pickle=False) as z:
                    support_week = z.get("support_max_week")
                    require(support_week is not None and support_week.shape == ()
                            and support_week.dtype.kind in "iu" and 1 <= support_week.item() <= i,
                            "Invalid support week for joint frame")
                    flags = dict(role=entry["role"], bank_sha256=bank, fruit_id=f, week=w,
                                 origin=_week(t), held_fold=0, version=meta["version"],
                                 normal_max_week=a["normal_max_week"], config_sha256=scope.config,
                                 training_allowed=real and not inference, synthetic_bank=not real)
                    for field, expected in flags.items():
                        value = z[field] if field in z else None
                        require(value is not None and value.shape == ()
                                and type(value.item()) is type(expected) and value.item() == expected,
                                "Inconsistent frame metadata")
    require(used == banks.keys(), "Unreferenced bank")
    return meta


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--manifest-sha256", required=True)
    result = verify_refit(**vars(cli.parse_args()))
    print("Verified", result["version"], result["refit_windows"], "development windows, 17 targets")
