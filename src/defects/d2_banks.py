"""Group D2 windows by origin and excluded tree. No access to outer labels."""
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bank_versions import bank_versions
from .bridge import _read_verified
from .d2_release import check_inner_support, check_withheld_source, retained_keys
from .d2_residuals import _frame_scope, _mixed_pin, _source, at_origin
from .refit import BANK_SEED, _checked, _normal_masks, _quality_patches
from .subspace import NormalFrame, NormalSpace, fingerprint, fit_normal, parse_json, require, tree, valid_sha, week_number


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


def development_schedule(scope, windows, candidates, *, inner_trees, excluded_frames):
    """Apply confirmed visual holds to development histories and normal banks only.

    The caller passes an already fruit-filtered scope. No label, authorization or
    feature is created here. Only groups that have a surviving query are planned.
    """
    windows = [tuple(row) for row in windows]
    inner = tuple(inner_trees)
    normal = [tuple(row) for row in candidates]
    held = [tuple(row) for row in excluded_frames]
    require(len(set(normal)) == len(normal) and len(set(held)) == len(held)
            and len(set(inner)) == len(inner), "Duplicate normal, hold or validation tree")
    # Check the full input before applying holds so exclusions cannot hide bad keys.
    bank_groups(scope, windows, normal, inner_trees=inner)
    history = {(f, t): [(f, f"week_{i:02d}") for i in range(t-2, t+1)] for f, t in windows}
    blocked = set(held)
    require(blocked <= set(normal).union(*history.values()), "Visual hold outside development")
    kept = sorted(k for k, frames in history.items() if blocked.isdisjoint(frames))
    groups = bank_groups(scope, kept, set(normal) - blocked, inner_trees=inner)
    members = {k for _, keys in groups.values() for k in keys}
    used = {k for window in kept for k in history[window]}
    paths = [f"week_{t:02d}/{w}__{f}.npz" for f, t in kept for _, w in history[f, t]]
    require(len(set(paths)) == 3 * len(kept), "Residual path collision")
    return dict(windows=kept, removed=sorted(set(windows) - set(kept)),
                history=sorted(used), normal=sorted(members), required=sorted(used | members),
                residual_paths=paths, groups=[
                    dict(origin=t, exclude=q, queries=sorted(queries), members=keys)
                    for (t, q), (queries, keys) in sorted(groups.items())])


def _prepare(*, source, scope, plan_file, plan_sha256, labels_file):
    """Shared permission, scope and version checks. Stop before opening any NPZ."""
    plan = parse_json(_checked(Path(plan_file), plan_sha256))
    require(plan.get("schema") in ("b2-d2-banks-v1", "b2-d2-banks-v2")
            and type(plan.get("fold")) is int and plan["fold"] == scope.fold
            and plan.get("allowlist_sha256") == scope.allowlist_sha256
            and all(plan.get(k) is True for k in ("normal_bank_allowed", "training_allowed",
                                                   "quality_reviewed", "fold_isolation_checked"))
            and plan.get("synthetic_bank") is False, "Missing bank approval or scope mismatch")
    require(type(plan.get("residual_export_allowed")) is bool, "Missing residual decision")
    pin = plan["index_sha256"]
    seed = plan["seed"]
    require(valid_sha(pin) and type(seed) is int and seed == BANK_SEED, "Invalid index or seed")
    require(isinstance(plan.get("windows"), list) and isinstance(plan.get("evaluation_keys"), list)
            and all(isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                    for pair in plan["windows"] + plan["evaluation_keys"]), "Invalid key list")
    windows = [tuple(pair) for pair in plan["windows"]]
    require(all(isinstance(w, str) for _, w in plan["evaluation_keys"]), "Invalid week")
    evaluation = frozenset(tuple(pair) for pair in plan["evaluation_keys"])
    require(len(evaluation) == len(plan["evaluation_keys"])
            and plan.get("evaluation_allowed") is bool(evaluation), "Invalid evaluation approval")
    require(at_origin(scope, 10) == scope, "Invalid W10 scope")
    # The approved plan pin binds this extra restriction. Keep the original scope
    # for validating the complete A2 release ledger and any separate held history.
    development = scope
    if plan["schema"] == "b2-d2-banks-v2":
        development = replace(scope, permitted=retained_keys(scope, plan.get("development_filter")))
    else:
        require("development_filter" not in plan, "暂扣开发果须用 v2 计划")
    raw = _checked(Path(labels_file), plan["labels_sha256"])
    masks = _normal_masks(raw, development, real=True)
    inner = plan.get("inner_trees")
    require(isinstance(inner, list) and len(inner) == len(set(inner)), "Invalid inner trees")
    groups = bank_groups(development, windows, masks, inner_trees=inner, evaluation_keys=evaluation)
    source = Path(source)
    mixed = plan.get("mixed")
    entries = _source(source, pin, scope, False, evaluation, inner_trees=inner, mixed=mixed,
                      for_bank=True, for_export=plan["residual_export_allowed"])
    if "development_filter" in plan:
        check_withheld_source(entries, set(plan["development_filter"]["withheld_fruits"]))
    required = {(f, f"week_{w:02d}") for f, t in windows for w in range(t - 2, t + 1)}
    fitting = {k for _, members in groups.values() for k in members}
    require(required | fitting <= entries.keys(), "Missing approved normal or query frames")
    if plan["residual_export_allowed"]:
        require(all(entries[k].get("residual_export_allowed", scope.refresh is None) is True for k in required),
                "History frame forbids residual export")
    required.update(fitting)
    check_inner_support(entries, required, inner)
    require(all(entries[k].get("normal_bank_allowed") is True for k in fitting),
            "A2 frame not authorized for normal bank")
    # Offsets refer to the original valid-patch sequence, before sampling.
    for k in fitting:
        if "excluded_patches" in entries[k]:
            published = entries[k]["excluded_patches"]
            require(isinstance(published, list) and all(type(i) is int for i in published)
                    and sorted(published) == sorted(masks[k]),
                    "Published patch exclusions disagree with bank labels")
    for row in entries.values():
        _frame_scope(scope, row, mixed)
    frame_pins = {k: fingerprint(entries[k]) for k in required}
    if scope.refresh is not None:
        frame_pins = {k: fingerprint([pin, scope.refresh[k].grant]) for k, pin in frame_pins.items()}
    context = fingerprint(dict(config=scope.config, scope=scope.allowlist_sha256,
                               inner=sorted(inner), held=sorted(scope.held), seed=seed,
                               selection=plan.get("development_filter"), labels=plan["labels_sha256"]))
    if mixed is not None:
        context = fingerprint([context, _mixed_pin(mixed)])
    versions = bank_versions(groups, frame_pins, fold=scope.fold, context_sha256=context)
    # The approved plan already pins the source and labels. A separately compared
    # dependency digest can additionally pin the derived groups and histories.
    digest = fingerprint(dict(index_sha256=pin, versions=versions))
    if "bank_versions_sha256" in plan:
        require(plan["bank_versions_sha256"] == digest, "Bank dependency version mismatch")
    return plan, groups, masks, entries, dict(versions, index_sha256=pin, bank_versions_sha256=digest)


def inspect_bank_versions(*, source, scope, plan_file, plan_sha256, labels_file):
    """Local metadata only. No bank fitting, grants or feature reads."""
    return _prepare(source=source, scope=scope, plan_file=plan_file, plan_sha256=plan_sha256,
                    labels_file=labels_file)[-1]


def _bindings(plan, plan_sha256, versions):
    pins = dict(plan_sha256=plan_sha256, labels_sha256=plan["labels_sha256"],
                index_sha256=plan["index_sha256"], inner_trees=sorted(plan["inner_trees"]),
                bank_versions_sha256=versions["bank_versions_sha256"],
                windows_sha256=fingerprint(sorted(plan["windows"])),
                residual_export_allowed=plan["residual_export_allowed"])
    if plan.get("mixed") is not None:
        pins["mixed_sha256"] = _mixed_pin(plan["mixed"])
    if "development_filter" in plan:
        pins["development_filter"] = plan["development_filter"]
    return pins


def build_banks(*, source, scope, plan_file, plan_sha256, labels_file, cache_mib=0):
    """Fit only a separately approved plan. Return banks keyed as export_residuals expects."""
    require(type(cache_mib) is int and cache_mib >= 0, "Invalid in-memory cache budget")
    source = Path(source)
    plan, groups, masks, entries, versions = _prepare(
        source=source, scope=scope, plan_file=plan_file, plan_sha256=plan_sha256, labels_file=labels_file)
    bindings = _bindings(plan, plan_sha256, versions)
    group_pins = {(g["origin"], g["exclude"]): g["bank_sha256"] for g in versions["groups"]}
    # One approved fold, one immutable index and one set of exclusion masks per call.
    # Only retain selected patches with another use. No disk cache or cross-plan reuse.
    remaining = Counter(k for _, members in groups.values() for k in members)
    cached = {}
    available = cache_mib * 1024**2
    banks = {}
    for (t, q), (queries, members) in groups.items():
        frames = []
        for f, w in members:
            k = f, w
            remaining[k] -= 1
            if k in cached:
                x = cached[k]
                if not remaining[k]:
                    available += cached.pop(k).nbytes
            else:
                x, _ = _read_verified(source, entries[k], _frame_scope(scope, entries[k], plan.get("mixed")))
                x = _quality_patches(x, masks[k])
                if remaining[k] and x.nbytes <= available:
                    # A view might keep its much larger parent allocation alive.
                    if not x.flags.owndata:
                        x = x.copy()
                    x.setflags(write=False)
                    cached[k] = x
                    available -= x.nbytes
            frames.append(NormalFrame(f, w, scope.fold, t, scope.config, x, 0, 0, True, True))
        bank = fit_normal(frames, at_origin(scope, t), query_fruits=queries, through=t - 2, seed=plan["seed"])
        del frames
        bank.audit.update(bindings, excluded_tree=q, group_version_sha256=group_pins[t, q])
        for fid in queries:
            banks[fid, t] = bank
    return banks


def save_banks(banks, out):
    """Save one fitted subspace per group privately, without the source patch tensors."""
    out = Path(out)
    require(banks and not out.exists() and out.resolve() == out.absolute(), "Need new bank directory")
    plans = {b.audit["plan_sha256"] for b in banks.values()}
    require(len(plans) == 1 and valid_sha(next(iter(plans))), "Different bank plans")
    groups, windows = {}, {}
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "banks"
        stage.mkdir(mode=0o700)
        for (fid, t), bank in sorted(banks.items()):
            a = bank.audit
            version = a["group_version_sha256"]
            require(valid_sha(version) and a["origin"] == t and a["seed"] == BANK_SEED
                    and a["training_allowed"] is True and not a.get("synthetic")
                    and a["normal_max_week"] <= t-2 and fid not in bank.members
                    and a["excluded_tree"] == (None if tree(fid) in bank.scope.held else tree(fid)),
                    "Bank and query do not match")
            windows[f"week_{t:02d}/{fid}"] = version
            if version in groups:
                require(groups[version][0] is bank, "Different fits use the same version")
                continue
            path = stage / (version + ".npz")
            with path.open("xb") as f:
                np.savez(f, mean=bank.mean, axes=bank.axes, members=sorted(bank.members))
            groups[version] = (bank, dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                                         audit=a, audit_sha256=fingerprint(a)))
        index = dict(plan_sha256=plans.pop(), windows=windows,
                     groups={v:item for v, (_, item) in groups.items()})
        (stage/"index.json").write_text(json.dumps(index, sort_keys=True, allow_nan=False) + "\n",
                                       encoding="utf-8")
        require(not out.exists() and not out.is_symlink(), "Bank output already exists")
        stage.rename(out)
    return index


def load_banks(*, source, scope, plan_file, plan_sha256, labels_file, bank_dir, bank_index_sha256):
    """Resume from a complete, independently pinned save. Never fit or read A2 tensors."""
    plan, groups, _, _, versions = _prepare(
        source=source, scope=scope, plan_file=plan_file, plan_sha256=plan_sha256, labels_file=labels_file)
    root = Path(bank_dir)
    index = parse_json(_checked(root / "index.json", bank_index_sha256))
    windows = {f"week_{w['origin']:02d}/{w['fruit_id']}": w["bank_sha256"] for w in versions["windows"]}
    require(index.get("plan_sha256") == plan_sha256 and index.get("windows") == windows
            and isinstance(index.get("groups"), dict) and index["groups"].keys() == set(windows.values()),
            "Saved banks do not cover the approved plan and source")
    bindings = _bindings(plan, plan_sha256, versions)
    banks = {}
    for g in versions["groups"]:
        t, q, version = g["origin"], g["exclude"], g["bank_sha256"]
        queries, members = groups[t, q]
        fruits = frozenset(f for f, _ in members)
        ctx = at_origin(scope, t)
        row = index["groups"][version]
        audit = row["audit"]
        expected = dict(bindings, group_version_sha256=version, excluded_tree=q, seed=BANK_SEED,
                        fold=ctx.fold, origin=t, through=t-2, config=ctx.config, training_allowed=True,
                        normal_max_week=max(week_number(w) for _, w in members),
                        keys_sha256=g["members_sha256"], fruits=len(fruits), frames=len(members),
                        query_fruits_sha256=fingerprint(sorted(queries)), policy_pins=list(ctx.policy_pins),
                        policy_sha256=fingerprint(sorted(ctx.permitted)), allowlist_sha256=ctx.allowlist_sha256,
                        groups_sha256=ctx.groups_sha256, frozen_sha256=ctx.frozen_sha256, rank=16)
        require(row["file"] == version + ".npz" and fingerprint(audit) == row["audit_sha256"]
                and audit.get("synthetic", False) is False
                and all((k in audit) == (k in expected) for k in ("mixed_sha256", "development_filter"))
                and fingerprint({k:audit[k] for k in expected if k in audit}) == fingerprint(expected),
                "Saved bank audit does not match current dependencies")
        archive = np.load(BytesIO(_checked(root / row["file"], row["sha256"])), allow_pickle=False)
        require(isinstance(archive, np.lib.npyio.NpzFile), "Expected a bank NPZ")
        with archive as z:
            require(sorted(z.files) == ["axes", "mean", "members"]
                    and z["members"].tolist() == sorted(fruits), "Unexpected bank members or arrays")
            mean, axes = z["mean"], z["axes"]
            require(mean.dtype == axes.dtype == np.float32 and mean.ndim == 1 and mean.size > audit["rank"]
                    and axes.shape == (audit["rank"], mean.size)
                    and np.isfinite(mean).all() and np.isfinite(axes).all()
                    and np.allclose(axes @ axes.T, np.eye(audit["rank"]), atol=1e-5),
                    "Invalid saved bank subspace")
        bank = NormalSpace(mean, axes, fruits, ctx, audit)
        for fid in queries:
            banks[fid, t] = bank
    return banks
