"""Write separate D2 residuals without copying the A2 patch tensor or fitting any bank.

The caller supplies the authorized window list and pre-fitted B2 banks. A W10 source
index is verified as W10 even when the query uses a much earlier origin.
"""
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bridge import _check_source, _check_versions, _read_verified, d2_frame
from .d2_release import (check_evidence, check_inner_support, check_release,
                         check_withheld_source, retained_keys)
from .refit import BANK_SEED, _checked
from .refresh import INNER, POLICY as REFRESH_POLICY, PURPOSE as REFRESH_PURPOSE, frame_source
from .f1_inner import SUPPORT_POLICY, inner_configs
from src.forecast.d2_mixed import mixed_configs
from .subspace import fingerprint, parse_json, require, tree, valid_sha, week_number



def at_origin(scope, t):
    """Narrow a checked W10 scope. Do not change the digest of the source feature config."""
    require(type(t) is int and 3 <= t <= 10 and type(scope.origin) is int and scope.origin == 10 and
            type(scope.fold) is int and 1 <= scope.fold <= 5 and not scope.reconstructed
            and len(set(scope.policy_pins)) == len(scope.policy_pins) == 2
            and all(valid_sha(p) for p in scope.policy_pins),
            "需要完整双许可与常规折第 10 周源")

    def visible(keys):
        return frozenset(k for k in keys if week_number(k[1]) <= t)

    context = [scope.fold, t, scope.groups_sha256, scope.frozen_sha256, list(scope.policy_pins)]
    return replace(scope, origin=t, permitted=visible(scope.permitted),
                   held_candidates=visible(scope.held_candidates), allowlist_sha256=fingerprint(context))


def _support_scope(scope, cfg, inner_trees, evaluation):
    """Only a separately pinned inner configuration can narrow the A1 support roster."""
    if "inner_trees" not in cfg:
        return scope
    blocked = cfg["inner_trees"]
    require(not evaluation and isinstance(blocked, list) and blocked
            and all(type(i) is int and 1 <= i <= 10 and i not in scope.held for i in blocked)
            and isinstance(inner_trees, (list, tuple)) and all(type(i) is int for i in inner_trees)
            and blocked == sorted(set(blocked)) == sorted(inner_trees)
            and set(blocked) <= {tree(f) for f, _ in scope.support},
            "独立内层配置与验证树不符或混入留出用途")
    roster = frozenset(k for k in scope.support if tree(k[0]) not in blocked)
    require(roster, "内层支持集为空")
    return replace(scope, support=roster)


def _mixed_pin(mixed):
    # b2_audit_sha256 is supplied to D after export and cannot be part of its own inputs.
    return fingerprint({key: mixed[key] for key in ("review_sha256", "configs", "approved")})


def _frame_scope(scope, row, mixed):
    """Only select a registered per-frame digest after _source has reconciled both indexes."""
    if scope.refresh is not None:
        return frame_source(scope, row)
    if mixed is None:
        require(row.get("config_sha256", scope.config) == scope.config,
                "Per-frame configuration differs from released source")
        return scope
    config = mixed["configs"][row["origin"]]
    require(row["config_sha256"] == config, "Unregistered frame configuration")
    return replace(scope, config=config)


def _source(source, pin, scope, synthetic, evaluation, *, inner_trees=(), mixed=None,
            for_bank=False, for_export=False):
    path = source / "index.json"
    require(path.resolve() == path.absolute() and path.is_file(), "源索引缺失或重定向")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "A2 索引摘要错误")
    index = parse_json(raw)
    _check_versions(index, scope)
    # Older releases delegate to the plan. Never override an explicit restriction.
    if for_bank:
        require(index.get("normal_bank_allowed", scope.refresh is None) is True, "Release forbids normal-bank use")
    if for_export:
        require(index.get("residual_export_allowed", scope.refresh is None) is True, "Release forbids residual export")
    cfg = index["config"]
    registered = scope.refresh is not None
    refreshed = cfg.get("purpose") == REFRESH_PURPOSE
    if registered:
        require(refreshed and mixed is None and not synthetic and not evaluation
                and type(scope.fold) is int and 2 <= scope.fold <= 5 and index.get("inner_trees")
                and scope.config in {item.config for item in scope.refresh.values()}
                and tuple(inner_trees) == (INNER[scope.fold-1],),
                "Bound refresh jobs are for this development split only")
    inner_release = mixed is not None and scope.fold == 1
    # D2 uses role=train on both development partitions with separate row permissions.
    # Never treat a validation row as eligible for fitting on the basis of role alone.
    single_inner = mixed is None and bool(index.get("inner_trees"))
    if mixed is not None:
        require(isinstance(mixed, dict) and mixed.get("approved") is (not synthetic),
                "Mixed configuration requires a separately approved registry")
        if inner_release:
            require(scope.held == {7, 3} and tuple(inner_trees) == (9,) and not evaluation
                    and cfg.get("inner_trees") == index.get("inner_trees") == [9],
                    "F1 inner release is development only, with tree 9 reserved for validation")
            support_scope = _support_scope(scope, cfg, inner_trees, evaluation)
        else:
            require(scope.fold == 3 and scope.held == {8, 2} and not inner_trees
                    and not index.get("inner_trees") and cfg.get("inner_trees") == [],
                    "Mixed configuration requires a separately approved F3 outer release")
            support_scope = scope
        review = parse_json(_checked(source / "review.json", mixed.get("review_sha256")))
        parent = parse_json(_checked(source / "source.json", review.get("source_index_sha256")))
        try:
            if inner_release:
                configs = inner_configs(index, review, parent, mixed, [7, 3], not synthetic)
            else:
                configs = mixed_configs(index, review, parent, mixed, [8, 2], not synthetic)
        except (KeyError, AttributeError, TypeError) as exc:
            raise ValueError("Malformed mixed release provenance") from exc
    else:
        require(index.get("purpose") != "mixed_release_v1" and "source_config_sha256" not in index
                and index.get("status") != "review" and index.get("time_verified") is not False,
                "Review or missing mixed registry")
        if single_inner:
            validation_tree = INNER[scope.fold-1] if registered else 9
            encoded_inner = cfg.get("inner_trees", [9])
            outer = registered and scope.fold in (4, 5) and encoded_inner == []
            require((registered or (scope.fold == 1 and scope.held == {7, 3})) and not synthetic
                    and index["inner_trees"] == [validation_tree] and tuple(inner_trees) == (validation_tree,)
                    and not evaluation and type(index["inner_trees"][0]) is int
                    and (outer or (encoded_inner == [validation_tree] and type(encoded_inner[0]) is int))
                    and index.get("evaluation_allowed", False) is False,
                    "Invalid development validation tree or missing bound refresh jobs")
            # Only narrow the support roster. The signed NPZ configuration is unchanged.
            support_scope = _support_scope(scope, {"inner_trees": index["inner_trees"]},
                                           inner_trees, evaluation)
        else:
            support_scope = _support_scope(scope, cfg, inner_trees, evaluation)
    # The encoder's pinned config describes the original review run. A separate
    # release carries its permissions. Never edit the config to fit a legacy reader.
    fixed_inner = single_inner and cfg.get("version") == "inner405-single-v1"
    if refreshed:
        require(single_inner and scope.origin == 10 and not scope.reconstructed
                and "version" not in cfg and "mask_source" not in cfg
                and type(cfg.get("seed")) is int and cfg["seed"] == 17
                and isinstance(cfg.get("commit"), str) and re.fullmatch("[a-f0-9]{40}", cfg["commit"])
                and cfg.get("weights_sha256") == index["weights_sha256"]
                and all(valid_sha(cfg.get(k)) for k in ("job_sha256", "dependencies_sha256"))
                and len(scope.support_order) == len(scope.support)
                and frozenset(scope.support_order) == scope.support,
                "Invalid refresh configuration or missing frozen support order")
    elif fixed_inner:
        require(cfg.get("purpose") == "inner_fixed_mask_review"
                and cfg.get("mask_source") == "frozen_final_png", "Invalid F1 fixed-mask source")
    if fixed_inner or refreshed:
        require(type(cfg.get("fold")) is int and cfg["fold"] == scope.fold
                and type(cfg.get("cutoff")) is int and cfg["cutoff"] == 10
                and isinstance(cfg.get("held"), list) and len(cfg["held"]) == 2
                and all(type(t) is int for t in cfg["held"]) and set(cfg["held"]) == scope.held
                and (registered or (cfg["held"] == [7, 3] and cfg.get("inner_trees") == [9]))
                and index.get("status") == "ready"
                and all(index.get(k) is True for k in
                        ("quality_accepted", "time_verified", "publication_allowed")),
                "Refreshed features require the matching approved release")
    expected_policy = SUPPORT_POLICY if (inner_release or fixed_inner) else "training_tree_other_fruit_through_query_week"
    if refreshed:
        expected_policy = REFRESH_POLICY
    require(cfg.get("support_policy") == expected_policy
            and cfg.get("allowlist_sha256") == scope.allowlist_sha256
            and cfg.get("synthetic", False) is synthetic
            and index.get("training_allowed") is (not synthetic), "来源、许可或联调状态不符")
    if not synthetic:
        require(index.get("purpose") not in ("synthetic", "verification_only")
                and index.get("synthetic", False) is False, "正式来源不能使用模拟或仅核对索引")
    result = {}
    for row in index["entries"]:
        f, w = k = row["fruit_id"], row["week"]
        require(k not in result and f not in scope.targets, "重复键或混入目标果")
        if tree(f) in scope.held:
            require(k in evaluation and k in scope.held_candidates and week_number(w) >= 8,
                    "缺少独立留出核准或超范围")
            role = "eval"
        else:
            scope.check(f, w)
            role = "train"
            if inner_release:
                role = "inner_val" if tree(f) == 9 else "inner_train"
        _check_source(row, support_scope, role)
        if refreshed:
            expected = [(fid, week) for fid, week in scope.support_order
                        if (fid, week) in support_scope.support and fid != f and week <= w]
            require([(r["fruit_id"], r["week"]) for r in row["support"]] == expected,
                    "Refresh support order differs from the frozen plan")
        if registered:
            require(row.get("source_config_sha256", row["config_sha256"]) == row["config_sha256"],
                    "Conflicting source configuration")
            frame_source(scope, row)
            if scope.refresh[k].outer:
                require(index.get("reuse_allowed") is True, "Release forbids outer reuse")
        elif mixed is not None:
            require(configs[row["key"]] == row["config_sha256"], "Conflicting frame registry")
            _checked(source / "masks" / (row["key"] + ".png"), row["mask_sha256"])
        else:
            require("source_config_sha256" not in row and row.get("time_verified") is not False
                    and row.get("config_sha256", scope.config) == scope.config,
                    "Missing configuration registry or unverified frame time")
        if not synthetic:
            validation = role == "inner_val" or (single_inner and tree(f) == validation_tree)
            if registered and validation:
                require(index.get("validation_allowed") is True, "Release forbids validation frames")
            fit_role = role in ("train", "inner_train") and not validation
            # A top-level approval cannot supply a missing frame decision.
            if fixed_inner or refreshed:
                require(row.get("quality_accepted") is True and row.get("time_verified") is True
                        and (registered or row.get("config_sha256") == scope.config)
                        and row.get("validation_allowed") is validation,
                        "Refresh frame lacks approval" if refreshed else
                        "F1 fixed-mask frame lacks explicit quality, time, config or validation approval")
            require(row.get("training_allowed") is fit_role
                    and row.get("validation_allowed", False) is validation
                    and row.get("evaluation_allowed") is (role == "eval")
                    and row.get("scoring_allowed") is False and row.get("synthetic", False) is False
                    and type(row.get("normal_bank_allowed")) is bool
                    and (fit_role or row["normal_bank_allowed"] is False),
                    "行级用途未核准或与角色不符")
            check_evidence(row)
            if inner_release or ((fixed_inner or refreshed) and "revision" in row):
                require(row["evidence"]["revised"] is row["revision"],
                        "F1 revision evidence differs from the mask source")
        result[k] = row
    if not synthetic:
        check_release(index, scope, result, mixed=mixed is not None, inner_release=inner_release)
        if inner_release:
            require(index["provenance"]["train"]["source_sha256"] == mixed["review_sha256"],
                    "F1 release refers to a different review")
    return result


def inspect_release(*, source, index_sha256, scope, evaluation_keys=frozenset(),
                    inner_trees=(), read_arrays=False, mixed=None):
    """Read-only A2 fold intake. Never loads labels, fits a bank or emits a grant."""
    root = Path(source)
    require(type(read_arrays) is bool and at_origin(scope, 10) == scope and valid_sha(index_sha256)
            and isinstance(evaluation_keys, (set, frozenset)) and evaluation_keys <= scope.held_candidates,
            "核验需要 W10 双许可和独立核准范围")
    inner = tuple(inner_trees)
    require(all(type(i) is int and 1 <= i <= 10 and i not in scope.held for i in inner)
            and len(inner) == len(set(inner)), "内层验证树无效")
    rows = _source(root, index_sha256, scope, False, evaluation_keys, inner_trees=inner, mixed=mixed)
    require({k for k, r in rows.items() if r["role"] == "eval"} == evaluation_keys,
            "发布的留出历史与核准键不一致")
    conflicts = sum(any(tree(r["fruit_id"]) in inner for r in row["support"]) for row in rows.values())
    verified = valid = 0
    if read_arrays:
        require(not conflicts, "内层支持冲突，只能核对元数据")
        require({p.name for p in root.glob("*.npz")} == {row["path"] for row in rows.values()},
                "发布目录中有多余或缺失的特征")
        for row in rows.values():
            vectors, _ = _read_verified(root, row, _frame_scope(scope, row, mixed))
            valid += len(vectors)
            verified += 1
            del vectors
        require(sha256((root / "index.json").read_bytes()).hexdigest() == index_sha256,
                "实读期间索引发生变化")
    validation = sum(r.get("validation_allowed") is True for r in rows.values())
    return dict(fold=scope.fold, index_sha256=index_sha256, entries=len(rows),
                train=len(rows)-len(evaluation_keys)-validation, validation=validation,
                evaluation=len(evaluation_keys),
                revised=sum(row["evidence"]["revised"] for row in rows.values()),
                inner_trees=sorted(inner), support_conflicts=conflicts,
                npz_verified=verified, verified_valid_patches=valid, verification_only=True)


def _plan(scope, entries, banks, windows, synthetic, index_sha256):
    requests = list(windows)
    require(requests and len(requests) == len(set(requests)) and set(requests) == banks.keys(),
            "窗口重复、缺失或与正常库分配不同")
    seeds, plans, splits = set(), set(), set()
    first = banks[requests[0]].audit
    selection = first.get("development_filter")
    withheld = set()
    if "development_filter" in first:
        retained_keys(scope, selection)
        withheld = set(selection["withheld_fruits"])
        check_withheld_source(entries, withheld)
    windows_sha256 = fingerprint(sorted(requests))
    for f, t in requests:
        bank = banks[f, t]
        query = at_origin(scope, t)
        held = tree(f) in scope.held
        require((t == 10) == held and not (held and synthetic), "开发起点限 3–9 周，留出仅限第 10 周")
        require(all((f, f"week_{i:02d}") in entries for i in range(t-2, t+1)), "历史帧不完整")
        require(all(entries[f, f"week_{i:02d}"].get("residual_export_allowed", scope.refresh is None) is True
                    for i in range(t-2, t+1)), "History frame forbids residual export")
        a = bank.audit
        require(("development_filter" in a) == ("development_filter" in first)
                and a.get("development_filter") == selection
                and f not in withheld and withheld.isdisjoint(bank.members),
                "暂扣范围不一致或正常库混入暂扣果")
        require(a.get("synthetic", False) is synthetic and (synthetic or bank.scope == query)
                and (a["fold"], a["origin"], a["config"]) == (scope.fold, t, scope.config)
                and type(a["seed"]) is int and a["seed"] >= 0
                and type(a["normal_max_week"]) is int and 1 <= a["normal_max_week"] <= t-2,
                "正常库与折、时点、许可或版本不符")
        require(bank.members and all(tree(x) != tree(f) and tree(x) not in scope.held
                                     and x not in scope.targets for x in bank.members),
                "正常库混入查询树、留出树或目标果")
        if not synthetic:
            require(valid_sha(a.get("plan_sha256")) and valid_sha(a.get("labels_sha256"))
                    and a["seed"] == BANK_SEED and a.get("index_sha256") == index_sha256
                    and a.get("windows_sha256") == windows_sha256
                    and a.get("residual_export_allowed") is True
                    and "excluded_tree" in a and a["excluded_tree"] == (None if held else tree(f))
                    and (held or type(a["excluded_tree"]) is int),
                    "建库计划不允许导出或与源索引、窗口、排除树不符")
            inner = a.get("inner_trees")
            require(isinstance(inner, list) and all(type(i) is int and 1 <= i <= 10
                    and i not in scope.held for i in inner) and inner == sorted(set(inner))
                    and all(tree(fid) not in inner for fid in bank.members),
                    "正常库内层验证树记录无效或与成员冲突")
            check_inner_support(entries, ((f, f"week_{i:02d}") for i in range(t-2, t+1)), inner)
            splits.add(tuple(inner))
            plans.add(a["plan_sha256"])
            eligible = {fid for fid, week in query.permitted if week_number(week) <= t-2}
            require(bank.members <= eligible and a.get("training_allowed") is True
                    and a.get("policy_pins") == list(query.policy_pins)
                    and a.get("allowlist_sha256") == query.allowlist_sha256
                    and type(a.get("through")) is int and a["normal_max_week"] <= a["through"] <= t-2,
                    "正常库缺少对应起点的有效凭据")
        seeds.add(a["seed"])
    require(len(splits) <= 1, "同一折不能混用内层验证树")
    require(len(plans) <= 1, "同一份 D2 索引不能混用建库计划")
    require(len(seeds) == 1, "同一份 D2 索引不能混用正常库种子")
    return sorted(requests), seeds.pop()


def _aligned(raw, xy, meta, through, expected_week=None):
    """The exact keys, valid view/cell sequence and pixel centres must match A2."""
    archive = np.load(BytesIO(raw), allow_pickle=False)
    require(isinstance(archive, np.lib.npyio.NpzFile), "残差必须为 NPZ")
    with archive as z:
        names = meta.keys() | {"normal_max_week", "view_id", "cell", "xy", "residual"}
        require(len(z.files) == len(names) and set(z.files) == names, "残差字段缺失、重复或多余")
        for name, expected in meta.items():
            val = z[name]
            require(val.shape == () and type(val.item()) is type(expected) and val.item() == expected,
                    "残差折、起点、果周或 A2 帧摘要不符")
        limit = z["normal_max_week"]
        require(limit.shape == () and type(limit.item()) is int and 1 <= limit.item() <= through
                and (expected_week is None or limit.item() == expected_week),
                "正常库超出窗口起始周")
        for field, target, dtype in (("view_id", xy[:, 0], np.int64), ("cell", xy[:, 1], np.int64),
                                     ("xy", xy[:, 2:], np.float32)):
            a = z[field]
            require(a.dtype == dtype and np.array_equal(a, target), "有效格、顺序或坐标不匹配")
        values = z["residual"]
        require(values.dtype == np.float32 and values.shape == (len(xy), 1)
                and np.isfinite(values).all() and (values >= 0).all(), "残差形状或取值错误")
        return values[:, 0]


def export_residuals(*, source, index_sha256, scope, windows, banks, version, out,
                     evaluation_keys=frozenset(), mixed=None):
    """Assemble one fold's b2/ in a new directory. Does not issue a training manifest."""
    source, out = Path(source), Path(out)
    require(isinstance(version, str) and version.strip() and version != "synthetic" and valid_sha(index_sha256)
            and not out.exists() and not out.is_symlink() and out.absolute() == out.resolve(),
            "需要版本、摘要和全新输出目录")
    synthetic = version == "b2-interface-only"
    require(isinstance(evaluation_keys, (set, frozenset)) and evaluation_keys <= scope.held_candidates
            and (not synthetic or not evaluation_keys), "留出核准范围无效")
    require(at_origin(scope, 10) == scope, "来源摘要或范围异常")
    require(banks, "没有对应正常库")
    first = next(iter(banks.values())).audit
    inner = first.get("inner_trees", ())
    entries = _source(source, index_sha256, scope, synthetic, evaluation_keys, inner_trees=inner,
                      mixed=mixed, for_export=True)
    requests, seed = _plan(scope, entries, banks, windows, synthetic, index_sha256)
    if mixed is not None and not synthetic:
        require(valid_sha(first.get("bank_versions_sha256"))
                and all(b.audit.get("mixed_sha256") == _mixed_pin(mixed)
                        and b.audit.get("bank_versions_sha256") == first["bank_versions_sha256"]
                        and valid_sha(b.audit.get("group_version_sha256")) for b in banks.values()),
                "Mixed bank dependencies differ from the A2 release")
    files, audits = {}, {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "b2"
        stage.mkdir(mode=0o700)
        # Only share the immutable input. Each origin keeps its own causal bank and result.
        origins = defaultdict(list)
        for f, t in requests:
            audits[f"week_{t:02d}/{f}"] = fingerprint(banks[f, t].audit)
            for i in range(t-2, t+1):
                origins[f, f"week_{i:02d}"].append(t)
        scopes = {t: at_origin(scope, t) for t in {t for _, t in requests}}
        for (f, w), times in origins.items():
            row = entries[f, w]
            x, xy = _read_verified(source, row, _frame_scope(scope, row, mixed))
            support_week = max(week_number(r["week"]) for r in row["support"])
            for t in times:
                origin = f"week_{t:02d}"
                bank = banks[f, t]
                result = d2_frame(x, xy, fruit_id=f, week=w, scope=scopes[t], space=bank,
                                  version=version, support_max_week=support_week,
                                  evaluation_keys=evaluation_keys if row["role"] == "eval" else None)
                name = origin + "/" + row["path"]
                path = stage / name
                path.parent.mkdir(exist_ok=True)
                meta = dict(fold=scope.fold, origin=origin, key=f"{w}__{f}", a2_sha256=row["sha256"])
                with path.open("xb") as stream:
                    np.savez(stream, **meta, normal_max_week=result["normal_max_week"],
                             view_id=xy[:, 0].astype(np.int64), cell=xy[:, 1].astype(np.int64),
                             xy=xy[:, 2:], residual=result["residual"])
                payload = path.read_bytes()
                values = _aligned(payload, xy, meta, t-2, bank.audit["normal_max_week"])
                require(np.array_equal(values, result["residual"][:, 0]), "写入的残差与计算值不符")
                files[name] = sha256(payload).hexdigest()
            del result, x, xy
        require(len(files) == 3 * len(requests), "缺少历史残差")
        raw = (json.dumps(files, sort_keys=True, indent=2) + "\n").encode()
        (stage / "index.json").write_bytes(raw)
        note = dict(version=version, fold=scope.fold, seed=seed, synthetic=synthetic,
                    index_sha256=index_sha256, b2_sha256=sha256(raw).hexdigest(),
                    windows=len(requests), frames=len(files), bank_sha256=audits)
        if mixed is not None:
            note["mixed_sha256"] = _mixed_pin(mixed)
            if not synthetic:
                note["bank_versions_sha256"] = first["bank_versions_sha256"]
        if "development_filter" in first:
            note["development_filter"] = first["development_filter"]
        if inner:
            note["inner_trees"] = inner
        (stage / "audit.json").write_text(json.dumps(note, sort_keys=True, indent=2)+"\n", encoding="utf8")
        _checked(source / "index.json", index_sha256)
        require(not out.exists() and not out.is_symlink(), "输出已存在")
        stage.rename(out)
    return note
