"""Write separate D2 residuals without copying the A2 patch tensor or fitting any bank.

The caller supplies the authorized window list and pre-fitted B2 banks. A W10 source
index is verified as W10 even when the query uses a much earlier origin.
"""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bridge import _check_source, _check_versions, _read_verified, d2_frame
from .refit import BANK_SEED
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


def _source(source, pin, scope, synthetic, evaluation):
    path = source / "index.json"
    require(path.resolve() == path.absolute() and path.is_file(), "源索引缺失或重定向")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "A2 索引摘要错误")
    index = parse_json(raw)
    _check_versions(index, scope)
    cfg = index["config"]
    require(cfg.get("support_policy") == "training_tree_other_fruit_through_query_week"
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
        _check_source(row, scope, role)
        if not synthetic:
            require(row.get("training_allowed") is (role == "train")
                    and (role == "train" or (row.get("evaluation_allowed") is True
                                            and row.get("normal_bank_allowed") is False)),
                    "行级用途未核准或与角色不符")
        result[k] = row
    return result


def _plan(scope, entries, banks, windows, synthetic, index_sha256):
    requests = list(windows)
    require(requests and len(requests) == len(set(requests)) and set(requests) == banks.keys(),
            "窗口重复、缺失或与正常库分配不同")
    seeds, plans = set(), set()
    windows_sha256 = fingerprint(sorted(requests))
    for f, t in requests:
        bank = banks[f, t]
        query = at_origin(scope, t)
        held = tree(f) in scope.held
        require((t == 10) == held and not (held and synthetic), "开发起点限 3–9 周，留出仅限第 10 周")
        require(all((f, f"week_{i:02d}") in entries for i in range(t-2, t+1)), "历史帧不完整")
        a = bank.audit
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
            plans.add(a["plan_sha256"])
            eligible = {fid for fid, week in query.permitted if week_number(week) <= t-2}
            require(bank.members <= eligible and a.get("training_allowed") is True
                    and a.get("policy_pins") == list(query.policy_pins)
                    and a.get("allowlist_sha256") == query.allowlist_sha256
                    and type(a.get("through")) is int and a["normal_max_week"] <= a["through"] <= t-2,
                    "正常库缺少对应起点的有效凭据")
        seeds.add(a["seed"])
    require(len(plans) <= 1, "同一份 D2 索引不能混用建库计划")
    require(len(seeds) == 1, "同一份 D2 索引不能混用正常库种子")
    return sorted(requests), seeds.pop()


def export_residuals(*, source, index_sha256, scope, windows, banks, version, out,
                     evaluation_keys=frozenset()):
    """Assemble one fold's b2/ in a new directory. Does not issue a training manifest."""
    source, out = Path(source), Path(out)
    require(isinstance(version, str) and version.strip() and version != "synthetic" and valid_sha(index_sha256)
            and not out.exists() and not out.is_symlink() and out.absolute() == out.resolve(),
            "需要版本、摘要和全新输出目录")
    synthetic = version == "b2-interface-only"
    require(isinstance(evaluation_keys, (set, frozenset)) and evaluation_keys <= scope.held_candidates
            and (not synthetic or not evaluation_keys), "留出核准范围无效")
    require(at_origin(scope, 10) == scope, "来源摘要或范围异常")
    entries = _source(source, index_sha256, scope, synthetic, evaluation_keys)
    requests, seed = _plan(scope, entries, banks, windows, synthetic, index_sha256)
    files, audits = {}, {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "b2"
        stage.mkdir(mode=0o700)
        for f, t in requests:
            origin = f"week_{t:02d}"
            bank = banks[f, t]
            query = at_origin(scope, t)
            audits[f"{origin}/{f}"] = fingerprint(bank.audit)
            for i in range(t-2, t+1):
                w = f"week_{i:02d}"
                row = entries[f, w]
                x, xy = _read_verified(source, row, scope)
                result = d2_frame(x, xy, fruit_id=f, week=w, scope=query, space=bank, version=version,
                                  support_max_week=max(week_number(r["week"]) for r in row["support"]),
                                  evaluation_keys=evaluation_keys if row["role"] == "eval" else None)
                name = origin + "/" + row["path"]
                path = stage / name
                path.parent.mkdir(exist_ok=True)
                with path.open("xb") as stream:
                    np.savez(stream, fold=scope.fold, origin=origin, key=f"{w}__{f}",
                             a2_sha256=row["sha256"], normal_max_week=result["normal_max_week"],
                             view_id=xy[:, 0].astype(np.int64), cell=xy[:, 1].astype(np.int64),
                             xy=xy[:, 2:], residual=result["residual"])
                files[name] = sha256(path.read_bytes()).hexdigest()
        require(len(files) == 3 * len(requests), "缺少历史残差")
        raw = (json.dumps(files, sort_keys=True, indent=2) + "\n").encode()
        (stage / "index.json").write_bytes(raw)
        note = dict(version=version, fold=scope.fold, seed=seed, synthetic=synthetic,
                    index_sha256=index_sha256, b2_sha256=sha256(raw).hexdigest(),
                    windows=len(requests), frames=len(files), bank_sha256=audits)
        (stage / "audit.json").write_text(json.dumps(note, sort_keys=True, indent=2)+"\n", encoding="utf8")
        require(not out.exists() and not out.is_symlink(), "输出已存在")
        stage.rename(out)
    return note
