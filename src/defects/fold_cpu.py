"""Plan a W10 follow-up fold and run CPU banks/export only after release.
Use python -m src.defects.fold_cpu. Without --execute this never fits or exports.
"""

import argparse
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

from .d2_banks import (
    build_banks,
    development_schedule,
    inspect_bank_versions,
    load_banks,
    save_banks,
)
from .d2_release import retained_keys
from .d2_residuals import export_residuals
from .refit import _checked, _normal_masks
from .refresh import INNER, bind_refresh_jobs
from .subspace import Scope, parse_json, require, tree, valid_sha


def bank_keys(items):
    """Normalize bank-specific holds without silently deduplicating a signed list."""
    require(isinstance(items, (list, tuple, set, frozenset)) and all(
        isinstance(k, (list, tuple)) and len(k) == 2 and all(isinstance(x, str) for x in k)
        for k in items), "禁入库键格式错误")
    keys = set(map(tuple, items))
    require(len(keys) == len(items), "重复禁入库键")
    return keys


def bundle(folder, digest, fold):
    """Resolve pinned private metadata without touching features or label values."""
    require(type(fold) is int and 2 <= fold <= 5, "Expected fold 2–5")
    folder = Path(folder).absolute()
    pins = parse_json(_checked(folder / "inputs.json", digest))
    root = folder / "inputs"

    def read(name):
        require(
            isinstance(name, str)
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and name in pins,
            "Invalid input path",
        )
        return _checked(root / name, pins[name])

    record = parse_json(read(f"F{fold}/scope.json"))
    inner = [INNER[fold - 1]]
    sources = []
    for item in record["sources"]:
        path = item["path"]
        require(
            path == f"F{fold}/{len(sources)}/"
            and all(pins.get(path + k + ".json") == item[k] for k in ("grant", "config", "job")),
            "Source location or digest differs from the pinned order",
        )
        sources.append(
            (read(path + "grant.json"), item["grant"], read(path + "config.json"), read(path + "job.json"))
        )
    require(sources, "Empty refresh inventory")
    for name in ("folds.json", "labels_template.jsonl", "targets_11_14.jsonl"):
        read("protocol/" + name)
    freeze = pins["frozen.json"]
    base = Scope.from_files(
        root / "protocol",
        [(root / name, pins[name]) for name in ("original.json", "candidate.json")],
        fold,
        10,
        record["sources"][0]["config"],
        a1_plan=root / "frozen.json",
        a1_plan_sha256=freeze,
        frozen_sha256=freeze,
    )
    require(
        type(record["fold"]) is int
        and type(record["seed"]) is int
        and record["seed"] == 29
        and record["inner_trees"] == inner
        and set(record["held_trees"]) == base.held
        and record["fold"] == fold
        and record["approved"] is False,
        "split mismatch",
    )
    dev = replace(base, permitted=retained_keys(base, record["development_filter"]))

    draft = development_schedule(
        dev, record["windows"], record["normal_candidates"], inner_trees=inner, excluded_frames=[]
    )

    def schedule(holds, bank_only_excluded=()):
        # A full hold drops every window using the frame. A bank restriction
        # removes only its eligibility as a normal sample, never its history.
        blocked = bank_keys(bank_only_excluded)
        held = list(map(tuple, holds))
        require(blocked <= set(draft["normal"]) and blocked.isdisjoint(held),
                "禁入库键须为初始正常候选且不得与整帧暂扣重叠")
        candidates = [k for k in record["normal_candidates"] if tuple(k) not in blocked]
        return development_schedule(
            dev, record["windows"], candidates, inner_trees=inner, excluded_frames=held
        )

    cond = (read("conditional.json"), pins["conditional.json"]) if fold in (4, 5) else None
    scope = bind_refresh_jobs(base, sources, draft["required"], conditional=cond)
    return record, dev, scope, draft, schedule, cond[1] if cond else None


def stats(s, scope):
    inner = INNER[scope.fold - 1]
    val = sum(tree(f) == inner for f, t in s["windows"])
    return {
        "fold": scope.fold,
        "frames": len(s["required"]),
        "history": len(s["history"]),
        "normal": len(s["normal"]),
        "bank_only": len(set(s["normal"]) - set(s["history"])),
        "conditional": sum(scope.refresh[k].outer for k in s["required"]),
        "groups": len(s["groups"]),
        "train": len(s["windows"]) - val,
        "validation": val,
        "paths": len(s["residual_paths"]),
    }


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True, help="Private job folder")
    p.add_argument("--bundle-sha256", required=True, help="Independent digest of inputs.json")
    p.add_argument("--fold", type=int, required=True, choices=(2, 3, 4, 5))
    p.add_argument("--plan", type=Path, help="Approved b2-d2-banks-v2 JSON, including QC holds")
    p.add_argument("--plan-sha256", help="Independent SHA-256 of the approved B plan")
    p.add_argument("--source", type=Path, help="A2 ready directory for this fold")
    p.add_argument("--labels", type=Path, help="Effective bank labels with confirmed patch exclusions")
    p.add_argument("--out", type=Path, help="Unused, independent directory")
    p.add_argument("--cache-mib", type=int, default=0)
    p.add_argument("--resume-banks", nargs=2, metavar=("PATH", "INDEX_SHA256"))
    p.add_argument("--execute", action="store_true")
    opt = p.parse_args(argv)
    record, dev, bound, initial, schedule, conditional_pin = bundle(opt.bundle, opt.bundle_sha256, opt.fold)
    print("排产", stats(initial, bound), flush=True)
    if not any((opt.plan, opt.plan_sha256, opt.source, opt.labels, opt.execute, opt.out, opt.resume_banks)):
        return
    require(not (opt.out or opt.resume_banks) or opt.execute, "指定输出或复用库时必须显式执行")
    require(
        all((opt.plan, opt.plan_sha256, opt.source, opt.labels)),
        "须提供正式计划、独立摘要、正式发布目录和许可标签",
    )
    plan = parse_json(_checked(opt.plan, opt.plan_sha256))
    check_plan(plan, opt.fold, record, bound)
    _export_job(opt, dev, bound, initial, schedule, conditional_pin, plan)


def check_plan(plan, fold, record, bound):
    """Reject a pending, wrong-fold or expanded use before opening release files."""
    require(
        bound.fold == fold
        and type(fold) is int
        and 2 <= fold <= 5
        and isinstance(plan, dict)
        and plan.get("approved", True) is True
        and plan.get("synthetic", False) is False
        and plan.get("status", "approved") in ("approved", "ready", "issued")
        and plan.get("schema") == "b2-d2-banks-v2"
        and type(plan.get("fold")) is int
        and plan["fold"] == fold
        and plan.get("allowlist_sha256") == bound.allowlist_sha256
        and type(plan.get("seed")) is int
        and plan["seed"] == 29
        and valid_sha(plan.get("index_sha256"))
        and valid_sha(plan.get("labels_sha256"))
        and plan.get("development_filter") == record["development_filter"]
        and plan.get("inner_trees") == record["inner_trees"] == [INNER[fold - 1]]
        and plan.get("evaluation_allowed") is False
        and plan.get("evaluation_keys") == []
        and plan.get("mixed") is None
        and plan.get("synthetic_bank") is False
        and plan.get("scoring_allowed", False) is False
        and all(
            plan.get(k) is True
            for k in (
                "normal_bank_allowed",
                "training_allowed",
                "residual_export_allowed",
                "quality_reviewed",
                "fold_isolation_checked",
            )
        ),
        "仅允许按本折已批准的内层建库及导出用途执行",
    )


def _export_job(opt, dev, bound, initial, schedule, conditional_pin, plan):
    narrowed = schedule(plan.get("excluded_frames", []), plan.get("bank_only_excluded", []))
    windows = narrowed["windows"]
    require(
        sorted(map(tuple, plan["windows"])) == windows
        and set(narrowed["required"]) <= set(initial["required"]),
        "窗口与本折暂扣范围不一致",
    )
    pin = plan["index_sha256"]
    index = parse_json(_checked(opt.source / "index.json", pin))
    require(
        index.get("status") == "ready"
        and index.get("fold") == opt.fold
        and index["config_sha256"] in {v.config for v in bound.refresh.values()},
        "发布版本不属于本折批准来源",
    )
    if "release_grant_sha256" in plan:
        require(
            valid_sha(plan["release_grant_sha256"])
            and index.get("provenance", {}).get("train", {}).get("grant_sha256")
            == plan["release_grant_sha256"],
            "发布许可摘要不符",
        )
    scope = replace(bound, config=index["config_sha256"])
    rows = {(r["fruit_id"], r["week"]): r for r in index["entries"]}
    normal_keys = set(narrowed["normal"])
    require(
        len(rows) == len(index["entries"])
        and set(narrowed["required"]) == set(rows)
        and all(row.get("normal_bank_allowed") is (k in normal_keys) for k, row in rows.items())
        and set(rows).isdisjoint(map(tuple, plan.get("excluded_frames", []))),
        "发布覆盖不符或包含暂扣帧",
    )
    require(
        not any(bound.refresh[k].outer for k in rows)
        or (
            plan.get("reuse_allowed") is True
            and valid_sha(conditional_pin)
            and plan.get("conditional_sha256") == conditional_pin
        ),
        "未经本折许可不能包含外层复用行",
    )
    raw = _checked(opt.labels, plan["labels_sha256"])
    normal = _normal_masks(raw, dev, real=True)
    require(set(normal) == set(narrowed["normal"]), "候选名单与质检后的许可不一致")
    for k, blocked in normal.items():
        size = rows[k]["valid_patches"]
        require(
            type(size) is int and len(blocked) < size and all(i < size for i in blocked),
            "图块排除表越界或没有可用图块",
        )
    kw = {
        "source": opt.source,
        "scope": scope,
        "plan_file": opt.plan,
        "plan_sha256": opt.plan_sha256,
        "labels_file": opt.labels,
    }
    checks = inspect_bank_versions(**kw)
    require(
        len(checks["groups"]) == len(narrowed["groups"])
        and len(checks["windows"]) == len(windows)
        and all(g["count"] > 0 for g in checks["groups"]),
        "组或窗口依赖不完整",
    )
    print("用途及依赖", stats(narrowed, scope), checks["bank_versions_sha256"], flush=True)
    if not opt.execute:
        return
    require(opt.out is not None and opt.cache_mib >= 0, "须给全新输出目录及非负缓存上限")
    out = opt.out.absolute()
    inputs = [opt.bundle.resolve(), opt.source.resolve()]
    if opt.resume_banks:
        inputs.append(Path(opt.resume_banks[0]).resolve())
    require(
        out == out.resolve()
        and not out.exists()
        and not out.is_symlink()
        and not any(out.is_relative_to(path) for path in inputs),
        "请在所有原件目录外新建输出",
    )
    out.mkdir(mode=0o700, parents=True)
    write(out / "versions.json", checks)
    if opt.resume_banks:
        banks = load_banks(**kw, bank_dir=Path(opt.resume_banks[0]), bank_index_sha256=opt.resume_banks[1])
    else:
        banks = build_banks(**kw, cache_mib=opt.cache_mib)
    stored = save_banks(banks, out / "normal_banks")
    require(
        len(stored["groups"]) == len(narrowed["groups"]) and len(stored["windows"]) == len(windows),
        "保存正常库不完整",
    )
    for item in stored["groups"].values():
        _checked(out / "normal_banks" / item["file"], item["sha256"])
        require(item["audit"]["bank_versions_sha256"] == checks["bank_versions_sha256"], "依赖版本不符")
    bank_pin = hashlib.sha256((out / "normal_banks/index.json").read_bytes()).hexdigest()
    print("正常库索引", bank_pin, flush=True)
    note = export_residuals(
        source=opt.source,
        scope=scope,
        index_sha256=pin,
        windows=windows,
        banks=banks,
        version=f"F{opt.fold}-H38-{pin[:12]}",
        out=out / "b2",
    )
    files = parse_json(_checked(out / "b2/index.json", note["b2_sha256"]))
    require(
        set(files) == set(narrowed["residual_paths"])
        and note["frames"] == len(files)
        and note["windows"] == len(windows)
        and note["synthetic"] is False
        and note["seed"] == 29
        and note["index_sha256"] == pin,
        "残差或来源不匹配",
    )
    for path, digest in files.items():
        _checked(out / "b2" / path, digest)
    audit = (out / "b2/audit.json").read_bytes()
    require(parse_json(audit) == note, "导出审计不一致")
    _checked(opt.source / "index.json", pin)
    write(
        out / "completed.json",
        dict(
            **stats(narrowed, scope),
            plan_sha256=opt.plan_sha256,
            bundle_sha256=opt.bundle_sha256,
            source_sha256=pin,
            normal_banks_sha256=bank_pin,
            b2_sha256=note["b2_sha256"],
            audit_sha256=hashlib.sha256(audit).hexdigest(),
        ),
    )
    print(out / "completed.json")


if __name__ == "__main__":
    os.umask(0o077)
    main()
