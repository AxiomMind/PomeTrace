"""单折开发缓存。默认仅核算空间，显式执行时按帧保存待质检候选。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import numpy as np

from .a1 import ROOT, _commit, _image
from .a2_allowlist import add_policy_args, load_scope, _unique
from .a2_cache import _check_views, config_digest
from .a2_extract import Extractor, config, process, references
from .a2_plan import _image as source_path, _tree, _week, support_keys
from .insid3_backend import WEIGHT_SHA256
from .plan import read_json, sha256

FRAME = 11 * 2**20  # 实测稠密 NPZ 约 10.07 MiB，向上预留
RESERVE = 3 * 2**30
PILOT_SECONDS = 51.50403805496171 / 20


def budget(counts):
    if not counts or any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("无效帧数")
    return dict(frames=sum(counts), peak_bytes=max(counts)*FRAME + RESERVE,
                retained_bytes=sum(counts)*FRAME + RESERVE,
                estimated_seconds=round(sum(counts)*PILOT_SECONDS))


def check_approval(path, pin, scope):
    """仅核对组内另发的逐折提取授权，不授予监督训练权。"""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("提取授权摘要不符")
    record = json.loads(raw, object_pairs_hook=_unique)
    if (record.get("schema") != "A2-extraction-v1"
            or record.get("extraction_allowed") is not True
            or record.get("scope_sha256") != scope.digest):
        raise ValueError("未授权本折、本截止周或本版许可")


def atomic_json(path, value):
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as tmp:
        json.dump(value, tmp, ensure_ascii=False, allow_nan=False)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def cache_rows(folder, scope, digest, rows, writer, *, reserve=RESERVE):
    """一个目录一个写入者。先持久化摘要，再发布帧，中断后可从临时帧恢复。"""
    folder.mkdir(parents=True, exist_ok=True)
    keys = [(r["fruit_id"], r["week"]) for r in rows]
    if not keys or len(keys) != len(set(keys)) or not set(keys) <= scope.permitted:
        raise ValueError("空批次、重复或许可外果周")
    identity = dict(fold=scope.fold, cutoff=scope.cutoff, config=digest,
                    allowlist=scope.digest, inputs=config_digest(dict(rows=rows)))
    state = folder / "state.json"
    if state.is_symlink() or folder.is_symlink():
        raise ValueError("拒绝批次重定向")
    if state.exists():
        if read_json(state) != identity:
            raise ValueError("缓存批次、输入或许可已变化，请使用新目录")
    else:
        if any(folder.iterdir()):
            raise ValueError("目录非空且缺少批次记录")
        atomic_json(state, identity)
    entries = []
    for row, (fid, week) in zip(rows, keys):
        _tree(fid)
        _week(week)
        key = week + "__" + fid
        target = folder / (key + ".npz")
        marker = folder / (key + ".json")
        partial = folder / (key + ".part")
        if any(p.is_symlink() for p in (target, marker, partial)):
            raise ValueError("拒绝缓存重定向")
        if marker.exists():
            entry = read_json(marker)
            if (entry.get("role") != "train" or entry.get("is_pilot") is not False
                    or entry.get("image_sha256") != row.get("image_sha256")
                    or target.is_file() == partial.is_file()):
                raise ValueError("续跑帧缺失或元数据不符")
            path = target if target.exists() else partial
            if (entry["fruit_id"], entry["week"], entry["path"], entry["status"]) != (
                    fid, week, target.name, "review") or sha256(path) != entry["sha256"]:
                raise ValueError("已完成帧损坏，停止续跑")
        else:
            if target.exists():
                raise ValueError("存在无摘要的帧，拒绝覆盖")
            if shutil.disk_usage(folder).free < FRAME + reserve:
                raise OSError("空间不足，保留已完成帧")
            with partial.open("wb") as file:
                extra = writer(row, file)
                file.flush()
                os.fsync(file.fileno())
            entry = dict(extra, fruit_id=fid, week=week, role="train", is_pilot=False,
                         status="review", path=target.name, sha256=sha256(partial))
            if partial.stat().st_size > FRAME or shutil.disk_usage(folder).free < reserve:
                raise OSError("帧超预算或余量不足，暂停写入")
            atomic_json(marker, entry)
        if not target.exists():
            os.replace(partial, target)
        if hasattr(scope, "accepts") and not scope.accepts(dict(entry, status="ready")):
            raise ValueError("帧支持集与许可不符")
        entries.append(entry)
    return entries


def plan_rows(scope, frozen):
    rows = []
    for line in (ROOT / "local/attachment1_index.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        key = row["fruit_id"], row["week"]
        if key in scope.permitted:
            if row["readable"] is not True or row["in_target_set"] is not False:
                raise ValueError("许可与图像索引冲突")
            support_keys(frozen, scope.fold, scope.cutoff, *key)
            rows.append({k: row[k] for k in ("fruit_id", "week", "path")})
    if len(rows) != len(scope.permitted) or {(r["fruit_id"], r["week"]) for r in rows} != scope.permitted:
        raise ValueError("图像索引不完整或重复")
    return rows


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    add_policy_args(cli)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--fold", type=int)
    group.add_argument("--all-folds", action="store_true", help="仅汇总五折，不执行")
    cli.add_argument("--cutoff", required=True, type=int)
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--approval", nargs=2, metavar=("PATH", "SHA256"))
    cli.add_argument("--data", type=Path, default=ROOT.parent / "data")
    cli.add_argument("--deps", type=Path, default=ROOT / "local/a1-deps")
    args = cli.parse_args(argv)
    if args.execute and (args.all_folds or not args.approval):
        cli.error("执行须选单折并提供独立提取授权")
    frozen_path = ROOT / "local/a1/frozen.json"
    raw = frozen_path.read_bytes()
    frozen = json.loads(raw, object_pairs_hook=_unique)
    plans = []
    for fold in range(1, 6) if args.all_folds else [args.fold]:
        scope = load_scope(ROOT, args.policy, fold=fold, cutoff=args.cutoff)
        if hashlib.sha256(raw).hexdigest() != scope.frozen_sha256:
            raise ValueError("冻结文件发生变化")
        rows = plan_rows(scope, frozen)
        plans.append(dict(fold=fold, frames=len(rows), scope_sha256=scope.digest))
    totals = budget([p["frames"] for p in plans])
    free = shutil.disk_usage(ROOT).free
    print(json.dumps(dict(plans=plans, cutoff=args.cutoff, budget_bytes=totals["peak_bytes"],
                          free_bytes=free, fits_one_at_a_time=free >= totals["peak_bytes"],
                          training_allowed=False, dry_run=not args.execute, **totals)))
    if not args.execute:
        return
    check_approval(Path(args.approval[0]), args.approval[1], scope)
    plan = dict(fold=scope.fold, cutoff=scope.cutoff, groups_sha256=scope.groups_sha256,
                frozen_sha256=scope.frozen_sha256, allowlist_sha256=scope.digest)
    cfg = config(plan, _commit(ROOT))
    digest = config_digest(cfg)
    folder = ROOT / "local/runs/A2/folds" / f"f{scope.fold}-w{scope.cutoff:02d}" / digest
    for row in rows:
        row["image_sha256"] = sha256(source_path(args.data, row))
    pool = {}
    engine = None

    def encode(row, file):
        nonlocal engine
        if engine is None:
            engine = Extractor(args.deps / "INSID3", args.deps / "dinov3",
                               args.deps / "weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
        refs, support = references(plan, frozen, row, args.data, ROOT / "local/a1/masks", pool)
        path = source_path(args.data, row)
        if sha256(path) != row["image_sha256"]:
            raise ValueError("图像版本变化")
        _, _, arrays, stats = process(engine, _image(path), refs)
        if arrays is None:
            raise ValueError("分割异常，请复核后另建版本")
        _check_views(arrays)
        np.savez(file, **arrays, key=row["week"]+"__"+row["fruit_id"], fold=scope.fold,
                 cutoff=scope.cutoff, weights_sha256=WEIGHT_SHA256, config_sha256=digest)
        return dict(support=support, image_sha256=row["image_sha256"], valid_patches=stats["valid_patches"])

    entries = cache_rows(folder, scope, digest, rows, encode)
    atomic_json(folder / "candidates.json", dict(schema=1, config=cfg, config_sha256=digest,
                weights_sha256=WEIGHT_SHA256, entries=entries, training_allowed=False, **plan))


if __name__ == "__main__":
    main()
