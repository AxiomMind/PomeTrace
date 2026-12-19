"""按私下审图结论交接小批量特征。未选中和失败的样本不写入交接缓存。"""
import argparse
import json
from pathlib import Path
import shutil
from statistics import fmean
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .a2_cache import FeatureStore
from .a2_allowlist import add_policy_args, load_scope
from .a2_plan import ROOT, _groups_sha, support_keys
from .plan import new_json, read_json, sha256


def summarize(rows, index, stats):
    if len(rows) != 20 or [r["slot"] for r in rows] != list(range(1, 21)):
        raise ValueError("缺失、重复或无序的计量记录")
    valid = [r for r in rows if "file_bytes" in r]
    if not valid or not all(r["background_invariant"] for r in valid):
        raise ValueError("无有效特征或背景检查失败")
    count = sum(r["valid_patches"] for r in valid)
    total = sum(r["total_patches"] for r in valid)
    size = [r["file_bytes"] for r in valid]
    mean = fmean(size)
    estimates = {k: round(mean * stats[k]) for k in ("readable", "train", "train_all_folds")}
    return dict(queries=len(rows), encoded=len(valid),
                released=sum(r["status"] == "ready" for r in index["entries"]),
                min_file_bytes=min(size), mean_file_bytes=mean, max_file_bytes=max(size),
                bytes_written=sum(size), estimated_bytes=estimates,
                peak_allocated_mib=max(r["peak_mib"] for r in rows),
                encoder_peak_allocated_mib=max(r["encode_peak_mib"] for r in valid),
                mean_pipeline_seconds=fmean(r["seconds"] for r in rows),
                mean_seg_seconds=fmean(r["seg_seconds"] for r in rows),
                mean_encoder_seconds=fmean(r["encode_seconds"] for r in valid),
                mean_write_seconds=fmean(r["write_seconds"] for r in valid),
                valid_patches=count, total_patches=total, patch_rate=count/total,
                global_rate=sum(r["global_valid"] for r in valid)/(1024*len(valid)),
                masked_fraction_in_valid=sum(r["boundary_mass"] for r in valid)/count,
                mean_removed_fraction=fmean(r["removed_fraction"] for r in valid),
                background_checks=len(valid))


def screen(entries, accept):
    if (len(entries) != 20 or [r["slot"] for r in entries] != list(range(1, 21))
            or not accept or len(set(accept)) != len(accept)
            or any(type(i) is not int or i not in range(1, 21) for i in accept)):
        raise ValueError("请按质检图提供不重复的通过序号，范围为 1–20")
    selected = []
    for entry in entries:
        if entry["status"] != "review" or entry["role"] != "train" or entry["is_pilot"] is not False:
            raise ValueError("只允许核对训练范围内的候选")
        row = dict(entry)
        if row["slot"] in accept:
            if not row.get("path") or not row.get("sha256") or row.get("reason"):
                raise ValueError("无法发布未提取成功的照片")
            row.update(status="ready")
        else:
            row.pop("path", None)
            row.pop("sha256", None)
            row.setdefault("reason", "held_for_mask_review")
        selected.append(row)
    return selected


def review_index(run, index, rows, accept):
    if (run["status"] != "awaiting_review"
            or any(run[k] != index[k] for k in ("schema", "fold", "cutoff", "config",
                                                  "config_sha256", "weights_sha256"))):
        raise ValueError("实验未完成或候选索引与运行配置不一致")
    selected = screen(index["entries"], accept)
    if len(rows) != len(selected) or any(
            (e["slot"] != m["slot"] or bool(e.get("path")) != ("file_bytes" in m))
            for e, m in zip(index["entries"], rows)):
        raise ValueError("候选索引与计量记录不一致")
    return dict(index, entries=selected)


def handoff_index(reviewed):
    """B2 的时序接口要求每颗交接果有起点帧。保留原始槽位，缺少的历史周不前移。"""
    ready = [r for r in reviewed["entries"] if r["status"] == "ready"]
    end = f"week_{reviewed['cutoff']:02d}"
    fruits = {r["fruit_id"] for r in ready if r["week"] == end}
    if not fruits:
        raise ValueError("没有通过质检的截止周帧，暂停时序交接")
    return dict(reviewed, entries=[r for r in ready if r["fruit_id"] in fruits])


def sample_sequence(ready, cutoff):
    for fruit in dict.fromkeys(e["fruit_id"] for e in ready):
        seq = sorted((e for e in ready if e["fruit_id"] == fruit), key=lambda e: e["week"])
        if [e["week"] for e in seq] == [f"week_{w:02d}" for w in range(cutoff-2, cutoff+1)]:
            return seq
    return []


def validate_batch(store, source, rows):
    """先由 FeatureStore 核验路径、角色和参考图的时间边界，再复制和回读。"""
    ready = [e for e in store.entries if e["status"] == "ready"]
    total = 0
    for e in ready:
        src = source / e["path"]
        if src.is_symlink() or not src.is_file():
            raise ValueError("候选特征文件无效")
        shutil.copyfile(src, store.root / e["path"])
        data = store.load(e["fruit_id"], e["week"], role="train")
        m = rows[e["slot"] - 1]
        mask = data["valid"]
        if (src.stat().st_size != m["file_bytes"] or int(mask.sum()) != m["valid_patches"]
                or int(mask[0].sum()) != m["global_valid"] or mask.size != m["total_patches"]
                or data["patches"][~mask].any() or not data["global_cls"].any()
                or not np.all(data["patches"][mask].any(axis=-1))):
            raise ValueError("特征格点、掩码或字节数与计量记录不符")
        total += int(mask.sum())
    fruit = list(dict.fromkeys(e["fruit_id"] for e in ready))
    batch = store.history(fruit, store.cutoff, role="train")
    if int(batch["history_valid"].sum()) != len(ready) or int(batch["valid"].sum()) != total:
        raise ValueError("历史序列有遗漏或额外图块")
    return dict(ready_patches=total, complete_windows=int(batch["history_valid"].all(axis=1).sum()),
                batch_shape=list(batch["patches"].shape))


def check_sources(run, index, plan, frozen):
    if (any(plan[k] != run[k] for k in ("fold", "cutoff", "seed", "stats"))
            or plan["frozen_sha256"] != run["config"]["frozen_sha256"]
            or len(plan["items"]) != 20 or len(index["entries"]) != 20):
        raise ValueError("抽样计划与实验不符")
    for row, entry in zip(plan["items"], index["entries"]):
        fruit, week = row["fruit_id"], row["week"]
        keys = support_keys(frozen, plan["fold"], plan["cutoff"], fruit, week)
        refs = [dict(week=k.split("__")[0], fruit_id=k.split("__")[1]) for k in keys]
        if (fruit, week, refs) != (entry["fruit_id"], entry["week"], entry["support"]):
            raise ValueError("候选顺序或支持清单与原计划不符")


def release(folder, accept, device, plan_path, quality_sha256, *, policies):
    from .a2_bridge import check_forward

    folder = folder.resolve()
    dest = folder / "release"
    if dest.exists():
        raise FileExistsError("保留既有交接版本，请另建版本复查")
    run = read_json(folder / "run.json")
    plan = read_json(plan_path)
    scope = load_scope(ROOT, policies, fold=plan["fold"], cutoff=plan["cutoff"])
    scope.check_plan(plan)
    if run["config"].get("allowlist_sha256") != scope.digest:
        raise ValueError("提取时的开发许可与本次不符")
    frozen = ROOT / "local/a1/frozen.json"
    digests = {k: sha256(folder / k) for k in
               ("candidates.json", "quality.jpg", "measurements.jsonl")}
    # 首批试跑的 run 文件未自动记录三份摘要。放行时必须独立提供已复看的图像摘要。
    if (sha256(plan_path) != run["plan_sha256"] or sha256(frozen) != plan["frozen_sha256"]
            or _groups_sha(ROOT / "protocol/folds.json") != plan["groups_sha256"]
            or digests["quality.jpg"] != quality_sha256
            or ("artifact_sha256" in run and digests != run["artifact_sha256"])):
        raise ValueError("计划、冻结版本、协议、计量记录或质检图已变化")
    rows = [json.loads(line) for line in
            (folder / "measurements.jsonl").read_text(encoding="utf8").splitlines()]
    index = review_index(run, read_json(folder / "candidates.json"), rows, accept)
    check_sources(run, index, plan, read_json(frozen))
    index.update(groups_sha256=plan["groups_sha256"], plan_sha256=run["plan_sha256"])
    index = handoff_index(index)
    report = summarize(rows, index, run["stats"])
    cfg = {key: index[key] for key in ("fold", "cutoff", "config_sha256")}
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        out = Path(tmp) / "release"
        root = out / "handoff"
        root.mkdir(parents=True)
        new_json(root / "index.json", index)
        store = FeatureStore(root, **cfg, scope=scope)
        report.update(validate_batch(store, folder / "candidates", rows))
        report["forward"] = check_forward(store, device=device)
        ready = [e for e in store.entries if e["status"] == "ready"]
        sample = sample_sequence(ready, store.cutoff) or [
            next(r for r in ready if r["week"] == f"week_{store.cutoff:02d}")]
        archive = out / "sample.zip"
        with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=2) as z:
            z.writestr("index.json", json.dumps(dict(index, entries=sample), indent=2))
            for e in sample:
                z.write(root / e["path"], e["path"])
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("交接压缩包校验失败")
        new_json(out / "review.json", dict(accepted=sorted(accept), released=[r["slot"] for r in ready],
                                           index_sha256=sha256(root / "index.json"),
                                           sample_sha256=sha256(archive),
                                           artifact_sha256=digests))
        report.update(sample_frames=len(sample), loop_seconds=run["loop_seconds"])
        new_json(out / "pilot_summary.json", report)
        out.rename(dest)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_args(parser)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--plan", type=Path, default=ROOT / "local/a2-input/pilot.json")
    parser.add_argument("--quality-sha256", required=True, help="已复看的质检图 SHA-256")
    parser.add_argument("--accept", type=int, nargs="+", required=True, help="质检图中确认可交接的序号")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    release(args.folder, args.accept, args.device, args.plan, args.quality_sha256, policies=args.policy)
