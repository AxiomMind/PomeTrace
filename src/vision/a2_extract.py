"""只处理预先锁定的 20 张训练图。先保存候选，复看后由 a2_release 导出可用项。"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw

from .a1 import ROOT, _commit, _image
from .a2_cache import config_digest
from .a2_allowlist import add_policy_args
from .a2_plan import _image as source_path, load_plan, support_keys
from .a2_views import main_component, make_views
from .insid3_backend import Insid3Backend, WEIGHT_SHA256, INSID3_COMMIT, DINOV3_COMMIT
from .masks import load_mask, save_mask
from .plan import new_json, sha256


def utc():
    return datetime.now(timezone.utc)


def config(plan, commit):
    return dict(commit=commit, frozen_sha256=plan["frozen_sha256"], groups_sha256=plan["groups_sha256"],
                allowlist_sha256=plan["allowlist_sha256"],
                insid3_commit=INSID3_COMMIT, dinov3_commit=DINOV3_COMMIT,
                segmentation_size=1024, support_policy="training_tree_other_fruit_through_query_week",
                component="largest_8_connected", background_rgb=[124, 116, 104],
                views=["full", "TL", "TR", "BL", "BR"], local_fraction=0.6,
                image_size=512, patch_size=16, valid_min_fraction=0.5,
                coords="original_xy_patch_centres", feature_dim=1024,
                encoder_autocast="bfloat16", cache_dtype="float16")


class Extractor(Insid3Backend):
    """分割与特征共用一份冻结的编码器。"""

    def encode(self, views):
        torch = self._torch
        encoder = self._model.encoder
        if encoder.training or any(p.requires_grad for p in encoder.parameters()):
            raise RuntimeError("必须冻结编码器且处于评估模式")
        pixels = np.stack([np.asarray(v) for v in views])
        with torch.inference_mode():
            x = torch.from_numpy(pixels).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2) / 255
            mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
            std = x.new_tensor([.229, .224, .225])[None, :, None, None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = encoder.forward_features(((x - mean) / std).contiguous())
            patches = outputs["x_norm_patchtokens"].half().cpu().numpy()
            cls = outputs["x_norm_clstoken"][0].half().cpu().numpy()
        if (patches.shape != (5, 1024, 1024) or cls.shape != (1024,)
                or not np.isfinite(patches).all() or not np.isfinite(cls).all()):
            raise ValueError("DINOv3 图块、CLS 维数或数值异常")
        return patches, cls


def diagnostic(image, raw, main, index):
    """私有质检图。并排显示原图与取样区域，橙色为移除的连通域。"""
    small = image.resize((214, 214))
    rgb = np.asarray(small)
    masks = [np.asarray(Image.fromarray(m).resize(small.size, Image.Resampling.NEAREST))
             for m in (raw, main)]
    check = np.where(masks[1][..., None], rgb, np.uint8(28))
    check[masks[0] & ~masks[1]] = [255, 145, 32]
    row = Image.new("RGB", (432, 236), (20, 25, 30))
    row.paste(small)
    row.paste(Image.fromarray(check), (216, 0))
    ImageDraw.Draw(row).text((4, 216), f"{index:02d}   input    |    selected foreground", fill="white")
    return row


def references(plan, frozen, row, data, mask_dir, pool):
    keys = support_keys(frozen, plan["fold"], plan["cutoff"], row["fruit_id"], row["week"])
    for key in keys:
        if key in pool:
            continue
        item = frozen["items"][key]
        week, fruit = key.split("__")
        path = source_path(data, dict(path=item["path"], fruit_id=fruit, week=week))
        mask = mask_dir / (key + ".png")
        if (not path.is_relative_to((data / "附件1").resolve())
                or sha256(path) != item["image_sha256"] or sha256(mask) != item["mask_sha256"]):
            raise ValueError("支持图或掩膜与冻结摘要不一致")
        image = _image(path)
        pool[key] = (image, load_mask(mask, image.size))
    return [pool[k] for k in keys], [dict(week=k.split("__")[0], fruit_id=k.split("__")[1]) for k in keys]


def process(engine, image, refs):
    cuda = engine._torch.cuda
    cuda.synchronize()
    start = time.perf_counter()
    raw = engine.predict(refs, image)
    stats = dict(seg_seconds=engine.last_stats["seconds"],
                 seg_peak_mib=engine.last_stats["peak_allocated_mib"])
    if not raw.any():
        stats.update(seconds=time.perf_counter()-start, peak_mib=stats["seg_peak_mib"])
        return raw, raw, None, dict(stats, reason="empty_segmentation")
    main = main_component(raw)
    views, boxes, coords, coverage = make_views(image, main)
    valid = coverage >= .5
    stats.update(mask_fraction=float(main.mean()),
                 removed_fraction=1-float(main.sum())/float(raw.sum()))
    if not valid[0].any():
        stats.update(seconds=time.perf_counter()-start, peak_mib=stats["seg_peak_mib"])
        return raw, main, None, dict(stats, reason="no_global_foreground")
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    before = time.perf_counter()
    patches, cls = engine.encode(views)
    cuda.synchronize()
    stats.update(encode_seconds=time.perf_counter()-before,
                 encode_peak_mib=cuda.max_memory_allocated()/2**20)
    patches[~valid] = 0
    stats.update(seconds=time.perf_counter()-start, peak_mib=max(stats["seg_peak_mib"], stats["encode_peak_mib"]),
                 valid_patches=int(valid.sum()), total_patches=int(valid.size),
                 global_valid=int(valid[0].sum()), boundary_mass=float((1-coverage[valid]).sum()))
    # 仅作背景敏感性检查。保持掩膜不变，替换掩膜外像素后，送入编码器的五张图应逐字节一致。
    variant = image.copy()
    variant.paste((255, 0, 255), (0, 0, image.width, image.height), Image.fromarray(~main))
    other = make_views(variant, main)[0]
    stats["background_invariant"] = all(a.tobytes() == b.tobytes() for a, b in zip(views, other))
    if not stats["background_invariant"]:
        raise RuntimeError("固定掩膜外像素改变了编码输入")
    return raw, main, dict(patches=patches, valid=valid, coords=coords, coverage=coverage,
                           boxes=boxes, global_cls=cls, image_hw=np.array(main.shape, dtype=np.int32)), stats


def extract(plan_path, data, deps, *, policies):
    import torch
    commit = _commit(ROOT)
    frozen_path = ROOT / "local/a1/frozen.json"
    plan, frozen = load_plan(plan_path, data, frozen_path, ROOT / "protocol/folds.json", policies=policies)
    if len(plan["items"]) != 20:
        raise ValueError("小批量固定为 20 张")
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("请提供单张支持 BF16 的 GPU")
    if shutil.disk_usage(ROOT).free < 2 * 2**30:
        raise OSError("小批量实验至少预留 2 GiB")
    torch.manual_seed(plan["seed"])
    np.random.seed(plan["seed"])
    start = utc()
    folder = ROOT / "local/runs/A2" / f"pilot-{start:%Y%m%dT%H%M%S%fZ}-{commit[:8]}"
    candidates = folder / "candidates"
    candidates.mkdir(parents=True, exist_ok=False)
    print("A2", folder.name, flush=True)
    cfg = config(plan, commit)
    digest = config_digest(cfg)
    meta = dict(schema=1, fold=plan["fold"], cutoff=plan["cutoff"], config=cfg,
                config_sha256=digest, weights_sha256=WEIGHT_SHA256)
    record = dict(task="A2", started=start.isoformat(), run_id=folder.name, commit=commit,
                  seed=plan["seed"], plan_sha256=sha256(plan_path), stats=plan["stats"], **meta)
    new_json(folder / "start.json", record)
    try:
        engine = Extractor(deps / "INSID3", deps / "dinov3",
                           deps / "weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
        record["environment"] = engine.environment
        pool = {}
        def refs(row):
            return references(plan, frozen, row, data, frozen_path.parent / "masks", pool)

        # 预热复用第一张训练查询图，沿用该图的异果支持，不新增查询图或计入指标。
        warm, _ = refs(plan["items"][0])
        engine.predict(warm, _image(source_path(data, plan["items"][0])))
        engine.encode(make_views(*warm[0])[0])
        torch.cuda.synchronize()
        entries = []
        sheet = Image.new("RGB", (432*4, 236*5))
        loop_start = time.perf_counter()
        with (folder / "measurements.jsonl").open("x", encoding="utf8") as log:
            for i, row in enumerate(plan["items"], 1):
                supports, source = refs(row)
                image = _image(source_path(data, row))
                raw, main, arrays, stats = process(engine, image, supports)
                key = row["week"] + "__" + row["fruit_id"]
                save_mask(folder / "segmentations" / (key + ".png"), raw)
                sheet.paste(diagnostic(image, raw, main, i), (432*((i-1)%4), 236*((i-1)//4)))
                entry = dict(fruit_id=row["fruit_id"], week=row["week"], support=source,
                             role="train", is_pilot=False, status="review", slot=i)
                if arrays is not None:
                    path = candidates / (key + ".npz")
                    before = time.perf_counter()
                    with path.open("xb") as f:
                        np.savez(f, **arrays, key=key, fold=plan["fold"], cutoff=plan["cutoff"],
                                 weights_sha256=WEIGHT_SHA256, config_sha256=digest)
                    stats.update(write_seconds=time.perf_counter()-before, file_bytes=path.stat().st_size)
                    entry.update(path=path.name, sha256=sha256(path))
                else:
                    entry.update(reason=stats["reason"])
                entries.append(entry)
                log.write(json.dumps(dict(slot=i, **stats), allow_nan=False) + "\n")
                log.flush()
                print(i, "/20", "encoded" if arrays is not None else "review", flush=True)
        record["loop_seconds"] = time.perf_counter() - loop_start
        sheet.save(folder / "quality.jpg", quality=92)
        new_json(folder / "candidates.json", dict(**meta, entries=entries))
        record["artifact_sha256"] = {k: sha256(folder / k) for k in
                                     ("candidates.json", "quality.jpg", "measurements.jsonl")}
        record.update(status="awaiting_review", finished=utc().isoformat())
    except BaseException as exc:
        record.update(status="failed", error=type(exc).__name__, finished=utc().isoformat())
        raise
    finally:
        new_json(folder / "run.json", record)
    print("Review required:", folder.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_args(parser)
    parser.add_argument("--plan", type=Path, default=ROOT / "local/a2-input/pilot.json")
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--deps", type=Path, default=ROOT / "local/a1-deps")
    args = parser.parse_args()
    extract(args.plan, args.data, args.deps, policies=args.policy)
