"""Checkpoint and audit authorized fresh segmentations, one fold at a time."""
import json
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp
import time

import numpy as np
from PIL import Image

from .a1 import _image
from .a2_allowlist import _unique
from .a2_cache import config_digest, _ARRAYS, _check_views
from .a2_extract import Extractor, process, references
from .a2_fold import FRAME, RESERVE
from .a2_inner import require, canonical
from .a2_plan import _image as source_path
from .a2_views import main_component, make_views
from .insid3_backend import WEIGHT_SHA256, check_assets
from .masks import save_mask, load_mask
from .plan import sha256


def key(row):
    return row["week"] + "__" + row["fruit_id"]


def checked_path(data, row):
    path = source_path(data, row)
    require(sha256(path) == row["image_sha256"], "Query image changed")
    return path


def preflight(root, data, deps, assets, frozen):
    wanted = {key(r): r for r in assets["frames"]}
    paths = {}
    with (root / "local/attachment1_index.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            r = json.loads(line, object_pairs_hook=_unique)
            k = key(r)
            if k in wanted:
                require(k not in paths and r["readable"] is True and r["in_target_set"] is False,
                        "Duplicate, unreadable or target query")
                paths[k] = r["path"]
    require(paths.keys() == wanted.keys(), "Incomplete image index")
    rows = [dict(r, path=paths[key(r)]) for r in assets["frames"]]
    for row in rows:
        checked_path(data, row)
    for k, item in assets["support_assets"].items():
        # Eval jobs bind identity in the frozen key, inner jobs repeat it in the row.
        week, fid = k.split("__")
        require(item.get("week", week) == week and item.get("fruit_id", fid) == fid,
                "Support identity disagrees with key")
        ref = frozen["items"][k]
        require(all(item[field] == ref[field] for field in ("image_sha256", "mask_sha256")),
                "Support pins disagree with frozen assets")
        checked_path(data, dict(item, week=week, fruit_id=fid, path=ref["path"]))
        mask = root / "local/a1/masks" / (k + ".png")
        require(not mask.is_symlink() and sha256(mask) == item["mask_sha256"], "Support mask changed")
    models = (deps / "INSID3", deps / "dinov3",
              deps / "weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
    check_assets(*models)
    return rows, models


def metadata(row, cfg):
    return dict(key=key(row), fold=row.get("fold", 1), cutoff=10, config_sha256=cfg, weights_sha256=WEIGHT_SHA256)


def identity(row, cfg):
    support = [dict(week=w, fruit_id=f) for w, f in (k.split("__") for k in row["support"])]
    return dict(**metadata(row, cfg), fruit_id=row["fruit_id"], week=row["week"], role=row["role"],
                status="review", is_pilot=False, image_sha256=row["image_sha256"], support=support,
                path=key(row) + ".npz", support_max_week=max(r["week"] for r in support),
                priority="single_support" if len(support) == 1 else "normal",
                revision=False, human_reviewed=False, latest_input_week=row["week"])


def verified_record(folder, row, cfg):
    frame = folder / "qc" / key(row)
    marker = frame / "entry.json"
    require(not frame.is_symlink() and not marker.is_symlink(), "Redirected frame")
    entry = json.loads(marker.read_bytes(), object_pairs_hook=_unique)
    for field, value in identity(row, cfg).items():
        require(canonical(entry[field]) == canonical(value), "Checkpoint identity mismatch")
    staged, final = frame / entry["path"], folder / entry["path"]
    require(not staged.is_symlink() and not final.is_symlink()
            and staged.exists() != final.exists(), "Missing or duplicate NPZ")
    require(sha256(staged if staged.exists() else final) == entry["sha256"], "Feature digest mismatch")
    for name, field in [("mask.png", "mask_sha256"), ("raw.png", "raw_sha256")]:
        path = frame / name
        require(not path.is_symlink() and sha256(path) == entry[field], "Frame digest mismatch")
    return entry


def checkpoint(folder, row, cfg, writer):
    """Single writer: commit the directory first, then promote the verified NPZ."""
    frame = folder / "qc" / key(row)
    target = folder / (key(row) + ".npz")
    require(not frame.is_symlink() and not target.is_symlink(), "Redirected checkpoint")
    if not frame.exists():
        require(not target.exists(), "Untracked NPZ")
        stage = Path(mkdtemp(prefix=".pending-", dir=frame.parent))
        entry = identity(row, cfg)
        raw, mask, arrays, stats = writer(row)
        require(arrays is not None and stats["background_invariant"] is True, "Segmentation failed")
        _check_views(arrays)
        save_mask(stage / "raw.png", raw)
        save_mask(stage / "mask.png", mask)
        path = stage / entry["path"]
        with path.open("xb") as stream:
            np.savez(stream, **arrays, **metadata(row, cfg))
            stream.flush()
            os.fsync(stream.fileno())
        entry.update(sha256=sha256(path), mask_sha256=sha256(stage / "mask.png"),
                     raw_sha256=sha256(stage / "raw.png"), stats=stats,
                     valid_patches=stats["valid_patches"])
        (stage / "entry.json").write_bytes(canonical(entry))
        stage.rename(frame)
    entry = verified_record(folder, row, cfg)
    if not target.exists():
        (frame / target.name).rename(target)
    return entry


def inspect_npz(folder, row, cfg):
    entry = verified_record(folder, row, cfg)
    path = folder / entry["path"]
    require(path.is_file(), "Unfinished feature checkpoint")
    meta = metadata(row, cfg)
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == _ARRAYS.keys() | meta.keys() and len(z.files) == len(set(z.files)),
                "Wrong NPZ fields")
        for k, expected in meta.items():
            v = z[k]
            require(v.shape == () and canonical(v.item()) == canonical(expected), "Wrong NPZ identity")
        arrays = {name: z[name] for name in _ARRAYS}
    _check_views(arrays)
    valid, stats = arrays["valid"], entry["stats"]
    require(int(valid.sum()) == entry["valid_patches"] == stats["valid_patches"]
            and int(valid[0].sum()) == stats["global_valid"] and stats["background_invariant"] is True
            and not arrays["patches"][~valid].any(), "Patch quality mismatch")
    frame = path.parent / "qc" / key(row)
    size = tuple(map(int, arrays["image_hw"][::-1]))
    mask = load_mask(frame / "mask.png", size)
    require(np.array_equal(main_component(load_mask(frame / "raw.png", size)), mask),
            "Selected mask differs from segmentation")
    _, boxes, coords, coverage = make_views(Image.new("RGB", size), mask)
    for k, value in (("boxes", boxes), ("coords", coords), ("coverage", coverage)):
        require(np.array_equal(value, arrays[k]), "Mask and features misaligned")
    return entry, dict(key=key(row), bytes=path.stat().st_size, feature_sha256=entry["sha256"],
                       mask_sha256=entry["mask_sha256"], role=row["role"],
                       query_week=row["week"], support_max_week=entry["support_max_week"],
                       revision=False, **stats)


def publish(path, raw):
    """Idempotent exact replay only. Do not replace a previous file."""
    require(not path.is_symlink(), "Redirected output")
    if path.exists():
        require(path.read_bytes() == raw, "Output already exists with different content")
    else:
        with path.open("xb") as dst:
            dst.write(raw)


def audit(folder, rows, docs, assets):
    cfg = docs["request"]["actual_config_sha256"]
    require({p.stem for p in folder.glob("*.npz")} == {key(r) for r in rows}, "Incomplete batch")
    entries, checks = zip(*(inspect_npz(folder, r, cfg) for r in rows))
    evaluation = docs["request"].get("role") == "eval"
    require(all((r["role"] == "eval") == evaluation for r in rows), "Mixed frame roles")
    fold = entries[0]["fold"]
    require(fold == docs["request"].get("fold", fold) == assets.get("fold", fold)
            and all(e["fold"] == fold for e in entries), "Mixed or incorrect fold")
    inner = [] if evaluation else docs["config"].get("inner_trees", [9])
    require(evaluation or inner == docs["request"].get("inner_trees", inner), "Wrong inner tree binding")
    index = dict(schema=1, fold=fold, cutoff=10, inner_trees=inner, config_sha256=cfg,
                 config=docs["config"], weights_sha256=WEIGHT_SHA256, status="review",
                 training_allowed=False, publication_allowed=False, entries=entries,
                 **{k: docs["config"][k] for k in ("allowlist_sha256", "groups_sha256", "frozen_sha256")})
    if evaluation:
        index.update(role="eval", evaluation_allowed=False, normal_bank_allowed=False,
                     scoring_allowed=False, support_allowed=False, synthetic=False)
        for entry in entries:
            entry.update(training_allowed=False, evaluation_allowed=False, normal_bank_allowed=False,
                         scoring_allowed=False, support_allowed=False)
    summary = dict(frames=len(entries), cpu_readback=len(checks), status="review", ready=0,
                   npz_bytes=sum(c["bytes"] for c in checks),
                   valid_patches=sum(c["valid_patches"] for c in checks),
                   peak_mib=max(c["peak_mib"] for c in checks),
                   processing_seconds=sum(c["seconds"] for c in checks))
    for name, value in (("candidates", index), ("checks", dict(rows=checks, index_sha256=config_digest(index))),
                        ("support", assets["support_assets"]), ("summary", summary)):
        publish(folder / (name + ".json"), canonical(value))
    publish(folder / "FEATURES.sha256", "".join(e["sha256"] + "  " + e["path"] + "\n"
                                               for e in entries).encode())
    print(json.dumps(summary))


def check_slot(end, quota, free, remaining, minutes=30):
    require(minutes in (15, 30, 45) and end and 15 < end - time.time() <= minutes * 60,
            "Need current D slot within requested time")
    require(quota and min(free, quota) >= RESERVE + remaining * (FRAME + 2**20),
            "Insufficient verified quota or disk space")


def run(root, args, docs, assets, frozen):
    req = docs["request"]
    folder = root / req["output"]
    require(folder.resolve() == folder and not (folder / "qc").is_symlink(), "Redirected batch")
    binding = canonical(dict(request_sha256=config_digest(req), approval_sha256=args.approval[1]))
    state = folder / "state.json"
    if folder.exists():
        require(not state.is_symlink() and state.read_bytes() == binding, "Different batch")
    if args.readback:
        require(folder.is_dir(), "No execution to verify")
        for name, value in docs.items():
            require((folder / (name + ".json")).read_bytes() == canonical(value), "Run input drift")
        audit(folder, [dict(r, fold=req["fold"]) for r in assets["frames"]], docs, assets)
        return

    def remaining():
        return sum(not (folder / "qc" / key(r)).is_dir() for r in assets["frames"])

    minutes = req.get("slot_minutes", 30)
    check_slot(args.slot_end, args.quota_bytes, shutil.disk_usage(root).free, remaining(), minutes)
    rows, models = preflight(root, args.data, args.deps, assets, frozen)
    rows = [dict(r, fold=req["fold"]) for r in rows]
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=False)
        publish(state, binding)
    (folder / "qc").mkdir(exist_ok=True)
    for name, value in docs.items():
        publish(folder / (name + ".json"), canonical(value))
    pool, engine = {}, None

    def encode(row):
        nonlocal engine
        if engine is None:
            import torch
            require(torch.cuda.device_count() == 1 and "4090 D" in torch.cuda.get_device_name(),
                    "Expected one scheduled RTX 4090 D")
            seed = docs["dependencies"]["seed"] if req.get("role") == "eval" else docs["config"]["seed"]
            torch.manual_seed(seed)
            np.random.seed(seed)
            engine = Extractor(*models)
            publish(folder / "environment.json", canonical(engine.environment))
        plan = dict(docs["config"], fold=req["fold"], cutoff=req["cutoff"])
        refs, src = references(plan, frozen, row, args.data, root / "local/a1/masks", pool)
        require(src == identity(row, req["actual_config_sha256"])["support"], "Runtime support mismatch")
        check_slot(args.slot_end, args.quota_bytes, shutil.disk_usage(folder).free, 1, minutes)
        return process(engine, _image(checked_path(args.data, row)), refs)

    for i, row in enumerate(rows, 1):
        check_slot(args.slot_end, args.quota_bytes, shutil.disk_usage(folder).free, 1, minutes)
        checkpoint(folder, row, req["actual_config_sha256"], encode)
        print(i, len(rows), flush=True)
    print("Encoding complete. Exit GPU process and invoke --readback on CPU.")
