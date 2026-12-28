"""Execution half of H38 F1 delta. Always enter through a2_inner_delta."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp
import time

import numpy as np
from PIL import Image

from .a1 import _image
from .a2_allowlist import _unique
from .a2_cache import _ARRAYS, _check_views, config_digest
from .a2_inner import canonical, pinned, require
from .a2_inner_delta import check_grant, match
from .a2_inner_run import (Extractor, check_slot, checked_path, key, metadata, preflight,
                           publish, sha256 as file_hash)
from .a2_views import make_views
from .masks import load_mask


def checked(path, pin):
    require(path.resolve() == path and path.is_file() and file_hash(path) == pin,
            f"Missing, redirected or changed asset: {path.name}")
    return path


def read_source(folder, entry):
    k = entry["key"]
    npz = checked(folder/entry["path"], entry["sha256"])
    mask = checked(folder/"qc"/k/"mask.png", entry["mask_sha256"])
    return npz, mask


def encode_mask(engine, image, mask):
    """Only encode fixed approved PNG. No automatic segmentation or fallback."""
    views, boxes, coords, coverage = make_views(image, mask)
    valid = coverage >= .5
    require(valid[0].any(), "No global foreground")
    other = image.copy()
    other.paste((255, 0, 255), (0, 0, image.width, image.height), Image.fromarray(~mask))
    require(all(x.tobytes() == y.tobytes() for x, y in zip(views, make_views(other, mask)[0])),
            "Background leak")
    cuda = engine._torch.cuda
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    patches, cls = engine.encode(views)
    cuda.synchronize()
    patches[~valid] = 0
    arrays = dict(patches=patches, global_cls=cls, boxes=boxes, coords=coords, coverage=coverage,
                  image_hw=np.array(mask.shape, dtype=np.int32), valid=valid)
    _check_views(arrays)
    stats = dict(valid_patches=int(valid.sum()), global_valid=int(valid[0].sum()), total_patches=int(valid.size),
                 mask_fraction=float(mask.mean()), background_invariant=True,
                 seconds=time.perf_counter()-start, peak_mib=cuda.max_memory_allocated()/2**20)
    return arrays, stats


def provenance(old, action, new_config):
    fixed = action["action"] == "encode_frozen_mask"
    changed = action["action"] == "reencode_pending"
    if fixed:
        require(old["mask_sha256"] == action["target_mask_sha256"], "Frozen mask changed")
    return dict(key=old["key"], path=old["path"], fruit_id=old["fruit_id"], week=old["week"],
                fold=old.get("fold", 1), cutoff=10, role=old["role"], image_sha256=old["image_sha256"],
                support=old["support"], support_max_week=old["support_max_week"],
                latest_input_week=old["week"], priority=old["priority"], is_pilot=False,
                weights_sha256=old["weights_sha256"], source_feature_sha256=old["sha256"],
                source_mask_sha256=old["mask_sha256"], source_config_sha256=old["config_sha256"],
                config_sha256=new_config if changed or fixed else old["config_sha256"],
                mask_sha256=action["target_mask_sha256"], revision=old["revision"] if fixed else changed,
                origin="frozen_mask_encoding" if fixed else ("confirmed_mask_encoding" if changed else "original_bytes"),
                human_reviewed=action["in_review_export"], time_verified=False, status="review")


def stage_frame(folder, old, action, cfg, source_npz, mask_bytes, encode):
    expected = provenance(old, action, cfg)
    k = expected["key"]
    marker = folder/"qc"/k
    target = folder/expected["path"]
    require(marker.resolve() == marker and not target.is_symlink(), "Redirected checkpoint")
    require(sha256(mask_bytes).hexdigest() == expected["mask_sha256"], "Mask substitution")
    if not marker.exists():
        require(not target.exists(), "Orphan feature")
        temp = Path(mkdtemp(prefix=".pending-", dir=folder/"qc"))
        (temp/"mask.png").write_bytes(mask_bytes)
        part = temp/target.name
        if expected["origin"] != "original_bytes":
            arrays, stats = encode(temp/"mask.png")
            with part.open("xb") as stream:
                np.savez(stream, **arrays, **metadata(old, cfg))
        else:
            shutil.copyfile(source_npz, part)
            require(file_hash(part) == old["sha256"], "Original changed during copy")
            stats = old["stats"]
        record = dict(expected, stats=stats, sha256=file_hash(part), valid_patches=stats["valid_patches"])
        publish(temp/"entry.json", canonical(record))
        temp.rename(marker)
    require(not (marker/"entry.json").is_symlink(), "Redirected metadata")
    rec = json.loads((marker/"entry.json").read_bytes(), object_pairs_hook=_unique)
    match(rec, **expected)
    checked(marker/"mask.png", expected["mask_sha256"])
    stage = marker/target.name
    require(not stage.is_symlink() and stage.exists() != target.exists(), "Missing or ambiguous checkpoint")
    checked(stage if stage.exists() else target, rec["sha256"])
    if expected["origin"] == "original_bytes":
        match(rec, sha256=old["sha256"], stats=old["stats"], valid_patches=old["valid_patches"])
    if stage.exists():
        stage.rename(target)


def inspect_frame(folder, old, action, cfg):
    expected = provenance(old, action, cfg)
    frame = folder/"qc"/old["key"]
    require(frame.resolve() == frame and not (frame/"entry.json").is_symlink(), "Redirected QC")
    entry = json.loads((frame/"entry.json").read_bytes(), object_pairs_hook=_unique)
    match(entry, **expected)
    if entry["origin"] == "original_bytes":
        match(entry, sha256=old["sha256"], stats=old["stats"], valid_patches=old["valid_patches"])
    path = checked(folder/entry["path"], entry["sha256"])
    meta = metadata(old, entry["config_sha256"])
    with np.load(path, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)) and set(z.files) == _ARRAYS.keys() | meta.keys(),
                "Invalid NPZ fields")
        for k, v in meta.items():
            require(z[k].shape == () and canonical(z[k].item()) == canonical(v), "NPZ identity")
        arrays = {k: z[k] for k in _ARRAYS}
    _check_views(arrays)
    valid = arrays["valid"]
    stats = entry["stats"]
    require(int(valid.sum()) == entry["valid_patches"] == stats["valid_patches"]
            and stats["global_valid"] == int(valid[0].sum()) and stats["background_invariant"] is True
            and not arrays["patches"][~valid].any(), "Bad patch statistics")
    size = tuple(map(int, arrays["image_hw"][::-1]))
    mask = load_mask(checked(frame/"mask.png", entry["mask_sha256"]), size)
    _, boxes, coords, coverage = make_views(Image.new("RGB", size), mask)
    for k, value in (("boxes", boxes), ("coords", coords), ("coverage", coverage)):
        require(np.array_equal(arrays[k], value), "Mask/feature alignment")
    return entry, dict(key=old["key"], origin=entry["origin"], role=entry["role"], bytes=path.stat().st_size,
                       feature_sha256=entry["sha256"], mask_sha256=entry["mask_sha256"],
                       config_sha256=entry["config_sha256"], **stats)

def audit(folder, docs, ix):
    actions = docs["job"]["frames"]
    cfg = config_digest(docs["config"])
    require({p.stem for p in folder.glob("*.npz")} == set(actions), "Incomplete NPZ set")
    entries, checks = zip(*(inspect_frame(folder, old, actions[old["key"]], cfg) for old in ix["entries"]))
    require(len(entries) == 405 and sum(e["revision"] for e in entries) == 39, "Wrong batch size")
    index = dict(ix, schema="A-H38-inner-mixed-review-v1", entries=entries, config=docs["config"],
                 config_sha256=cfg, source_config=ix["config"], source_config_sha256=ix["config_sha256"],
                 source_index_sha256=docs["request"]["source_index_sha256"], ready=0, time_verified=False)
    fixed = docs["request"].get("schema") == "A-F1-single405-request-v1"
    if fixed:
        require(all(e["config_sha256"] == cfg and e["origin"] == "frozen_mask_encoding"
                    for e in entries), "Fresh single configuration required")
        index.update(schema=1, status="review", publication_allowed=False, training_allowed=False)
        # The previous index is mixed. Preserve its digest and per-frame lineage only.
        del index["source_config"], index["source_config_sha256"]
    rows = dict(rows=checks, index_sha256=config_digest(index))
    summary = dict(status="review", ready=0, frames=405, cpu_readback=405, reencoded=405 if fixed else 39,
                   reused=0 if fixed else 366, npz_bytes=sum(c["bytes"] for c in checks),
                   valid_patches=sum(c["valid_patches"] for c in checks),
                   peak_mib=max(e["stats"]["peak_mib"] for e in entries if fixed or e["revision"]))
    publish(folder/"checks.json", canonical(rows))
    publish(folder/"summary.json", canonical(summary))
    publish(folder/"FEATURES.sha256", "".join(e["sha256"]+"  "+e["path"]+"\n" for e in entries).encode())
    publish(folder/"candidates.json", canonical(index))
    print(json.dumps(summary))


def run(args, docs, ix, masks):
    req = docs["request"]
    fixed = req.get("schema") == "A-F1-single405-request-v1"
    if fixed:
        from .a2_single405 import authorize
        authorize(args.approval, docs)
    else:
        check_grant(args.approval, req)
    base = args.workspace.resolve(strict=True)
    source = base/req["source_output"]
    folder = base/req["execution_output"]
    require(source.resolve() == source and folder.resolve() == folder and source != folder
            and folder.is_relative_to(base/"local/runs/A2/inner"), "Unsafe output directory")
    checked(source/"candidates.json", req["source_index_sha256"])
    for name in ("job", "config", "dependencies", "environment"):
        checked(source/(name+".json"), docs["dependencies"]["parent"][name])
    state = canonical(dict(request_sha256=config_digest(req), approval_sha256=args.approval[1]))
    if folder.exists():
        checked(folder/"state.json", sha256(state).hexdigest())
        for n, d in docs.items():
            checked(folder/(n+".json"), config_digest(d))
        checked(folder/"environment.json", docs["dependencies"]["parent"]["environment"])
    if args.readback:
        require(folder.is_dir(), "No delta to audit")
        return audit(folder, docs, ix)

    def slot(remaining):
        check_slot(args.slot_end, args.quota_bytes, shutil.disk_usage(base).free, remaining)

    remaining = sum(not (folder/"qc"/e["key"]).is_dir() for e in ix["entries"])
    slot(remaining)
    data = args.data or base.parent/"data"
    deps = args.deps or base/"local/a1-deps"
    job = docs["job"]
    actions = job["frames"]
    assets = dict(support_assets=job["support_assets"],
                  frames=[dict(fruit_id=e["fruit_id"], week=e["week"], image_sha256=e["image_sha256"])
                          for e in ix["entries"]])
    frozen = pinned(base/"local/a1/frozen.json", ix["frozen_sha256"])
    queries, models = preflight(base, data, deps, assets, frozen)
    # Check all source files before writing even one new cache record.
    for e in ix["entries"]:
        read_source(source, e)
    import torch
    require(torch.cuda.device_count() == 1 and "4090 D" in torch.cuda.get_device_name(), "Wrong GPU")
    slot(remaining)
    torch.manual_seed(docs["config"]["seed"])
    np.random.seed(docs["config"]["seed"])
    engine = Extractor(*models)
    require(canonical(engine.environment) == canonical(docs["dependencies"]["expected_environment"]),
            "Runtime changed; stop and report")
    folder.mkdir(parents=True, exist_ok=True)
    publish(folder/"state.json", state)
    (folder/"qc").mkdir(exist_ok=True)
    for n, d in dict(docs, environment=engine.environment).items():
        publish(folder/(n+".json"), canonical(d))
    for i, (row, old) in enumerate(zip(queries, ix["entries"]), 1):
        slot(1)
        k = key(row)
        require(k == old["key"], "Row order changed")
        src, mask = read_source(source, old)
        action = actions[k]
        blob = masks[k] if not fixed and action["in_review_export"] else mask.read_bytes()

        def encode(path):
            image = _image(checked_path(data, row))
            return encode_mask(engine, image, load_mask(path, image.size))

        stage_frame(folder, old, action, req["execution_config_sha256"], src, blob, encode)
        print(i, 405, flush=True)
    checked(source/"candidates.json", req["source_index_sha256"])
    print("Exit GPU process and run --readback on CPU.")
