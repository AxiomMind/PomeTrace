"""Private W10 checkpoints. Enter through a2_followup after grant verification."""
import shutil
from hashlib import sha256
from zipfile import ZipFile

import numpy as np

from .a1 import _image
from .a2_cache import config_digest
from .a2_extract import Extractor, process, references
from .a2_inner import canonical, require
from .a2_inner_delta_run import checked, encode_mask, inspect_frame, stage_frame
from .a2_inner_run import (check_slot, checked_path, checkpoint, inspect_npz, key,
                           preflight, publish)
from .a2_plan import _tree
from .masks import load_mask


def original(ix, r, c):
    stats = {n: c[n] for n in ("global_valid", "valid_patches", "background_invariant",
                               "mask_fraction", "total_patches", "seconds", "peak_mib")}
    return dict(r, key=key(r), fold=ix["fold"], mask_sha256=c["mask_sha256"], stats=stats,
                config_sha256=ix["config_sha256"], weights_sha256=ix["weights_sha256"],
                support_max_week=max(s["week"] for s in r["support"]),
                priority="single_support" if len(r["support"]) == 1 else "normal")


def confirmed(path, job):
    require(path is not None, "Original confirmed PNG export required")
    masks = {}
    with ZipFile(checked(path.resolve(strict=True), job["review_zip_sha256"])) as z:
        require(len(set(z.namelist())) == len(z.namelist()), "Duplicate archive entries")
        for row in job["frames"]:
            if job.get("fold") == 4 and not row["in_review_export"]:
                continue
            k = key(row)
            data = z.read("masks/"+k+".png")
            require(sha256(data).hexdigest() == row["target_mask_sha256"], "Changed PNG")
            masks[k] = data
    return masks


def audit(folder, docs, ix, old):
    job, req = docs["job"], docs["request"]
    digest = req["execution_config_sha256"]
    rows = job["frames"]
    require({p.stem for p in folder.glob("*.npz")} == {key(r) for r in rows}, "Unexpected output")
    entries, checks = [], []
    for r in rows:
        if docs["config"]["inner_trees"]:
            entry, check = inspect_npz(folder, dict(r, fold=req["fold"]), digest)
        else:
            entry, check = inspect_frame(folder, old[key(r)], r, digest)
        entries.append(entry)
        checks.append(check)
    index = dict(schema=1, fold=req["fold"], cutoff=10, config=docs["config"],
                 config_sha256=digest, entries=entries, source_index_sha256=req["source_index_sha256"],
                 status="review", ready=0, time_verified=False, publication_allowed=False,
                 training_allowed=False, inner_trees=docs["config"]["inner_trees"],
                 **{n: ix[n] for n in ("weights_sha256", "frozen_sha256", "groups_sha256", "allowlist_sha256")})
    if old:
        index.update(source_config=ix["config"], source_config_sha256=ix["config_sha256"])
    summary = dict(status="review", ready=0, frames=len(rows), cpu_readback=len(checks),
                   reencoded=req["reencode"], reused=req["reuse_pending"],
                   npz_bytes=sum(c["bytes"] for c in checks),
                   valid_patches=sum(c["valid_patches"] for c in checks),
                   peak_mib=max(c["peak_mib"] for c in checks if c.get("origin") != "original_bytes"))
    publish(folder/"checks.json", canonical(dict(index_sha256=config_digest(index), rows=checks)))
    publish(folder/"summary.json", canonical(summary))
    publish(folder/"FEATURES.sha256", "".join(e["sha256"]+"  "+e["path"]+"\n" for e in entries).encode())
    publish(folder/"candidates.json", canonical(index))
    print(summary)


def run(args, docs, frozen, ix, qc):
    base, fold = args.workspace, args.fold
    req, job = docs["request"], docs["job"]
    folder, source = base/req["execution_output"], base/req["source_output"]
    require(folder.resolve() == folder and source.resolve() == source and folder != source
            and not (folder/"qc").is_symlink(), "Redirected output or source")
    checked(source/"candidates.json", req["source_index_sha256"])
    cfg = req["execution_config_sha256"]
    state = dict(request_sha256=config_digest(req), approval_sha256=args.approval[1])
    records = dict(docs, state=state, environment=docs["dependencies"]["expected_environment"])
    old = {}
    inner = docs["config"]["inner_trees"]
    require((inner and req["resegment"] == len(job["frames"])) or
            (not inner and fold in (3, 4) and req["resegment"] == 0), "Wrong execution route")
    if not inner:
        old = {key(r): original(ix, r, qc[key(r)]) for r in ix["entries"]}
    if folder.exists():
        checked(folder/"state.json", config_digest(state))
    if args.readback:
        for n, doc in records.items():
            checked(folder/(n+".json"), config_digest(doc))
        return audit(folder, docs, ix, old)

    def slot(count):
        check_slot(args.slot_end, args.quota_bytes, shutil.disk_usage(base).free, count)

    remaining = sum(not (folder/"qc"/key(r)).exists() for r in job["frames"])
    slot(remaining)
    data = base.parent/"data"
    rows, models = preflight(base, data, base/"local/a1-deps", job, frozen)
    if inner:
        split = frozen["folds"][fold - 1]
        split["support"] = [k for k in split["support"] if _tree(k.split("__")[1]) not in inner]
    else:
        masks = confirmed(args.review, job)
        for k, r in old.items():
            checked(source/r["path"], r["sha256"])
            path = checked(base/f"local/f{fold}-w10-dd0dee1/qc"/(k+".png"), r["mask_sha256"])
            if fold == 4 and k not in masks:
                masks[k] = path.read_bytes()
    import torch
    require(torch.cuda.device_count() == 1 and "4090 D" in torch.cuda.get_device_name(), "Wrong GPU")
    slot(remaining)
    torch.manual_seed(docs["config"]["seed"])
    np.random.seed(docs["config"]["seed"])
    engine = Extractor(*models)
    require(canonical(engine.environment) == canonical(records["environment"]), "Runtime drift")
    folder.mkdir(parents=True, exist_ok=True)
    publish(folder/"state.json", canonical(state))
    (folder/"qc").mkdir(exist_ok=True)
    for n, doc in records.items():
        publish(folder/(n+".json"), canonical(doc))
    pool = {}

    def segment(r):
        refs, src = references(docs["config"], frozen, r, data, base/"local/a1/masks", pool)
        require([key(s) for s in src] == r["support"], "Inner support mismatch")
        return process(engine, _image(checked_path(data, r)), refs)

    for i, row in enumerate(rows, 1):
        slot(1)
        if inner:
            checkpoint(folder, dict(row, fold=fold), cfg, segment)
        else:
            k = key(row)
            prior = old[k]
            require((row["action"] == "reuse_pending") ==
                    (row["target_mask_sha256"] == prior["mask_sha256"]), "Invalid reuse")

            def encode(path, query=row):
                image = _image(checked_path(data, query))
                return encode_mask(engine, image, load_mask(path, image.size))

            stage_frame(folder, prior, row, cfg, source/prior["path"], masks[k], encode)
        print(i, len(rows), flush=True)
    checked(source/"candidates.json", req["source_index_sha256"])
    print("Exit GPU process and run --readback on CPU.")
