"""W10 review-only segmentation and encoding for authorized isolated requests."""
import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np

from .a1 import _image
from .a2_eval84 import DENY
from .a2_extract import Extractor, process
from .a2_fold import FRAME, RESERVE
from .a2_fold_release import document
from .a2_inner import canonical, require
from .a2_inner_run import checkpoint, inspect_npz, key, publish
from .a2_isolated import digest
from .a2_plan import _image as attachment1, _tree, _week
from .a2_sources import EVAL_COUNTS
from .insid3_backend import WEIGHT_SHA256
from .masks import load_mask
from .plan import sha256


def locate(base, row):
    if row["role"] != "inference":
        return attachment1(base, row)
    fruit, week = row["fruit_id"], row["week"]
    _tree(fruit)
    require(8 <= _week(week) <= 10 and row["path"] == f"附件3/{fruit}/{week}.jpg",
            "Wrong target history path")
    path = base.resolve() / row["path"]
    require(path.resolve() == path, "Redirected target image")
    return path


def inputs(request, frozen, targets, groups):
    n, cfg, rows = request["fold"], request["config"], request["frames"]
    require(type(n) is int and 0 <= n <= 5 and cfg["fold"] == n and cfg["synthetic"] is False
            and request["cutoff"] == cfg["cutoff"] == 10 and request["output_status"] == "review"
            and digest(rows) == request["frames_sha256"] and digest(cfg) == request["config_sha256"]
            and len({key(r) for r in rows}) == len(rows) == (EVAL_COUNTS[n-1] if n else 675),
            "Request binding mismatch")
    if n:
        excluded = cfg["excluded_support_trees"]
        require(cfg["held"] == groups[n-1] and len(excluded) == 1 and excluded[0] not in cfg["held"],
                "Invalid tree isolation")
        refs = [k for k in frozen["folds"][n-1]["support"]
                if _tree(k.split("__")[1]) not in excluded + groups[n-1]]
    else:
        require(len(targets) == 17 and {key(r) for r in rows if r["role"] == "inference"} ==
                {f"week_{w:02d}__{f}" for f in targets for w in (8, 9, 10)}
                and "inner_trees" not in cfg and cfg["revision"] == "refit-v1",
                "Wrong final inference roster")
        refs = [k for k, v in frozen["items"].items() if v["role"] == "support"]
    work = []
    for r in rows:
        f, w = r["fruit_id"], r["week"]
        role = "eval" if n else ("inference" if f in targets else "train")
        require(r["role"] == role and _week(w) <= 10 and
                (not n or (f not in targets and _tree(f) in groups[n-1] and _week(w) >= 8)),
                "Invalid role")
        seq = [k for k in refs if k.split("__")[0] <= w and k.split("__")[1] != f]
        require(seq and seq == r["support"] and all(
            k.split("__")[1] not in targets and frozen["items"][k]["role"] == "support"
            for k in seq), "Support conflict")
        if r["action"] == "reuse_pending":
            require(n == 4 and not r["excluded"] and seq == r["original_support"],
                    "Changed support requires a fresh segmentation")
            continue
        require(r["action"] == "extract", "Wrong action")
        work.append(dict(r, fold=n))
    require(len(work) == request["extract"] and len(rows)-len(work) == request["reuse_pending"],
            "Wrong batch size")
    return work


def run(args):
    root = args.source.resolve()
    req = document(args.request, args.sha256)
    cfg, n = req["config"], req["fold"]
    frozen = document(root/"local/a1/frozen.json", cfg["frozen_sha256"])
    groups = document(root/"protocol/folds.json", cfg["groups_sha256"])
    protocol = root/"protocol/targets_11_14.jsonl"
    require(sha256(protocol) == req["bindings"]["target_roster_sha256"]
            and sha256(root/"local/attachment1_index.jsonl") == req["bindings"]["source_index_sha256"],
            "Roster or source inventory changed")
    targets = {json.loads(s)["fruit_id"] for s in protocol.read_bytes().splitlines()}
    work = inputs(req, frozen, targets, groups)
    require(sha256(Path(__file__)) == req["bindings"]["runner_sha256"], "Runner changed")
    for row in req["frames"]:
        require(locate(args.data, row).is_file(), "Input missing")
    if args.action == "plan":
        return dict(metadata_only=True, extract=len(work), fold=n,
                    min_free_bytes=len(work)*FRAME+RESERVE)
    grant = document(*args.approval)
    require(grant["approved"] is grant["issued"] is grant["extraction_allowed"] is True
            and grant["purpose"] == "isolated_w10_review" and grant["output_status"] == "review"
            and grant["request_sha256"] == args.sha256 and grant["fold"] == n and grant["cutoff"] == 10
            and all(grant[k+"_allowed"] is False for k in DENY), "Missing restricted B grant")
    out = args.out.absolute()
    require(out.resolve() == out and out.is_relative_to(Path.cwd()/"local") and out != Path.cwd()/"local"
            and not (out/"qc").is_symlink(), "Redirected destination")
    state = canonical(dict(request=args.sha256, approval=args.approval[1]))
    if args.action == "extract":
        missing = sum(not (out/"qc"/key(r)).is_dir() for r in work)
        require(shutil.disk_usage(Path.cwd()).free >= missing*FRAME + RESERVE, "Insufficient free space")
    if out.exists():
        require((out/"state.json").read_bytes() == state, "Existing output mismatch")
    else:
        require(args.action == "extract", "Missing run")
        out.mkdir(parents=True)
        publish(out/"state.json", state)
    if args.action == "readback":
        for row in work:
            original = (out/"qc"/(key(row)+".sha256")).read_text("ascii")
            require(row.get("image_sha256", original) == original, "Different input record")
            row["image_sha256"] = original
        records = [inspect_npz(out, r, req["config_sha256"]) for r in work]
        publish(out/"checks.json", canonical([c for _, c in records]))
        index = dict(schema=1, fold=n, cutoff=10, config=cfg, config_sha256=req["config_sha256"],
                     weights_sha256=WEIGHT_SHA256, groups_sha256=cfg["groups_sha256"],
                     synthetic=False, status="review", entries=[e for e, _ in records],
                     **{k+"_allowed": False for k in DENY})
        publish(out/"candidates.json", canonical(index))
        return dict(readback=len(records), ready=0, sha256=sha256(out/"candidates.json"))

    (out/"qc").mkdir(exist_ok=True)
    import torch
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    deps = args.deps.resolve()
    engine = Extractor(deps/"INSID3", deps/"dinov3", deps/"weights"/
                       "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
    publish(out/"environment.json", canonical(engine.environment))
    pool = {}

    def encode(r):
        require(shutil.disk_usage(out).free >= FRAME + RESERVE, "Disk reserve reached")
        for k in r["support"]:
            if k in pool:
                continue
            w, f = k.split("__")
            item = frozen["items"][k]
            p = attachment1(args.data, dict(week=w, fruit_id=f, path=item["path"]))
            mask = root/"local/a1/masks"/(k+".png")
            require(not mask.is_symlink() and sha256(mask) == item["mask_sha256"]
                    and sha256(p) == item["image_sha256"], "Support changed")
            im = _image(p)
            pool[k] = (im, load_mask(mask, im.size))
        path = locate(args.data, r)
        require(sha256(path) == r["image_sha256"], "Query changed")
        return process(engine, _image(path), [pool[k] for k in r["support"]])

    for row in work:
        row["image_sha256"] = row.get("image_sha256") or sha256(locate(args.data, row))
        publish(out/"qc"/(key(row)+".sha256"), row["image_sha256"].encode())
        checkpoint(out, row, req["config_sha256"], encode)
        print(key(row), flush=True)
    return dict(processed=len(work), ready=0)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("plan", "extract", "readback"))
    for name in ("source", "data", "request"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--approval", nargs=2)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--deps", type=Path)
    args = cli.parse_args()
    if args.action != "plan" and not (args.approval and args.out and (args.deps or args.action == "readback")):
        cli.error("Require approval and private output, plus dependencies during extraction")
    print(json.dumps(run(args)))
