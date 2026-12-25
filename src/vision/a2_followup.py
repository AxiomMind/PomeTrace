"""Prepare independent W10 review requests. No images or GPU needed for export."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from .a1 import ROOT, _commit
from .a2_allowlist import _unique
from .a2_cache import config_digest
from .a2_extract import config
from .a2_fold import FRAME, RESERVE, support_keys
from .a2_inner import canonical, pinned, require
from .a2_inner_delta import match
from .a2_inner_plan import inspect_frame
from .a2_inner_run import key, publish
from .a2_plan import _tree
from .insid3_backend import DINOV3_SHA, INSID3_SHA, WEIGHT_SHA256
from .plan import sha256 as file_hash

HELD = {2: [9, 4], 3: [8, 2], 4: [10, 1]}
PURPOSE = {2: "inner281_resegment", 3: "outer282_mask_delta", 4: "outer3_mask_delta"}
ENTRY = "src.vision.a2_followup"


def by_key(rows, field=key):
    result = {field(r): r for r in rows}
    require(len(result) == len(rows), "Duplicate frame")
    return result


def software(rev):
    names = ["src/vision/" + n + ".py" for n in (
        "a1", "plan", "a2_plan", "masks", "a2_extract", "a2_cache", "a2_views", "insid3_backend")]
    result = {}
    for name in names + ["requirements.txt", "src/vision/requirements-insid3.txt"]:
        data = (ROOT/name).read_bytes().replace(b"\r\n", b"\n")
        prior = subprocess.check_output(["git", "-C", str(ROOT), "show", rev + ":" + name])
        require(prior.replace(b"\r\n", b"\n") == data, "Different encoder dependency")
        result[name] = sha256(data).hexdigest()
    return result


def inner_job(inputs, ix, frozen, outer, qc, h38):
    match(inputs, fold=2, cutoff=10)
    rows = inputs["frames"]
    selected = by_key(rows)
    jobs = []
    same = []
    for k, r in h38.items():
        f, w = r["fruit_id"], r["week"]
        info = inspect_frame(frozen, 2, f, w, HELD[2])
        require(info["role"] == r["role"], "Inner role mismatch")
        if info["affected"]:
            match(selected[k], image_sha256=outer[k]["image_sha256"], role=r["role"],
                  support=info["support"])
            jobs.append([f, w, info])
        elif qc[k]["revision"]:
            same.append(k)
    jobs.sort()
    plan = dict(fold=2, tree=6, scope=ix["allowlist_sha256"], jobs=jobs)
    require([[r["fruit_id"], r["week"]] for r in rows] == [j[:2] for j in jobs]
            and len(jobs) == 281 and len({f for f, _, _ in jobs}) == 57
            and Counter(r["role"] for r in rows) == {"inner_train": 227, "inner_val": 54}
            and sum(len(r["support"]) for r in rows) == 1294
            and sum(qc[k]["revision"] for k in selected) == 83 and len(same) == 67,
            "F2 scope drift")
    return dict(**plan, frames=rows, version_only=sorted(same), plan_id=config_digest(plan))


def delta_job(review, ix, frozen, outer, qc, h38):
    decisions = by_key(review["rows"], lambda r: r["key"])
    require(decisions.keys() == outer.keys(), "Review set drift")
    changed, reuse, rows = [], [], []
    overlap = 0
    for k, r in outer.items():
        d = decisions[k]
        match(d, original=qc[k]["mask_sha256"], feature=r["sha256"], query_week=r["week"],
              changed=d["original"] != d["final"], human_basis="current",
              human_last=int(r["week"][-2:]), status="review", time_verified=False)
        row = dict(key=k, role=r["role"], fruit_id=r["fruit_id"], week=r["week"],
                   image_sha256=r["image_sha256"], source_feature_sha256=r["sha256"],
                   source_mask_sha256=d["original"], target_mask_sha256=d["final"],
                   action="reencode_pending" if d["changed"] else "reuse_pending",
                   support=[key(s) for s in r["support"]], in_review_export=True,
                   hand_edit=d["hand_edit"])
        rows.append(row)
        (changed if d["changed"] else reuse).append(row)
        if d["changed"] and k in h38:
            overlap += inspect_frame(frozen, 3, r["fruit_id"], r["week"], HELD[3])["affected"]
    require(len(changed) == 282 and len(reuse) == 640 and overlap == 71
            and len({r["fruit_id"] for r in changed}) == 89
            and sum(r["hand_edit"] for r in rows) == 7
            and [sum(len(r["support"]) for r in part) for part in (changed, reuse)] == [1536, 2838],
            "F3 delta drift")
    return dict(fold=3, frames=rows, review_zip_sha256=review["source"], inner_overlap=overlap,
                reencode_keys=[key(r) for r in changed], reuse_pending_keys=[key(r) for r in reuse])


def f4_job(scope, ix, frozen, outer, qc, parent):
    match(scope, fold=4, cutoff=10, total=915, held=HELD[4], changed=3,
          reuse_candidates=912, support_impacts=0, source_index_sha256=parent,
          source_config_sha256=ix["config_sha256"], weights_sha256=WEIGHT_SHA256,
          status="review", approved=False, issued=False)
    edits = by_key(scope["rows"], lambda r: r["key"])
    require(len(edits) == 3 and edits.keys() <= outer.keys(), "Wrong F4 edit scope")
    rows = []
    for k, source in outer.items():
        before = qc[k]["mask_sha256"]
        after = before
        if k in edits:
            d = edits[k]
            match(d, week="week_01", fruit_id=source["fruit_id"], human_confirmed=True,
                  human_last=1, ai_reference_week=1, human_basis="current",
                  source_feature_sha256=source["sha256"], source_mask_sha256=before,
                  image_sha256=source["image_sha256"], support=source["support"],
                  source_config_sha256=ix["config_sha256"], source_valid_patches=source["valid_patches"])
            after = d["target_mask_sha256"]
            require(source["week"] == d["week"] and before != after, "Unchanged or shifted edit")
        refs = [key(s) for s in source["support"]]
        require(edits.keys().isdisjoint(refs), "Edited support requires resegmentation")
        rows.append(dict(key=k, role="train", fruit_id=source["fruit_id"], week=source["week"],
                         image_sha256=source["image_sha256"], source_feature_sha256=source["sha256"],
                         source_mask_sha256=before, target_mask_sha256=after, support=refs,
                         action="reencode_pending" if k in edits else "reuse_pending",
                         in_review_export=k in edits))
    return dict(fold=4, frames=rows, review_zip_sha256=scope["confirmed_zip_sha256"],
                reencode_keys=sorted(edits), reuse_pending_keys=sorted(outer.keys()-edits.keys()))


def documents(folder, fold, base, revision):
    def read(name):
        return json.loads((folder/name).read_bytes(), object_pairs_hook=_unique)

    ix = read("candidates.json")
    require(ix["config"]["commit"] == "dd0dee1c897e5406f4d2bbad091d09bf92849be8", "Unknown source")
    parent = file_hash(folder/"candidates.json")
    checks = read("checks.json")
    match(ix, fold=fold, cutoff=10, training_allowed=False, weights_sha256=WEIGHT_SHA256,
          config_sha256=config_digest(ix["config"]), config=config(ix, ix["config"]["commit"]))
    match(checks, index_sha256=parent)
    frozen = pinned(base/"local/a1/frozen.json", ix["frozen_sha256"])
    outer = by_key(ix["entries"])
    qc = by_key(checks["rows"], lambda r: r["key"])
    require(len(outer) == {2: 909, 3: 922, 4: 915}[fold] and qc.keys() == outer.keys(), "Wrong outer set")
    for k, r in outer.items():
        match(r, role="train", status="review", is_pilot=False, path=k+".npz")
        match(qc[k], feature_sha256=r["sha256"], valid_patches=r["valid_patches"],
              background_invariant=True)
        refs = support_keys(frozen, fold, 10, r["fruit_id"], r["week"])
        require(_tree(r["fruit_id"]) not in HELD[fold] and "week_01" <= r["week"] <= "week_10"
                and refs and [key(s) for s in r["support"]] == refs
                and all(s["week"] <= r["week"] and s["fruit_id"] != r["fruit_id"]
                        and _tree(s["fruit_id"]) not in HELD[fold] for s in r["support"]),
                "Outer isolation mismatch")
    if fold == 4:
        extra = "F4-qc3-scope.json"
        job = f4_job(read(extra), ix, frozen, outer, qc, parent)
    else:
        h38 = by_key([r for r in read("h38.json")["rows"] if r["fold"] == fold])
        require(h38.keys() <= outer.keys(), "Unexpected H38 keys")
        extra = "F2.inputs.json" if fold == 2 else "F3-review.json"
        data = read(extra)
        job = (inner_job if fold == 2 else delta_job)(data, ix, frozen, outer, qc, h38)
    refs = sorted({s for r in job["frames"] for s in r["support"]})
    assets = {}
    for k in refs:
        item = frozen["items"][k]
        w, f = k.split("__")
        assets[k] = dict(week=w, fruit_id=f, image_sha256=item["image_sha256"],
                         mask_sha256=item["mask_sha256"])
    if fold == 2:
        match(data, support_assets=assets)
    job.update(support_assets=assets, cutoff=10)
    names = ["candidates.json", "checks.json", "h38.json", "environment.json", extra]
    if fold == 4:
        names.remove("h38.json")
    deps = dict(inputs={n: file_hash(folder/n) for n in names}, execution_revision=revision,
                source_index_sha256=parent, source_config_sha256=ix["config_sha256"],
                expected_environment=read("environment.json"), weights_sha256=WEIGHT_SHA256,
                insid3_source_sha256=INSID3_SHA, dinov3_source_sha256=DINOV3_SHA,
                software_lf_sha256=software(ix["config"]["commit"]))
    docs = dict(job=job, dependencies=deps)
    if fold in (3, 4):
        reuse = dict(runtime_recheck_required=True, reuse_allowed=False, source_index_sha256=parent,
                     source_config_sha256=ix["config_sha256"], dependencies_sha256=config_digest(deps),
                     rows=[dict(r, config_sha256=ix["config_sha256"], weights_sha256=WEIGHT_SHA256,
                                bytes=qc[key(r)]["bytes"], valid_patches=qc[key(r)]["valid_patches"],
                                support_max_week=max(k.split("__")[0] for k in r["support"]))
                           for r in job["frames"] if r["action"] == "reuse_pending"])
        docs["reuse_verification"] = reuse
    cfg = config(ix, revision)
    cfg.update(fold=fold, cutoff=10, seed=17, held=HELD[fold], inner_trees=[6] if fold == 2 else [],
               purpose=PURPOSE[fold], weights_sha256=WEIGHT_SHA256,
               dependencies_sha256=config_digest(deps), job_sha256=config_digest(job))
    if fold == 2:
        cfg.update(support_policy="exclude_held_inner_same_fruit_and_future", plan_id=job["plan_id"])
    else:
        cfg.update(component="confirmed_png_only", reuse_sha256=config_digest(reuse))
    digest = config_digest(cfg)
    path = "inner/f2-w10-h38-inner-6" if fold == 2 else "folds/f3-w10-rev282-v2"
    old = "f2-w10-rev309-v2" if fold == 2 else "f3-w10"
    if fold == 4:
        path, old = "folds/f4-w10-rev3-v2", "f4-w10"
    docs["config"] = cfg
    docs["request"] = dict(
        schema="A-W10-followup-v1", purpose=PURPOSE[fold], fold=fold, cutoff=10, entrypoint=ENTRY,
        execution_revision=revision, execution_config_sha256=digest, execution_job_sha256=config_digest(job),
        execution_dependencies_sha256=config_digest(deps), source_index_sha256=parent,
        source_output=f"local/runs/A2/folds/{old}/"+ix["config_sha256"],
        execution_output=f"local/runs/A2/{path}/{revision}/{digest}/review",
        output_status="review", frames=len(job["frames"]), resegment=281 if fold == 2 else 0,
        reencode={2: 281, 3: 282, 4: 3}[fold], reuse_pending={2: 0, 3: 640, 4: 912}[fold],
        min_free_bytes=RESERVE+len(job["frames"])*(FRAME+2**20), slot_minutes=30,
        issued=False, approved=False, extraction_allowed=False, reuse_allowed=False,
        training_allowed=False, tuning_allowed=False, inference_allowed=False,
        scoring_allowed=False, normal_bank_allowed=False, publication_allowed=False,
        overwrite_allowed=False)
    return docs, frozen, ix, qc


def expected_grant(req):
    return dict(req, schema="B-W10-followup-grant-v1", execution_request_sha256=config_digest(req),
                issued=True, approved=True, extraction_allowed=True, reuse_allowed=req["fold"] in (3, 4))


def authorize(approval, req):
    require(approval and canonical(pinned(*approval)) == canonical(expected_grant(req)),
            "Separate matching B grant and independent pin required")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fold", type=int, choices=HELD, required=True)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--workspace", type=Path, default=ROOT)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--export", type=Path)
    action.add_argument("--execute", action="store_true")
    action.add_argument("--readback", action="store_true")
    cli.add_argument("--review", type=Path)
    cli.add_argument("--approval", nargs=2)
    cli.add_argument("--slot-end", type=int)
    cli.add_argument("--quota-bytes", type=int)
    args = cli.parse_args(argv)
    args.workspace = args.workspace.resolve(strict=True)
    docs, frozen, ix, qc = documents(args.inputs, args.fold, args.workspace, _commit(ROOT))
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        for name, obj in docs.items():
            publish(args.export/(name+".json"), canonical(obj))
        return
    authorize(args.approval, docs["request"])
    from .a2_followup_run import run
    run(args, docs, frozen, ix, qc)


if __name__ == "__main__":
    main()
