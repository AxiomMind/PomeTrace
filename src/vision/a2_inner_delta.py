"""H38 F1 W10: prepare a mask-only delta; execution needs a separate grant."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

from .a1 import ROOT, _commit
from .a2_allowlist import _unique
from .a2_cache import config_digest
from .a2_inner import canonical, pinned, require
from .a2_inner_run import identity
from .insid3_backend import WEIGHT_SHA256

VERSION = "inner405-rev39-v2"
PURPOSE = "inner_mask_delta_review_only"
NAME = "B-F1-delta39-"
SOURCE = "local/runs/A2/inner/f1-w10-h38-inner-9"
FORBIDDEN = ("full_extraction", "overwrite", "training", "tuning", "scoring",
             "evaluation", "normal_bank", "publication", "inference")


def match(record, **expected):
    for field, value in expected.items():
        require(field in record and canonical(record[field]) == canonical(value),
                f"Unexpected {field}")


def prepare_scope(path, pin):
    meta = pinned(path, pin)
    match(meta, schema="B-H38-F1-delta39-prepared-v1", status="prepared_not_issued",
          purpose="proposed_inner_mask_reencoding_scope_only", proposed_version=VERSION,
          fold=1, cutoff=10, inner_trees=[9], held=[7, 3], weights_sha256=WEIGHT_SHA256,
          preserve_source=True, frames=405, reencode=39, reuse_pending=366,
          reuse_approved_count=0, execution_revision=None, output_status="review")
    actions = pinned(path.with_name(NAME+"actions.json"), meta["actions_sha256"])
    ack = pinned(path.with_name(NAME+"ack.json"), meta["ack_sha256"])
    match(actions, schema="B-H38-F1-delta39-plan-v1", status="prepared_not_issued",
          allowlist_sha256=meta["source_allowlist_sha256"])
    match(ack, decision="accept_source_integrity_for_planning_only",
          receipt_sha256=meta["source_receipt_sha256"], evidence_sha256=meta["source_evidence_sha256"],
          source_index_sha256=meta["source_index_sha256"], original_index_unchanged_as_reported=True)
    for doc in (meta, actions, ack):
        match(doc, issued=False, approved=False, extraction_allowed=False, reuse_allowed=False)
        require(all(v is False for k, v in doc.items() if k.endswith(("_allowed", "_granted"))),
                "Precheck must not grant rights")
    return meta, actions


def receipt(path, meta):
    r = pinned(path, meta["source_receipt_sha256"])
    match(r, status="complete", errors=[], purpose="offline_evidence_only",
          approved=False, issued=False, reuse_allowed=False, extraction_allowed=False,
          index_sha256=meta["source_index_sha256"], inputs_sha256=meta["source_inputs_sha256"],
          config_recomputed_sha256=meta["source_config_sha256"], support_references_matched=1498,
          pixel_changed=39, pixel_unchanged=10, original_export_zip_match=True,
          png_archive_sha256=meta["review_export_sha256"], review_json_sha256_found_in_export=True)
    for field in ("index", "input_identity", "npz_sha", "original_sha", "pixel_pairs",
                  "final_sha", "final_binary"):
        n = 49 if field in ("pixel_pairs", "final_sha", "final_binary") else 405
        match(r["counts"][field], expected=n, matched=n, unverified=[])
    return r


def review_masks(path, meta, frames, pixels):
    require(sha256(path.read_bytes()).hexdigest() == meta["review_export_sha256"], "Wrong export")
    with ZipFile(path) as z:
        records = json.loads(z.read("review.json"), object_pairs_hook=_unique)
        keep = {k for k, x in frames.items() if x["in_review_export"]}
        require(len(records) == len(keep) == 49 and {r["key"] for r in records} == keep == set(pixels)
                and len(z.namelist()) == 50 and z.testzip() is None, "Confirmation coverage")
        result = {}
        for r in records:
            k = r["key"]
            x = frames[k]
            week = int(k.split("__")[0][-2:])
            match(r, original=x["source_mask_sha256"], final_sha256=x["target_mask_sha256"],
                  image_sha256=x["image_sha256"], role=x["role"], human_confirmed=True,
                  source_index_sha256=meta["source_index_sha256"], ai_reference_week=week,
                  ai_cross_week_reference=False, status="review", time_verified=False)
            match(r["review"], ok=True, hold=False, basis="current", last=week)
            match(pixels[k], added=r["added"], removed=r["removed"], width=r["width"], height=r["height"])
            blob = z.read("masks/"+k+".png")
            require(sha256(blob).hexdigest() == x["target_mask_sha256"], "Final PNG mismatch")
            result[k] = blob
        return result


def frame_check(e, action, source_cfg):
    k = e["key"]
    require(re.fullmatch(r"week_0[1-9]__\d+_\d+", k), "Invalid source key")
    w, f = k.split("__")
    tree = int(f.split("_")[0])
    role = "inner_val" if tree == 9 else "inner_train"
    refs = action["support"]
    require(tree not in (3, 7) and refs and len(refs) == len(set(refs)), "Invalid role or support")
    for ref in refs:
        sw, sf = ref.split("__")
        require("week_01" <= sw <= w and sf != f and int(sf.split("_")[0]) not in (3, 7, 9),
                "Support crosses boundary")
    row = dict(fruit_id=f, week=w, support=refs, role=role, image_sha256=action["image_sha256"])
    match(e, **identity(row, source_cfg), sha256=action["source_feature_sha256"],
          mask_sha256=action["source_mask_sha256"])
    changed = action["source_mask_sha256"] != action["target_mask_sha256"]
    match(action, role=role, action="reencode_pending" if changed else "reuse_pending_dependency_check")
    require(not changed or (action["in_review_export"] is True and len(refs) == 1), "Unconfirmed delta")
    return changed


def split(entries, actions, source_cfg):
    frames = actions["frames"]
    require(len(entries) == len(frames) == 405 and {e["key"] for e in entries} == frames.keys(),
            "Missing or duplicate frame")
    redo, reuse, errors = [], [], []
    for e in entries:
        k = e["key"]
        try:
            changed = frame_check(e, frames[k], source_cfg)
            (redo if changed else reuse).append(k)
        except (ValueError, KeyError, TypeError) as err:
            errors.append((k, str(err)))
    require(not errors, f"Source mismatches (do not expand delta): {errors}")
    for keys, name, train, val, refs in ((redo, "reencode_keys", 32, 7, 39),
                                          (reuse, "reuse_pending_keys", 283, 83, 1459)):
        require(sorted(keys) == actions[name] and sum(len(frames[k]["support"]) for k in keys) == refs
                and Counter(frames[k]["role"] for k in keys) == {"inner_train": train, "inner_val": val},
                "Action set differs")
    return sorted(redo), sorted(reuse)


def software(root, source_revision):
    # Require the same original preprocessing and encoding files, including dependencies.
    require(re.fullmatch("[0-9a-f]{40}", source_revision), "Missing source revision")
    files = ["src/vision/"+n+".py" for n in ("a1", "masks", "a2_views", "a2_extract", "a2_cache",
             "insid3_backend", "a2_inner_run", "a2_plan", "a2_inner", "a2_allowlist", "plan")]
    files += ["requirements.txt", "src/vision/requirements-insid3.txt"]
    hashes = {}
    for name in files:
        raw = (root/name).read_bytes().replace(b"\r\n", b"\n")
        original = subprocess.check_output(["git", "-C", str(root), "show", source_revision+":"+name])
        require(original.replace(b"\r\n", b"\n") == raw, "Source dependency changed: "+name)
        hashes[name] = sha256(raw).hexdigest()
    return hashes

def documents(args, root=ROOT):
    path, pin = args.prepared
    m, actions = prepare_scope(Path(path), pin)
    folder = args.source_meta
    src = {n: pinned(folder/(n+".json"), m["source_"+n+"_sha256"])
           for n in ("job", "config", "dependencies", "environment")}
    ix = pinned(folder/"candidates.json", m["source_index_sha256"])
    match(ix, config=src["config"], config_sha256=m["source_config_sha256"], fold=1, cutoff=10,
          status="review", inner_trees=[9], publication_allowed=False, training_allowed=False,
          weights_sha256=WEIGHT_SHA256, allowlist_sha256=m["source_allowlist_sha256"])
    match(src["config"], dependencies_sha256=m["source_dependencies_sha256"],
          plan_id=m["source_job_sha256"], commit=m["source_execution_revision"],
          weights_sha256=WEIGHT_SHA256, allowlist_sha256=m["source_allowlist_sha256"])
    match(src["dependencies"], weights_sha256=WEIGHT_SHA256, assets_sha256=m["source_inputs_sha256"],
          policy_sha256=m["source_policy_sha256"], frozen_sha256=m["source_frozen_sha256"],
          groups_sha256=m["source_groups_sha256"], execution_revision=m["source_execution_revision"])
    match(src["environment"], weights_sha256=WEIGHT_SHA256, encoder_autocast=src["config"]["encoder_autocast"])
    require(m["source_output"] == f"{SOURCE}/{m['source_execution_revision']}/{m['source_config_sha256']}/review-v1",
            "Unexpected parent directory")
    frames = actions["frames"]
    redo, reuse = split(ix["entries"], actions, m["source_config_sha256"])
    inputs = pinned(folder/"F1.inputs.json", m["source_inputs_sha256"])
    match(inputs, fold=1, cutoff=10, support_assets=actions["support_assets"],
          frames=[dict(week=e["week"], fruit_id=e["fruit_id"], role=e["role"],
                       image_sha256=e["image_sha256"], support=frames[e["key"]]["support"])
                  for e in ix["entries"]])
    r = receipt(args.receipt, m)
    masks = review_masks(args.review, m, frames, r["pixels"])
    revision = _commit(root)
    hashes = software(root, m["source_execution_revision"])
    parent = {k: m["source_"+k+"_sha256"] for k in
              ("index", "job", "config", "dependencies", "environment", "inputs", "receipt")}
    audit = dict(status="evidence_only", reuse_allowed=False, parent=parent, software_lf_sha256=hashes,
                 weights_sha256=WEIGHT_SHA256, runtime_recheck_required=True,
                 rows=[dict(key=k, **frames[k], checks="source_index_and_server_receipt_matched",
                            config_sha256=parent["config"], environment_sha256=parent["environment"],
                            dependencies_sha256=parent["dependencies"], weights_sha256=WEIGHT_SHA256,
                            support_max_week=max(x.split("__")[0] for x in frames[k]["support"]))
                       for k in reuse])
    job = dict(fold=1, cutoff=10, inner_trees=[9], prepared_sha256=pin, actions_sha256=m["actions_sha256"],
               reencode_keys=redo, reuse_pending_keys=reuse, frames=frames, support_assets=actions["support_assets"])
    deps = dict(parent=parent, expected_environment=src["environment"], software_lf_sha256=hashes,
                requirements_lf_sha256=src["dependencies"]["requirements_lf_sha256"],
                dinov3_source_sha256=src["dependencies"]["dinov3_source_sha256"],
                insid3_source_sha256=src["dependencies"]["insid3_source_sha256"],
                execution_revision=revision, review_export_sha256=m["review_export_sha256"],
                weights_sha256=WEIGHT_SHA256, reuse_verification_sha256=config_digest(audit))
    cfg = dict(src["config"], commit=revision, version=VERSION, purpose=PURPOSE,
               dependencies_sha256=config_digest(deps), plan_id=config_digest(job),
               mask_source="confirmed_export_for_delta", parent_config_sha256=parent["config"],
               reuse_identity="preserve_original_npz_and_config")
    digest = config_digest(cfg)
    output = f"{SOURCE}/{revision}/{digest}/{VERSION}"
    request = dict(schema="A-H38-F1-delta39-request-v1", entrypoint="src.vision.a2_inner_delta",
                   fold=1, cutoff=10, inner_trees=[9], purpose=PURPOSE, output_status="review",
                   prepared_sha256=pin, execution_revision=revision, execution_config_sha256=digest,
                   execution_job_sha256=config_digest(job), execution_dependencies_sha256=config_digest(deps),
                   reuse_verification_sha256=config_digest(audit), execution_output=output,
                   source_output=m["source_output"], source_index_sha256=parent["index"],
                   frames=405, reencode=39, reuse_pending=366, approved=False, issued=False,
                   extraction_allowed=False, reuse_allowed=False)
    return dict(request=request, job=job, config=cfg, dependencies=deps, reuse_verification=audit), ix, masks


def check_grant(approval, req):
    require(approval is not None, "Separate B delta grant and independent SHA-256 required")
    grant = pinned(*approval)
    expected = dict(req, schema="B-H38-F1-delta39-grant-v1", approved=True, issued=True,
                    extraction_allowed=True, incremental_extraction_allowed=True, inner_extraction_allowed=True,
                    reuse_allowed=True, execution_request_sha256=config_digest(req),
                    **{k+"_allowed": False for k in FORBIDDEN})
    require(canonical(grant) == canonical(expected), "Wrong or incomplete delta grant")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepared", nargs=2, required=True, metavar=("FILE", "SHA256"))
    for name in ("source-meta", "review", "receipt"):
        cli.add_argument("--"+name, type=Path, required=True)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--export", type=Path)
    choice.add_argument("--execute", action="store_true")
    choice.add_argument("--readback", action="store_true")
    cli.add_argument("--approval", nargs=2, metavar=("FILE", "SHA256"))
    cli.add_argument("--workspace", type=Path, default=ROOT)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--deps", type=Path)
    cli.add_argument("--slot-end", type=int)
    cli.add_argument("--quota-bytes", type=int)
    args = cli.parse_args(argv)
    docs, ix, masks = documents(args)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for name, doc in docs.items():
            with (args.export/(name+".json")).open("xb") as f:
                f.write(canonical(doc))
        print(json.dumps({k: config_digest(v) for k, v in docs.items()}))
        return
    check_grant(args.approval, docs["request"])
    from .a2_inner_delta_run import run
    run(args, docs, ix, masks)


if __name__ == "__main__":
    main()
