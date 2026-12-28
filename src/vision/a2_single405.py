"""Apply for one fresh F1 encoding of the 405 pinned masks. Never promotes review."""
import argparse
from pathlib import Path

from .a1 import ROOT, _commit
from .a2_allowlist import add_policy_args
from .a2_cache import config_digest
from .a2_fold import FRAME, RESERVE
from .a2_inner import canonical, documents, load_inputs, pinned, require
from .a2_inner_delta import match
from .a2_inner_run import identity, key
from .plan import sha256 as file_hash


def prepare(args):
    spec, assets, _, job = load_inputs(ROOT, args.prepared, args.policy)
    revision = _commit(ROOT)
    docs = documents(ROOT, revision, args.prepared[1], spec, job)
    path, pin = args.source
    folder = Path(path).parent
    ix = pinned(path, pin)
    match(ix, fold=1, cutoff=10, inner_trees=[9], ready=0, status="review",
          training_allowed=False, publication_allowed=False, allowlist_sha256=spec["scope_sha256"],
          weights_sha256=spec["weights_sha256"], frozen_sha256=spec["frozen_sha256"])
    parent = {n: file_hash(folder/(n+".json")) for n in ("config", "dependencies", "job", "environment")}
    require(parent["config"] == config_digest(ix["config"]) == ix["config_sha256"]
            and config_digest(ix["source_config"]) == ix["source_config_sha256"]
            and ix["config"]["version"] == "inner405-rev39-v2"
            and len(ix["entries"]) == len(assets["frames"]) == 405, "Wrong candidate parent")
    frames = {}
    by_key = {key(r): r for r in assets["frames"]}
    for e in ix["entries"]:
        k = key(e)
        require(k in by_key and k not in frames and type(e["revision"]) is bool
                and type(e["human_reviewed"]) is bool and (not e["revision"] or e["human_reviewed"]),
                "Unknown or duplicate source")
        cfg = ix["config_sha256"] if e["revision"] else ix["source_config_sha256"]
        expected = identity(by_key[k], cfg)
        expected.update(revision=e["revision"], human_reviewed=e["human_reviewed"])
        match(e, **expected)
        require((e["mask_sha256"] != e["source_mask_sha256"]) == e["revision"]
                and (e["sha256"] != e["source_feature_sha256"]) == e["revision"],
                "Mask/feature lineage conflict")
        frames[k] = dict(action="encode_frozen_mask", target_mask_sha256=e["mask_sha256"],
                         in_review_export=e["human_reviewed"], previous_config_sha256=cfg,
                         previous_feature_sha256=e["sha256"], revision=e["revision"],
                         support=by_key[k]["support"], role=e["role"], image_sha256=e["image_sha256"])
    require(sum(e["revision"] for e in ix["entries"]) == 39 and
            sum(e["human_reviewed"] for e in ix["entries"]) == 49, "Wrong revision set")
    execution = dict(frames=frames, support_assets=assets["support_assets"], fold=1, cutoff=10)
    deps = dict(docs["dependencies"], parent=parent, source_index_sha256=pin,
                expected_environment=pinned(folder/"environment.json", parent["environment"]))
    cfg = dict(docs["config"], version="inner405-single-v1", purpose="inner_fixed_mask_review",
               mask_source="frozen_final_png", dependencies_sha256=config_digest(deps),
               job_sha256=config_digest(execution))
    digest = config_digest(cfg)
    base = "local/runs/A2/inner/f1-w10-h38-inner-9"
    source = f'{base}/{ix["config"]["commit"]}/{ix["config_sha256"]}/inner405-rev39-v2'
    require(Path(source).as_posix().startswith(base+"/") and len(ix["config"]["commit"]) == 40
            and all(c in "0123456789abcdef" for c in ix["config"]["commit"]), "Unsafe source")
    request = dict(schema="A-F1-single405-request-v1", purpose="encode_frozen_masks_only",
                   fold=1, cutoff=10, held=[7, 3], inner_trees=[9], frames=405, reencode=405,
                   reuse=0, changed_masks_since_source=0, support_references=1498, slot_minutes=15,
                   entrypoint="src.vision.a2_single405", execution_revision=revision,
                   source_output=source, source_index_sha256=pin, execution_config_sha256=digest,
                   execution_output=f"{base}/{revision}/{digest}/inner405-single-v1",
                   execution_job_sha256=config_digest(execution), scope_sha256=spec["scope_sha256"],
                   execution_dependencies_sha256=config_digest(deps), cpu_readback_frames=405,
                   min_free_bytes=RESERVE+405*(FRAME+2**20), output_status="review",
                   approved=False, issued=False, extraction_allowed=False, reuse_allowed=False,
                   segmentation_allowed=False, training_allowed=False, tuning_allowed=False,
                   scoring_allowed=False, normal_bank_allowed=False, residual_export_allowed=False,
                   evaluation_allowed=False, publication_allowed=False, overwrite_allowed=False)
    return dict(request=request, dependencies=deps, job=execution, config=cfg), ix


def authorize(approval, docs):
    require(approval is not None, "Separate F1 single-configuration grant required")
    req = docs["request"]
    expected = dict(req, schema="B-F1-single405-grant-v1", issued=True, approved=True,
                    extraction_allowed=True, execution_request_sha256=config_digest(req))
    require(canonical(pinned(*approval)) == canonical(expected), "Unapproved single-configuration run")
    for name in ("job", "config", "dependencies"):
        require(config_digest(docs[name]) == req["execution_"+name+"_sha256"], "Job drift")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    add_policy_args(cli)
    cli.add_argument("--prepared", nargs=2, required=True)
    cli.add_argument("--source", nargs=2, required=True)
    cli.add_argument("--workspace", type=Path, default=ROOT)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--deps", type=Path)
    cli.add_argument("--approval", nargs=2)
    cli.add_argument("--slot-end", type=int)
    cli.add_argument("--quota-bytes", type=int)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", type=Path)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--readback", action="store_true")
    args = cli.parse_args()
    docs, ix = prepare(args)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for name, value in docs.items():
            (args.export/(name+".json")).write_bytes(canonical(value))
        print(config_digest(docs["request"]))
        return
    if args.execute:
        import time
        require(args.slot_end and 15 < args.slot_end-time.time() <= 900, "Need a confirmed 15 minute slot")
    from .a2_inner_delta_run import run
    run(args, docs, ix, {})


if __name__ == "__main__":
    main()
