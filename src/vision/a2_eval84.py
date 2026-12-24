"""W10 outer history only. B's roster is an input to an application, never permission."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from .a1 import ROOT, _commit
from .a2_allowlist import _unique, add_policy_args, load_scope
from .a2_cache import config_digest
from .a2_extract import config
from .a2_fold import FRAME, RESERVE
from .a2_inner import canonical, pinned, require
from .a2_sources import EVAL_COUNTS, pin
from .a2_plan import _tree, support_keys
from .insid3_backend import DINOV3_SHA, INSID3_SHA, WEIGHT_SHA256

DENY = ("training", "scoring", "normal_bank", "publication", "prediction", "evaluation",
        "inference", "tuning", "support", "reuse", "overwrite", "residual_export",
        "refit", "other_folds", "other_windows")


def job_for(scope, frozen, windows, reference):
    fold = scope.fold
    held = json.loads((ROOT/"protocol/folds.json").read_bytes())[fold-1]
    count = EVAL_COUNTS[fold-1]
    require(scope.cutoff == 10 and reference["role"] == "eval"
            and reference["fold"] == fold and reference["cutoff"] == 10
            and reference["held"] == held and reference["scope_sha256"] == scope.digest
            and reference["frozen_sha256"] == scope.frozen_sha256, "Wrong reference")
    fruits = [r["fruit_id"] for r in windows if r["fold"] == fold and r["origin"] == "week_10"
              and r["history"] == ["week_08", "week_09", "week_10"]
              and all((r["fruit_id"], w) in scope.held_candidates for w in r["history"])]
    require(len(set(fruits)) == len(fruits) and len(fruits)*3 == count, "Changed protocol windows")
    keys = sorted((f, f"week_{i:02}") for f in fruits for i in (8, 9, 10))
    require(hashlib.sha256(canonical(keys)).hexdigest() == reference["evaluation_keys_sha256"]
            and len(reference["rows"]) == len(keys), "Changed evaluation keys")
    frames, used = [], set()
    for (fid, week), row in zip(keys, reference["rows"]):
        refs = support_keys(frozen, fold, 10, fid, week)
        require(_tree(fid) in held and (fid, week) not in scope.permitted
                and (fid, week, week+"__"+fid) == (row["fruit_id"], row["week"], row["key"])
                and refs and refs == row["support"] and len(set(refs)) == len(refs),
                "Changed order, role or support")
        for k in refs:
            w, f = k.split("__")
            require(w <= week and f != fid and _tree(f) not in held
                    and (f, w) in scope.support, "Support leakage")
        used.update(refs)
        frames.append(dict(fruit_id=fid, week=week, support=refs, role="eval",
                           image_sha256=pin(row["image_sha256"])))
    assets = {k: {n: frozen["items"][k][n] for n in ("image_sha256", "mask_sha256")}
              for k in used}
    require(assets == reference["support_assets"] and len(assets) == len(used)
            and sum(len(r["support"]) for r in frames) ==
            (616 if fold == 1 else reference["support_references"]),
            "Support records changed")
    return dict(fold=fold, cutoff=10, frames=frames, support_assets=assets)


def documents(root, args):
    fold = args.fold
    scope = load_scope(root, args.policy, fold=fold, cutoff=10)
    frozen = pinned(root/"local/a1/frozen.json", scope.frozen_sha256)
    protocol = (root/"protocol/test_joint.jsonl").read_bytes()
    windows = [json.loads(line, object_pairs_hook=_unique) for line in protocol.splitlines()]
    ref = pinned(*args.reference)
    job = job_for(scope, frozen, windows, ref)
    revision = _commit(root)
    cfg = config(dict(allowlist_sha256=scope.digest, groups_sha256=scope.groups_sha256,
                      frozen_sha256=scope.frozen_sha256), revision)
    digest = config_digest(cfg)
    deps = dict(execution_revision=revision, policy_sha256=sorted(v for _, v in args.policy),
                weights_sha256=WEIGHT_SHA256, insid3_source_sha256=INSID3_SHA,
                dinov3_source_sha256=DINOV3_SHA, seed=17, protocol_sha256=hashlib.sha256(protocol).hexdigest(),
                requirements={n: hashlib.sha256((root/n).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                              for n in ("requirements.txt", "src/vision/requirements-insid3.txt")})
    rows = job["frames"]
    req = dict(schema=f"A-F{fold}-eval{len(rows)}-request-v1", purpose="evaluation_history", role="eval",
               fold=fold, held=ref["held"], cutoff=10, weeks=[8, 9, 10], windows=len(rows)//3, frames=len(rows),
               entrypoint="src.vision.a2_eval84", actual_execution_revision=revision,
               actual_config_sha256=digest, dependencies_sha256=config_digest(deps),
               job_sha256=config_digest(job), scope_sha256=scope.digest,
               reference_sha256=args.reference[1], roster_sha256=ref["roster_sha256"],
               evaluation_keys_sha256=ref["evaluation_keys_sha256"],
               images_sha256=hashlib.sha256(canonical([[r["fruit_id"], r["week"], r["image_sha256"]] for r in rows])).hexdigest(),
               support_sha256=config_digest(dict(refs=[[r["fruit_id"], r["week"], r["support"]] for r in rows])),
               support_references=sum(len(r["support"]) for r in rows),
               output=f"local/runs/A2/eval/f{fold}-w10/{digest}/review-v1",
               output_status="review", min_free_bytes=RESERVE+len(rows)*(FRAME+2**20), slot_minutes=15,
               cpu_readback_frames=len(rows), approved=False, issued=False, extraction_allowed=False,
               **{k+"_allowed": False for k in DENY})
    return dict(job=job, dependencies=deps, config=cfg, request=req), frozen


def authorize(grant, request):
    expected = dict(schema=f"B-F{request['fold']}-eval{request['frames']}-grant-v1", issued=True, approved=True, synthetic=False,
                    extraction_allowed=True, request_sha256=config_digest(request),
                    **{k+"_allowed": False for k in DENY})
    for field in ("purpose", "fold", "role", "cutoff", "frames", "scope_sha256", "job_sha256",
                  "actual_execution_revision", "actual_config_sha256", "dependencies_sha256",
                  "output", "output_status", "slot_minutes"):
        expected[field] = request[field]
    require(all(canonical(grant.get(k)) == canonical(v) for k, v in expected.items())
            and all(k in expected or not k.endswith("_allowed") or v is False for k, v in grant.items()),
            "Separate evaluation-history extraction permission required")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    add_policy_args(cli)
    cli.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    cli.add_argument("--reference", nargs=2, required=True)
    cli.add_argument("--approval", nargs=2)
    cli.add_argument("--slot-end", type=int)
    cli.add_argument("--quota-bytes", type=int)
    cli.add_argument("--data", type=Path, default=ROOT.parent/"data")
    cli.add_argument("--deps", type=Path, default=ROOT/"local/a1-deps")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", type=Path)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--readback", action="store_true")
    args = cli.parse_args()
    docs, frozen = documents(ROOT, args)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for k, v in docs.items():
            (args.export/(k+".json")).write_bytes(canonical(v))
        print(config_digest(docs["request"]))
        return
    require(args.approval, "Missing independent grant")
    authorize(pinned(*args.approval), docs["request"])
    if args.execute:
        require(args.slot_end and 15 < args.slot_end-time.time() <= 900, "Check D's 15 minute slot")
    from .a2_inner_run import run
    run(ROOT, args, docs, docs["job"], frozen)


if __name__ == "__main__":
    main()
