"""H38 F3/F5 inner plans. Never substitute an outer cache for a fresh segmentation."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from .a1 import ROOT, _commit
from .a2_allowlist import _unique, add_policy_args, load_scope
from .a2_archive_plan import BASE
from .a2_cache import config_digest
from .a2_extract import config
from .a2_fold import FRAME, RESERVE
from .a2_followup import by_key, software
from .a2_inner import canonical, pinned, require
from .a2_inner_delta import match
from .a2_inner_plan import inspect_frame
from .a2_inner_run import key, publish
from .insid3_backend import DINOV3_SHA, INSID3_SHA, WEIGHT_SHA256
from .plan import sha256 as file_hash

# tree, held, number of fruits, train frames, validation frames, references, outer frames
BATCHES = {3: (10, [8, 2], 59, 155, 21, 880, 922),
           5: (8, [5, 6], 53, 227, 35, 1206, 829)}


def make_job(fold, scope, frozen, assets, spec):
    tree, held, fruits, train, val, count, _ = BATCHES[fold]
    match(spec, schema="B-H38-inner-W10-prepared-v1", fold=fold, cutoff=10, held=held,
          inner_trees=[tree], approved=False, issued=False, extraction_allowed=False,
          requires_new_segmentation=True, requires_fresh_features=True,
          output_status="review", frames=train+val, scope_sha256=scope.digest,
          frozen_sha256=scope.frozen_sha256, groups_sha256=scope.groups_sha256,
          weights_sha256=WEIGHT_SHA256)
    match(assets, fold=fold, cutoff=10)
    rows = assets["frames"]
    jobs = []
    for r in rows:
        f, w = r["fruit_id"], r["week"]
        require((f, w) in scope.permitted and w <= "week_09" and
                re.fullmatch("[a-f0-9]{64}", r["image_sha256"]), "Out-of-scope query")
        info = inspect_frame(frozen, fold, f, w, held)
        require(info["affected"], "No support replacement")
        match(r, role=info["role"], support=info["support"])
        jobs.append([f, w, info])
    base = dict(fold=fold, tree=tree, scope=scope.digest, jobs=jobs)
    refs = [k for r in rows for k in r["support"]]
    require(jobs == sorted(jobs, key=lambda j: j[:2]) and len(by_key(rows)) == train+val
            and len({f for f, _, _ in jobs}) == fruits and len(refs) == count
            and set(refs) == set(assets["support_assets"])
            and Counter(r["role"] for r in rows) == Counter(inner_train=train, inner_val=val)
            and config_digest(base) == spec["plan_id"], "Incorrect inner plan")
    for k, item in assets["support_assets"].items():
        require(k == key(item) and all(item[n] == frozen["items"][k][n]
                for n in ("image_sha256", "mask_sha256")), "Support asset drift")
    images = [[r["fruit_id"], r["week"], r["image_sha256"]] for r in rows]
    roles = [[f, w, info["role"]] for f, w, info in jobs]
    support = [[f, w, [k.split("__")[::-1] for k in info["support"]]] for f, w, info in jobs]
    match(spec, images_sha256=sha256(canonical(images)).hexdigest(),
          key_role_sha256=sha256(canonical(roles)).hexdigest(),
          ordered_support_sha256=sha256(canonical(support)).hexdigest())
    return dict(**base, plan_id=config_digest(base), frames=rows, cutoff=10,
                support_assets=assets["support_assets"])


def outer_source(base, relative, pin, scope, job):
    fold = job["fold"]
    path = base/relative
    prefix = f"local/runs/A2/folds/f{fold}-w10"
    if fold == 3:
        pattern = prefix + r"-rev282-v2/([a-f0-9]{40})/[a-f0-9]{64}/review"
    else:
        pattern = prefix + r"(?:/[a-f0-9]{64}|-rev[0-9]+-v[0-9]+/([a-f0-9]{40})/[a-f0-9]{64}/review)"
    source = re.fullmatch(pattern, relative)
    require(source and path.resolve() == path and path.is_relative_to(base/"local/runs/A2/folds"),
            "Invalid outer path")
    require(not (path/"candidates.json").is_symlink(), "Redirected index")
    ix = pinned(path/"candidates.json", pin)
    if source.group(1):
        match(ix["config"], commit=source.group(1))
    match(ix, training_allowed=False, fold=fold, cutoff=10, weights_sha256=WEIGHT_SHA256,
          allowlist_sha256=scope.digest, groups_sha256=scope.groups_sha256,
          frozen_sha256=scope.frozen_sha256, config_sha256=config_digest(ix["config"]))
    require(not ix.get("inner_trees") and (path.parent if path.name == "review" else path).name
            == ix["config_sha256"], "Wrong source route")
    entries = by_key(ix["entries"])
    require(len(entries) == BATCHES[fold][-1] and
            {(r["fruit_id"], r["week"]) for r in entries.values()} == scope.permitted,
            "Wrong outer membership")
    for r in entries.values():
        require(r["role"] == "train" and r["is_pilot"] is False and r["status"] == "review",
                "Wrong outer role or review state")
    for row in job["frames"]:
        match(entries[key(row)], image_sha256=row["image_sha256"], role="train", is_pilot=False)
    return ix


def documents(args):
    root, fold = args.workspace, args.fold
    tree, held, _, train, val, _, _ = BATCHES[fold]
    scope = load_scope(root, args.policy, fold=fold, cutoff=10)
    spec = pinned(*args.prepared)
    inputs = Path(args.prepared[0]).parent
    frozen = pinned(root/"local/a1/frozen.json", scope.frozen_sha256)
    assets = pinned(inputs/"inputs.json", spec["assets_sha256"])
    require(sorted(p for _, p in args.policy) == sorted(spec["policy_sha256"]), "Policy drift")
    job = make_job(fold, scope, frozen, assets, spec)
    rel, pin = args.outer or (None, None)
    ix = outer_source(root, rel, pin, scope, job) if args.outer else None
    revision = _commit(ROOT)
    deps = dict(execution_revision=revision, source_index_sha256=pin, prepared_sha256=args.prepared[1],
                assets_sha256=spec["assets_sha256"], policy_sha256=sorted(spec["policy_sha256"]),
                software_lf_sha256=software(BASE), dinov3_source_sha256=DINOV3_SHA,
                insid3_source_sha256=INSID3_SHA, weights_sha256=WEIGHT_SHA256,
                expected_environment=json.loads((inputs/"environment.json").read_bytes(),
                                                object_pairs_hook=_unique),
                **{k: spec[k] for k in ("d_fold_sha256", "d_full_sha256", "d_manifest_sha256",
                                        "images_sha256", "ordered_support_sha256", "key_role_sha256")})
    cfg = config(dict(frozen_sha256=scope.frozen_sha256, groups_sha256=scope.groups_sha256,
                      allowlist_sha256=scope.digest), revision)
    cfg.update(fold=fold, cutoff=10, held=held, inner_trees=[tree], seed=17, plan_id=job["plan_id"],
               purpose="inner_reextract_review_only", weights_sha256=WEIGHT_SHA256,
               support_policy="exclude_held_inner_same_fruit_and_future",
               job_sha256=config_digest(job), dependencies_sha256=config_digest(deps))
    digest = config_digest(cfg)
    req = dict(schema="A-H38-remaining-request-v1", purpose=cfg["purpose"], fold=fold, cutoff=10,
               entrypoint="src.vision.a2_remaining_inner", execution_revision=revision,
               execution_config_sha256=digest, execution_job_sha256=config_digest(job),
               execution_dependencies_sha256=config_digest(deps), source_index_sha256=pin,
               source_output=rel, outer_dependency_pending=ix is None, output_status="review",
               execution_output=f"local/runs/A2/inner/f{fold}-w10-h38-inner-{tree}/{revision}/{digest}/review",
               frames=train+val, resegment=train+val, reencode=train+val, reuse_pending=0,
               min_free_bytes=RESERVE+(train+val)*(FRAME+2**20), slot_minutes=30,
               issued=False, approved=False, extraction_allowed=False, reuse_allowed=False,
               training_allowed=False, inference_allowed=False, scoring_allowed=False, tuning_allowed=False,
               normal_bank_allowed=False, publication_allowed=False, overwrite_allowed=False)
    return dict(config=cfg, request=req, dependencies=deps, job=job), frozen, ix


def authorize(approval, req):
    require(approval and req["outer_dependency_pending"] is False and req["source_index_sha256"],
            "Need outer acceptance, a rebound request and an independent grant")
    expected = dict(req, schema="B-H38-remaining-grant-v1", approved=True, issued=True,
                    outer_accepted=True, extraction_allowed=True, execution_request_sha256=config_digest(req))
    require(canonical(pinned(*approval)) == canonical(expected), "Different or incomplete grant")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    add_policy_args(cli)
    cli.add_argument("--fold", type=int, choices=BATCHES, required=True)
    cli.add_argument("--prepared", nargs=2, required=True)
    cli.add_argument("--outer", nargs=2, metavar=("RELATIVE_DIR", "INDEX_SHA256"))
    cli.add_argument("--workspace", type=Path, default=ROOT)
    cli.add_argument("--approval", nargs=2)
    cli.add_argument("--slot-end", type=int)
    cli.add_argument("--quota-bytes", type=int)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--export", type=Path)
    choice.add_argument("--execute", action="store_true")
    choice.add_argument("--readback", action="store_true")
    args = cli.parse_args(argv)
    args.workspace = args.workspace.resolve(strict=True)
    docs, frozen, ix = documents(args)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        for n, doc in docs.items():
            publish(args.export/(n+".json"), canonical(doc))
        return
    authorize(args.approval, docs["request"])
    from .a2_followup_run import run
    run(args, docs, frozen, ix, {})


if __name__ == "__main__":
    main()
