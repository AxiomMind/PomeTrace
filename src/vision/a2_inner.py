"""F1 H38 inner review. Export a reproducible job before requesting permission."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .a1 import ROOT, _commit
from .a2_allowlist import _unique, add_policy_args, load_scope
from .a2_cache import config_digest
from .a2_extract import config
from .a2_inner_plan import inspect_frame
from .a2_plan import _tree
from .insid3_backend import DINOV3_SHA, INSID3_SHA, WEIGHT_SHA256

PURPOSE = "inner_reextract_review_only"
FORBIDDEN = ("full_extraction", "reuse", "overwrite", "training", "tuning",
             "scoring", "evaluation", "normal_bank", "publication", "inference")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def pinned(path, pin):
    path = Path(path)
    raw = path.read_bytes()
    require(not path.is_symlink() and hashlib.sha256(raw).hexdigest() == pin, "Input digest mismatch")
    return json.loads(raw, object_pairs_hook=_unique)


def match_row(frozen, scope, row):
    fruit, week = row["fruit_id"], row["week"]
    require((fruit, week) in scope.permitted and week <= "week_09"
            and re.fullmatch("[0-9a-f]{64}", row["image_sha256"]), "Unexpected query")
    info = inspect_frame(frozen, 1, fruit, week, [7, 3])
    require(info["affected"] and info["support"] == row["support"]
            and info["role"] == row["role"], "Inner role or ordered support differs")
    return [fruit, week, info]


def build_job(spec, assets, frozen, scope):
    require(spec["schema"] == "B-H38-inner-W10-prepared-v1"
            and spec["status"] == "prepared_not_issued" and spec["purpose"] == PURPOSE
            and spec["issued"] is spec["approved"] is False
            and spec["requires_new_segmentation"] is spec["requires_fresh_features"] is True
            and spec["output_status"] == "review"
            and all(v is False for k, v in spec.items() if k.endswith(("_allowed", "_granted", "_approved"))),
            "Expected B's locked preissue, never an executable grant")
    require(spec["held"] == [7, 3] and spec["inner_trees"] == [9]
            and spec["scope_sha256"] == scope.digest and spec["weights_sha256"] == WEIGHT_SHA256
            and spec["groups_sha256"] == scope.groups_sha256
            and spec["frozen_sha256"] == scope.frozen_sha256
            and all(type(d["fold"]) is int and d["fold"] == 1 and type(d["cutoff"]) is int
                    and d["cutoff"] == 10 for d in (spec, assets)), "Not F1 H38 W10")
    jobs = [match_row(frozen, scope, r) for r in assets["frames"]]
    job = dict(fold=1, tree=9, scope=scope.digest, jobs=jobs)
    refs = [k for _, _, info in jobs for k in info["support"]]
    values = dict(key_role_sha256=[[f, w, r["role"]] for f, w, r in jobs],
                  images_sha256=[[r["fruit_id"], r["week"], r["image_sha256"]] for r in assets["frames"]],
                  ordered_support_sha256=[[f, w, [k.split("__")[::-1] for k in r["support"]]]
                                          for f, w, r in jobs])
    require(all(hashlib.sha256(canonical(v)).hexdigest() == spec[k] for k, v in values.items()),
            "Source, role or ordered support digest drift")
    require([tuple(j[:2]) for j in jobs] == sorted({tuple(j[:2]) for j in jobs})
            and len(jobs) == spec["frames"] == 405 and len({j[0] for j in jobs}) == 53
            and Counter(j[2]["role"] for j in jobs) == {"inner_train": 315, "inner_val": 90}
            and sum(len(j[2]["support"]) == 1 for j in jobs) == 101
            and len(refs) == 1498 and len(set(refs)) == 6
            and set(refs) == set(assets["support_assets"])
            and config_digest(job) == spec["plan_id"], "Incomplete or different F1 job")
    for key, item in assets["support_assets"].items():
        require(item["week"] + "__" + item["fruit_id"] == key and
                all(item[t] == frozen["items"][key][t] for t in ("image_sha256", "mask_sha256")),
                "Frozen support asset changed")
    return job


def load_inputs(root, prepared, policies):
    path, pin = prepared
    spec = pinned(path, pin)
    assets = pinned(Path(path).with_name("F1.inputs.json"), spec["assets_sha256"])
    require(sorted(p for _, p in policies) == sorted(spec["policy_sha256"]), "Policy pins differ")
    scope = load_scope(root, policies, fold=1, cutoff=10)
    frozen = pinned(root / "local/a1/frozen.json", spec["frozen_sha256"])
    job = build_job(spec, assets, frozen, scope)
    # Constrain the frozen source before references() opens any support image.
    frozen["folds"][0]["support"] = [k for k in frozen["folds"][0]["support"]
                                    if _tree(k.split("__")[1]) != 9]
    return spec, assets, frozen, job


def documents(root, revision, pin, spec, job):
    require(re.fullmatch("[0-9a-f]{40}", revision), "Full execution commit required")
    versions = dict(frozen_sha256=spec["frozen_sha256"], groups_sha256=spec["groups_sha256"],
                    allowlist_sha256=spec["scope_sha256"])
    requirements = {}
    for rel in ("requirements.txt", "src/vision/requirements-insid3.txt"):
        raw = (root / rel).read_bytes().replace(b"\r\n", b"\n")
        requirements[rel] = hashlib.sha256(raw).hexdigest()
    deps = dict(**versions, policy_sha256=sorted(spec["policy_sha256"]),
                assets_sha256=spec["assets_sha256"], prepared_sha256=pin,
                plan_id=config_digest(job), execution_revision=revision,
                runtime_requirements={p: (root / p).read_text("utf8").splitlines() for p in requirements},
                runtime_versions="record at execution in environment.json",
                weights_sha256=WEIGHT_SHA256, dinov3_source_sha256=DINOV3_SHA,
                insid3_source_sha256=INSID3_SHA, requirements_lf_sha256=requirements,
                **{k: spec[k] for k in ("images_sha256", "ordered_support_sha256",
                                        "key_role_sha256", "d_fold_sha256")})
    cfg = config(versions, revision)
    cfg.update(fold=1, cutoff=10, held=[7, 3], inner_trees=[9], purpose=PURPOSE,
               support_policy="frozen_order_exclude_held_inner_same_fruit_and_future",
               dependencies_sha256=config_digest(deps), seed=17, plan_id=deps["plan_id"],
               version="review-v1", weights_sha256=WEIGHT_SHA256)
    digest = config_digest(cfg)
    output = f"local/runs/A2/inner/f1-w10-h38-inner-9/{revision}/{digest}/review-v1"
    request = dict(schema="A-H38-inner-request-v1", entrypoint="src.vision.a2_inner",
                   actual_execution_revision=revision, actual_config_sha256=digest,
                   dependencies_sha256=config_digest(deps), plan_id=deps["plan_id"],
                   prepared_sha256=pin, output=output, output_status="review", fold=1,
                   inner_trees=[9], cutoff=10, frames=405, purpose=PURPOSE,
                   approved=False, extraction_allowed=False)
    return {"job": job, "dependencies": deps, "config": cfg, "request": request}


def check_grant(approval, docs):
    """B issues a separate grant bound to the canonical request. D schedules independently."""
    require(approval is not None, "Separate B approval and SHA-256 required")
    record = pinned(*approval)
    req = docs["request"]
    expected = dict(schema="B-H38-inner-W10-grant-v1", request_sha256=config_digest(req),
                    issued=True, approved=True, extraction_allowed=True, inner_extraction_allowed=True,
                    requires_new_segmentation=True, requires_fresh_features=True, refit_approved=False,
                    **{name + "_allowed": False for name in FORBIDDEN})
    for field in ("actual_execution_revision", "actual_config_sha256", "dependencies_sha256",
                  "output", "output_status", "plan_id", "fold", "inner_trees", "cutoff", "frames", "purpose"):
        expected[field] = req[field]
    require(canonical(record) == canonical(expected), "Not the exact B grant for this inner job")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    add_policy_args(cli)
    cli.add_argument("--prepared", required=True, nargs=2, metavar=("FILE", "SHA256"))
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--export", type=Path)
    action.add_argument("--execute", action="store_true")
    action.add_argument("--readback", action="store_true")
    cli.add_argument("--approval", nargs=2, metavar=("FILE", "SHA256"))
    cli.add_argument("--slot-end", type=int, help="D-confirmed end, Unix seconds")
    cli.add_argument("--quota-bytes", type=int, help="Remaining work quota confirmed by D")
    cli.add_argument("--data", type=Path, default=ROOT.parent / "data")
    cli.add_argument("--deps", type=Path, default=ROOT / "local/a1-deps")
    args = cli.parse_args(argv)
    spec, assets, frozen, job = load_inputs(ROOT, args.prepared, args.policy)
    docs = documents(ROOT, _commit(ROOT), args.prepared[1], spec, job)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for name, value in docs.items():
            (args.export / (name + ".json")).write_bytes(canonical(value))
        print(json.dumps({k: config_digest(v) for k, v in docs.items()}))
        return
    check_grant(args.approval, docs)
    from .a2_inner_run import run
    run(ROOT, args, docs, assets, frozen)


if __name__ == "__main__":
    main()
