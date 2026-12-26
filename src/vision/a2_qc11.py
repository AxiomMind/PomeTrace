"""F1 QC11 preflight. The default command never reads a feature or creates a release."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .a1 import ROOT
from .a2_allowlist import _unique, add_policy_args, load_scope
from .a2_cache import config_digest
from .a2_fold_release import check_npz, digest, document, read
from .a2_plan import _tree, _week
from .a2_sources import WEIGHT_SHA256, check_evidence, pin, require


def key(row):
    f, w = row["fruit_id"], row["week"]
    _tree(f)
    require(_week(w) <= 10, "Future frame")
    return w + "__" + f


def by_key(rows):
    result = {key(r): r for r in rows}
    require(len(result) == len(rows) and all(r.get("key", k) == k for k, r in result.items()),
            "Duplicate or inconsistent key")
    return result


def routes(review, planned, holds, delta):
    """Routes are selectors, never user-controlled filesystem paths."""
    entries = by_key(review["entries"])
    missing = {w + "__" + f for f, w in holds}
    changed = set(delta["keys"])
    require(len(holds) == len(missing) == 2 and entries.keys() == planned.keys() - missing
            and missing <= planned.keys() and all(planned[k]["role"] == "inner_train" for k in missing),
            "Only the two additional training holds can leave the parent job")
    require(len(changed) == len(delta["keys"]) == 1 and changed <= entries.keys()
            and review["override_keys"] == delta["keys"]
            and review["locations"] == {k: "delta" if k in changed else "parent" for k in entries},
            "Unexpected delta route")
    for k, r in entries.items():
        job = planned[k]
        val = _tree(r["fruit_id"]) == 9
        require(r["path"] == k + ".npz" and r["status"] == "review" and r["is_pilot"] is False
                and r["role"] == job["role"] == ("inner_val" if val else "inner_train")
                and r["image_sha256"] == job["image_sha256"]
                and r["revision"] is (k in changed)
                and [key(s) for s in r["support"]] == job["support"], "Job or role mismatch")
        if k in changed:
            require(val and r["mask_sha256"] == delta["mask_sha256"]
                    and r["source_feature_sha256"] == delta["source_feature_sha256"] != r["sha256"]
                    and r["revision_chain_sha256"] == delta["revision_chain_sha256"],
                    "Delta lacks a new validation feature or matching revision")
    return entries


def check_row(scope, source, row, request, quality, bank):
    k = key(row)
    val = _tree(row["fruit_id"]) == 9
    require(all(source[n] == row[n] for n in ("sha256", "mask_sha256", "image_sha256", "path",
                                              "support", "valid_patches", "revision", "config_sha256"))
            and request["source_feature_sha256"] == quality["feature_sha256"] == row["sha256"]
            and row["source_role"] == request["source_role"] == quality["role"] == source["role"]
            and row["role"] == request["role"] == "train" and row["is_pilot"] is False
            and row["status"] == "review" and quality["cpu_integrity_passed"] is True
            and quality["recorded_time_bounds_passed"] is True
            and request["requires_version_resolution"] is False, "Different frame or unresolved quality")
    require(row["evidence_sha256"] == request["evidence_sha256"] == quality["evidence_sha256"]
            and row["evidence"]["revised"] is row["revision"], "Unbound evidence")
    check_evidence(row, row["evidence_sha256"])
    if row["revision"]:
        require(row["revision_chain_sha256"] == source["revision_chain_sha256"]
                == row["evidence"]["inputs"]["revision"]["basis_sha256"]
                and quality["human_mask_approval_for_encoded_source"] is True, "Wrong revision evidence")
    refs = [(s["fruit_id"], s["week"]) for s in source["support"]]
    expected = {(f, w) for f, w in scope.support if _tree(f) != 9 and f != row["fruit_id"]
                and w <= row["week"]}
    require(len(refs) == len(expected) > 0 and set(refs) == expected, "Support isolation failure")
    offsets = request["bank_only_offsets_proposed"]
    require(request["requested_use"] == ("validation_only" if val else "fit")
            and request["requested_bank_candidate"] is (k in bank) and not (val and k in bank)
            and (k in bank or not offsets) and offsets == sorted(set(offsets))
            and all(type(i) is int and 0 <= i < row["valid_patches"] for i in offsets)
            and len(offsets) < row["valid_patches"], "Invalid bank permission or offsets")


def preflight(scope, bundle, lineage, request_pin, refresh_pin):
    """Read private metadata only. The two grants here are extraction records."""
    bundle, lineage = Path(bundle).absolute(), Path(lineage).absolute()
    req = document(bundle / "purpose390.request.json", pin(request_pin))

    def bound(name, field):
        return document(bundle / name, pin(req[field]))

    cfg = bound("source/config.json", "config_sha256")
    review = bound("review-index.json", "review_index_sha256")
    delta = bound("grant.json", "delta_grant_sha256")
    ledger = bound("excluded383.pending.json", "exclusion_ledger_sha256")
    evidence = bound("evidence390.pending.json", "evidence_file_sha256")
    qa = bound("quality390.pending.json", "quality_precheck_sha256")
    plan = document(lineage / "qc-plan.pending.json", pin(req["plan_sha256"]))
    grant_raw = read(lineage / "fold_1/F1-dev.grant.json", pin(refresh_pin))
    grant = json.loads(grant_raw, object_pairs_hook=_unique)
    job_raw = read(lineage / "fold_1/job.json", pin(cfg["job_sha256"]))
    job = json.loads(job_raw, object_pairs_hook=_unique)
    require(scope.fold == req["fold"] == cfg["fold"] == job["fold"] == grant["fold"] == 1
            and scope.cutoff == cfg["cutoff"] == req["cutoff"] == job["cutoff"] == grant["cutoff"] == 10
            and cfg["purpose"] == grant["purpose"] == "support_refresh_review_only"
            and cfg["support_policy"] == "ordered_other_fruit_no_held_inner_or_future"
            and cfg["seed"] == 17 and cfg["held"] == grant["held"] == [7, 3]
            and cfg["inner_trees"] == grant["inner_trees"] == [9]
            and cfg["groups_sha256"] == scope.groups_sha256
            and scope.digest == cfg["allowlist_sha256"] == req["allowlist_sha256"] == grant["scope_sha256"]
            and scope.frozen_sha256 == cfg["frozen_sha256"] == grant["frozen_sha256"]
            and cfg["weights_sha256"] == WEIGHT_SHA256, "Wrong scope or encoder")
    require(grant["schema"] == "B-W10-support-refresh-grant-v1" and grant["role"] == "inner"
            and grant["issued"] is grant["approved"] is grant["support_version_accepted"] is True
            and grant["extraction_allowed"] is True and grant["output_status"] == "review"
            and grant["training_allowed"] is grant["publication_allowed"] is False
            and refresh_pin == plan["refresh_grant_sha256"] == delta["original_grant_sha256"]
            and grant["job_sha256"] == cfg["job_sha256"] == plan["refresh_job_sha256"]
            and grant["actual_execution_revision"] == cfg["commit"] == delta["encoder_revision"]
            and grant["dependencies_sha256"] == cfg["dependencies_sha256"] == delta["dependencies_sha256"]
            and grant["actual_config_sha256"] == req["config_sha256"] == config_digest(cfg)
            == plan["refresh_config_sha256"] == review["config_sha256"] == delta["config_sha256"]
            and req["source_sha256"] == plan["refresh_source_sha256"] == review["source_sha256"]
            == delta["source_index_sha256"], "Different refresh lineage")
    require(req["schema"] == "A-QC11-purpose-request-v1" and req["approved"] is False
            and req["purpose_requested"] == "d2_visual_source"
            and grant["frames"] == 392 and plan["fold"] == 1 and plan["cutoff"] == 10
            and all(doc["status"] == "pending" and doc["approved"] is False
                    and doc["source_sha256"] == req["source_sha256"]
                    for doc in (ledger, evidence, qa))
            and review["status"] == "review" and review["grant_sha256"] == req["delta_grant_sha256"]
            and delta["purpose"] == "single_reviewed_mask_reencode" and delta["issued"] is True
            and delta["approved"] is True and delta["publication_allowed"] is False
            and delta["qc_plan_sha256"] == req["plan_sha256"]
            and delta["revision_chain_sha256"] == req["revision_chain_sha256"],
            "Unbound revision or purpose")
    revision = bound("revision/update.review.json", "revision_chain_sha256")
    require(revision["human_confirmed"] is True and revision["key"] == delta["keys"][0]
            and revision["reviewed_mask_sha256"] == delta["mask_sha256"]
            and revision["original_mask_sha256"] == delta["original_mask_sha256"]
            and revision["original_mask_sha256"] != delta["mask_sha256"], "Revision substitution")
    planned = by_key(job["frames"])
    source = routes(review, planned, plan["additional_hold"], delta)
    requested, entries = by_key(req["rows"]), by_key(evidence["entries"])
    checks = {r["key"]: r for r in qa["rows"]}
    excluded = by_key(ledger["excluded"])
    bank = {w + "__" + f for f, w in plan["normal"]}
    history = {w + "__" + f for f, w in plan["history"]}
    require(req["ordered_windows"] == plan["windows"] and len(plan["windows"]) == 274
            and req["residual_paths_sha256"] == plan["residual_paths_sha256"]
            and req["window_keys_sha256"] == plan["window_keys_sha256"]
            and {f"week_{t:02d}__{f}" for f, end in plan["windows"]
                 for t in range(end - 2, end + 1)} == history, "Different history or residual roster")
    require(len(planned) == grant["frames"] == 392 and len(entries) == 390
            and len(bank) == 106 and len(history) == 368 and len(qa["rows"]) == len(entries)
            and sum(r["role"] == "inner_val" for r in source.values()) == 90
            and entries.keys() == source.keys() == checks.keys() == requested.keys() == bank | history
            and not entries.keys() & excluded.keys()
            and entries.keys() | excluded.keys() == {w + "__" + f for f, w in scope.permitted}
            and Counter(r["reason"] for r in excluded.values()) == ledger["counts"]
            and ledger["counts"] == {"not_authorized": 383}
            and not any(w + "__" + f in entries for f, w in plan["held"]), "QC11 scope drift")
    for k, row in entries.items():
        require(row["config_sha256"] == req["config_sha256"] and requested[k]["history"] is (k in history)
                and source[k]["weights_sha256"] == WEIGHT_SHA256, "Configuration or history mismatch")
        check_row(scope, source[k], row, requested[k], checks[k], bank)
    return dict(req=req, entries=entries, requested=requested, cfg=cfg, ledger=ledger,
                feature_bytes=sum(q["cpu_checks"]["bytes"] for q in qa["rows"]),
                routes=review["locations"], job=job_raw, refresh=grant_raw, request_pin=request_pin)


def approval(data, grant):
    """The release grant must explicitly approve the exact QC11 request and row uses."""
    req = data["req"]
    require(grant.get("schema") == "a2-fold-grant-v1" and grant.get("purpose") == "supervised_training"
            and grant.get("role") == "train" and grant.get("fold") == 1 and grant.get("cutoff") == 10
            and grant.get("inner_trees") == [9] and grant.get("release") == req["proposed_version"]
            and grant.get("request_sha256") == data["request_pin"]
            and grant.get("quality_sha256") == req["quality_precheck_sha256"]
            and grant.get("scope_sha256") == req["allowlist_sha256"]
            and all(grant.get(k) == req[k] for k in ("source_sha256", "config_sha256", "weights_sha256",
                                                     "review_index_sha256", "plan_sha256"))
            and all(grant.get(k) is True for k in ("approved", "issued", "quality_accepted",
                    "time_verified", "publication_allowed", "training_allowed", "validation_allowed",
                    "normal_bank_allowed", "residual_export_allowed"))
            and all(grant.get(k) is False for k in ("synthetic", "evaluation_allowed", "scoring_allowed")),
            "Missing independent QC11 publication and use approval")
    approved = by_key(grant["rows"])
    require(approved.keys() == data["entries"].keys(), "Incomplete QC11 row approvals")
    for k, row in data["entries"].items():
        decision, asked = approved[k], data["requested"][k]
        val = _tree(row["fruit_id"]) == 9
        require(decision.get("include") is True and decision.get("training_allowed") is (not val)
                and decision.get("validation_allowed") is val
                and decision.get("normal_bank_allowed") is asked["requested_bank_candidate"]
                and decision.get("evidence_sha256") == row["evidence_sha256"]
                and decision.get("quality_accepted") is True and decision.get("time_verified") is True
                and decision.get("evaluation_allowed") is decision.get("scoring_allowed") is False
                and all(type(j) is int for j in decision.get("excluded_patches", []))
                and decision.get("excluded_patches", []) == asked["bank_only_offsets_proposed"],
                "Approval changes role, quality, evidence or normal-bank offsets")
    return approved


def publish(data, grant_path, grant_pin, parent, delta, dest):
    """Copy verified arrays once into a fresh standalone directory. Never link into review."""
    grant_raw = read(Path(grant_path).absolute(), pin(grant_pin))
    grant = json.loads(grant_raw, object_pairs_hook=_unique)
    approved = approval(data, grant)
    req, ledger, cfg = data["req"], data["ledger"], data["cfg"]
    roots = {"parent": Path(parent).absolute(), "delta": Path(delta).absolute()}
    dest = Path(dest).absolute()
    require(re.fullmatch(r"release-[a-zA-Z0-9_-]+", grant["release"]) and dest.parent.name == grant["release"]
            and dest.name == "fold_1" and dest.resolve() == dest and not dest.exists()
            and not dest.is_symlink() and roots["parent"] != roots["delta"]
            and all(not dest.is_relative_to(root.resolve()) for root in roots.values()),
            "Choose a fresh versioned fold outside the source directories")
    read(roots["parent"] / "candidates.json", req["source_sha256"])
    read(roots["delta"] / "review-index.json", req["review_index_sha256"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    audit = dict(source_sha256=req["source_sha256"], grant_sha256=grant_pin,
                 quality_sha256=grant["quality_sha256"], excluded=ledger["excluded"],
                 counts=ledger["counts"], review_index_sha256=req["review_index_sha256"])
    flags = dict(quality_accepted=True, time_verified=True, publication_allowed=True,
                 evaluation_allowed=False, scoring_allowed=False, status="ready", synthetic=False)
    index = dict(**flags, schema=1, purpose="d2_visual_source", version=grant["release"],
                 fold=1, cutoff=10, inner_trees=[9], config=cfg, config_sha256=req["config_sha256"],
                 groups_sha256=cfg["groups_sha256"], frozen_sha256=cfg["frozen_sha256"],
                 allowlist_sha256=cfg["allowlist_sha256"], weights_sha256=WEIGHT_SHA256,
                 training_allowed=True, validation_allowed=True, normal_bank_allowed=True,
                 residual_export_allowed=True, entries=[], provenance={"train": audit})
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "fold_1"
        stage.mkdir()
        for k, row in sorted(data["entries"].items()):
            raw = read(roots[data["routes"][k]] / row["path"], row["sha256"])
            check_npz(raw, row, 1, req["config_sha256"])
            (stage / row["path"]).write_bytes(raw)
            read(stage / row["path"], row["sha256"])
            decision = approved[k]
            item = dict(row, **flags)
            for name in ("training_allowed", "validation_allowed", "normal_bank_allowed"):
                item[name] = decision[name]
            if item["normal_bank_allowed"]:
                item["excluded_patches"] = decision.get("excluded_patches", [])
            index["entries"].append(item)
        for name, content in (("job.json", data["job"]), ("F1-dev.grant.json", data["refresh"]),
                              ("publication.grant.json", grant_raw)):
            (stage / name).write_bytes(content)
            read(stage / name, digest(content))
        raw = json.dumps(index, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
        (stage / "index.json").write_bytes(raw)
        document(stage / "index.json", digest(raw))
        require(not dest.exists() and not dest.is_symlink(), "Release already exists")
        stage.rename(dest)
    return digest(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_args(parser)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--scope-root", type=Path, default=ROOT,
                        help="Checkout with the refresh run's frozen supports and protocol")
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--refresh-sha256", required=True)
    parser.add_argument("--publish", nargs=5, metavar=("GRANT", "SHA256", "PARENT", "DELTA", "DEST"))
    args = parser.parse_args()
    scope = load_scope(args.scope_root, args.policy, fold=1, cutoff=10)
    data = preflight(scope, args.bundle, args.lineage, args.request_sha256, args.refresh_sha256)
    if args.publish:
        require(Path(args.publish[-1]).resolve().is_relative_to((ROOT / "local").resolve()),
                "Private output only")
        print(publish(data, *args.publish))
    else:
        print(json.dumps(dict(mode="metadata_only", routes=dict(Counter(data["routes"].values())),
                              feature_bytes=data["feature_bytes"],
                              ready=0)))


if __name__ == "__main__":
    main()
