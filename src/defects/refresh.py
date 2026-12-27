"""Bind W10 development frames to their original A2 jobs, without granting any use."""
from dataclasses import dataclass, replace
from hashlib import sha256
import re
from types import MappingProxyType

from .bridge import WEIGHT_SHA256, _check_versions
from .subspace import parse_json, require, tree, valid_sha


PURPOSE = "support_refresh_review_only"
POLICY = "ordered_other_fruit_no_held_inner_or_future"
# H38 inner validation split, locked independently of feature availability.
INNER = (9, 6, 10, 7, 8)


@dataclass(frozen=True)
class FrameSource:
    config: str
    grant: str
    image: str
    outer: bool
    original: tuple = ()


def bind_refresh_jobs(scope, sources, required, *, conditional=None):
    """Bind originals before QC. sources yields (grant bytes, pin, config bytes, job bytes).

    The B2 caller supplies the H38 frame set and independently received grant digests.
    Outer matches remain conditional. A separate ready release and use approvals
    are always required. A later QC exclusion may remove, never add, a frame.
    conditional is the optional (original conditional inventory bytes, pin).
    """
    fold = scope.fold
    require(type(fold) is int and 2 <= fold <= 5 and scope.origin == 10
            and not scope.reconstructed and scope.refresh is None
            and len(scope.support_order) == len(scope.support) > 0
            and frozenset(scope.support_order) == scope.support, "Invalid W10 refresh scope")
    inner = INNER[fold-1]
    keys = set(required)
    require(keys and len(keys) == len(required) and keys <= scope.permitted
            and inner not in scope.held, "Invalid refresh roster")
    bound, configs = {}, set()
    for raw, pin, config_raw, job_raw in sources:
        require(sha256(raw).hexdigest() == pin, "Extraction grant digest mismatch")
        grant = parse_json(raw)
        cfg_pin = grant["actual_config_sha256"]
        require(cfg_pin not in configs and sha256(config_raw).hexdigest() == cfg_pin
                and sha256(job_raw).hexdigest() == grant["job_sha256"], "Wrong refresh job or config")
        configs.add(cfg_pin)
        cfg, job = parse_json(config_raw), parse_json(job_raw)
        outer = grant["role"] == "outer"
        require((outer and fold in (4, 5)) or (grant["role"] == "inner" and fold in (2, 3, 5)),
                "Unexpected refresh source role")
        require(grant["schema"] == "B-W10-support-refresh-grant-v1"
                and grant["output_status"] == "review"
                and all(grant[k] is True for k in ("issued", "approved", "extraction_allowed",
                                                   "support_version_accepted"))
                and all(grant[k] is False for k in ("reuse_allowed", "training_allowed",
                    "normal_bank_allowed", "publication_allowed", "residual_export_allowed",
                    "inference_allowed", "scoring_allowed")), "Invalid extraction-only grant")
        require(all(type(doc["fold"]) is int and doc["fold"] == fold and type(doc["cutoff"]) is int
                    and doc["cutoff"] == 10 for doc in (grant, cfg, job))
                and grant["held"] == cfg["held"] and len(cfg["held"]) == 2
                and frozenset(cfg["held"]) == scope.held
                and grant["inner_trees"] == cfg["inner_trees"] == ([] if outer else [inner])
                and all(type(t) is int for d in (grant, cfg) for t in d["held"] + d["inner_trees"])
                and grant["purpose"] == cfg["purpose"] == PURPOSE and cfg["support_policy"] == POLICY
                and grant["actual_execution_revision"] == cfg["commit"]
                and re.fullmatch("[a-f0-9]{40}", cfg["commit"])
                and grant["job_sha256"] == cfg["job_sha256"]
                and grant["dependencies_sha256"] == cfg["dependencies_sha256"]
                and valid_sha(cfg["dependencies_sha256"]) and cfg["seed"] == 17
                and type(cfg["seed"]) is int and cfg["weights_sha256"] == WEIGHT_SHA256
                and grant["scope_sha256"] == cfg["allowlist_sha256"] == scope.allowlist_sha256
                and grant["frozen_sha256"] == scope.frozen_sha256
                and "version" not in cfg and "mask_source" not in cfg,
                "Refresh job does not match the frozen split or encoder")
        _check_versions(dict(schema=1, fold=fold, cutoff=10, config=cfg, config_sha256=cfg_pin,
                             groups_sha256=cfg["groups_sha256"], weights_sha256=cfg["weights_sha256"]),
                        replace(scope, config=cfg_pin))
        seen = set()
        for r in job["frames"]:
            f, w = k = r["fruit_id"], r["week"]
            scope.check(f, w)
            require(k not in seen and valid_sha(r["image_sha256"]), "Duplicate or invalid source frame")
            seen.add(k)
            if k not in keys:
                continue
            refs = [(fid, week) for fid, week in scope.support_order if fid != f and week <= w]
            safe = [ref for ref in refs if tree(ref[0]) != inner]
            role = "train" if outer else ("inner_val" if tree(f) == inner else "inner_train")
            require(safe and r["role"] == role and r["support"] ==
                    [week + "__" + fid for fid, week in (refs if outer else safe)],
                    "Wrong refresh role or support order")
            if outer and refs != safe:
                continue  # Only an inner re-extraction may supply this frame.
            require(k not in bound, "Ambiguous refresh frame")
            bound[k] = FrameSource(cfg_pin, pin, r["image_sha256"], outer)
        require(type(grant["frames"]) is int and len(seen) == grant["frames"], "Job count mismatch")
    require(bound.keys() == keys and scope.config in {r.config for r in bound.values()},
            "Missing refresh frames or primary configuration")
    if conditional is not None:
        raw, digest = conditional
        require(sha256(raw).hexdigest() == digest, "Conditional source digest mismatch")
        prior = parse_json(raw)[str(fold)]
        reusable = {k for k, v in bound.items() if v.outer}
        require(reusable and type(prior["fold"]) is int and prior["fold"] == fold and prior["reuse_allowed"] is False
                and prior["publication_allowed"] is False and valid_sha(prior["index_sha256"]),
                "Need the original conditional inventory")
        for row in prior["conditional"]:
            w, f = row["key"].split("__")
            k = f, w
            require(k in reusable and row["role"] == ("inner_val" if tree(f) == inner else "inner_train")
                    and prior["config_sha256"] == bound[k].config and valid_sha(row["sha256"])
                    and valid_sha(row["mask_sha256"]), "Invalid conditional source")
            reusable.remove(k)
            bound[k] = replace(bound[k], original=(row["sha256"], row["mask_sha256"]))
        require(not reusable, "Incomplete conditional inventory")
    return replace(scope, refresh=MappingProxyType(bound))


def frame_source(scope, row):
    """Resolve a single frame against its pinned extraction and any original outer bytes."""
    item = scope.refresh.get((row["fruit_id"], row["week"]))
    require(item is not None and item.image == row.get("image_sha256")
            and item.config == row.get("config_sha256"), "Frame does not match bound refresh job")
    if item.outer:
        require(row.get("reuse_allowed") is True and item.original == (row["sha256"], row["mask_sha256"]),
                "Outer frame lacks reuse approval or original byte identities")
    return replace(scope, config=item.config)
