"""W10 support replacement: metadata export or separately granted fresh segmentation.

Use an isolated checkout containing the proposed local/a1 tree. Never update the
historic tree in place. Evaluation histories stay on a2_eval84.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .a1 import ROOT, _commit
from .a2_allowlist import _unique, add_policy_args, load_scope
from .a2_cache import config_digest
from .a2_extract import config
from .a2_fold import FRAME, RESERVE
from .a2_inner import canonical, pinned, require
from .a2_inner_plan import INNER, inspect_frame
from .a2_plan import _tree, support_keys
from .a2_sources import pin
from .insid3_backend import DINOV3_SHA, INSID3_SHA, WEIGHT_SHA256

# Original identities, fresh queries, validation subset, proposed minutes.
BATCHES = {1: (405, 392, 90, 30), 3: (176, 176, 21, 30),
           4: (915, 915, 0, 45), 5: (829, 829, 0, 45)}
# H38 gaps after the nine signed runs. Frames, validation, changed supports, references, minutes.
SUPPLEMENT = {2: (514, 89, 281, 1638, 45), 3: (364, 42, 0, 1322, 30),
              5: (262, 35, 262, 1206, 30)}
DENY = ("training", "evaluation", "inference", "tuning", "publication", "scoring",
        "normal_bank", "residual_export", "reuse", "overwrite", "other_folds", "other_windows")


def check_replacement(raw, change):
    """Reverse only the declared support hash replacements, preserving original bytes."""
    require(sha256(raw).hexdigest() == change["candidate_frozen_sha256"],
            "Wrong frozen candidate")
    frozen = json.loads(raw, object_pairs_hook=_unique)
    original = raw
    keys = {k for k, item in frozen["items"].items() if item["role"] == "support"}
    rows = change["changes"]
    require(len(rows) == len(keys) == 10 and {r["key"] for r in rows} == keys,
            "Incomplete support set")
    for r in rows:
        item = frozen["items"][r["key"]]
        new, old = pin(r["new_mask_sha256"]), pin(r["old_mask_sha256"])
        require(item["image_sha256"] == pin(r["image_sha256"]) and item["mask_sha256"] == new
                and new != old and raw.count(new.encode()) == 1 and old.encode() not in raw
                and r["human_basis"] == "current_frame_only", "Invalid support replacement")
        original = original.replace(new.encode(), old.encode())
    require(sha256(original).hexdigest() == change["base_frozen_sha256"],
            "Unrelated frozen content changed")
    return frozen


def selected_keys(roster, original):
    def keys(name):
        values = roster[name]
        result = {w + "__" + f for f, w in values}
        require(len(result) == len(values), "Duplicate F1 membership")
        return result

    active, history, normal = keys("required"), keys("history"), keys("normal")
    held, unused = keys("held"), keys("unused")
    require((len(active), len(history), len(normal), len(held), len(unused)) ==
            (392, 369, 108, 9, 4) and active == history | normal
            and active | held | unused == original and len(original) == 405
            and not any(_tree(k.split("__")[1]) == INNER[0] for k in normal),
            "F1 hold, validation or history membership mismatch")
    return active


def query(scope, frozen, held, fruit, week, row):
    fold = scope.fold
    require((fruit, week) in scope.permitted and _tree(fruit) not in held,
            "Query outside development scope")
    if fold in (1, 3):
        plan = inspect_frame(frozen, fold, fruit, week, held)
        require(week <= "week_09" and plan["affected"], "Unexpected inner frame")
        role, refs = plan["role"], plan["support"]
    else:
        role, refs = "train", support_keys(frozen, fold, 10, fruit, week)
    require(row["role"] == role and refs == row["support"] and
            all(tuple(k.split("__")[::-1]) in scope.support for k in refs),
            "Wrong role or ordered support")
    return dict(fruit_id=fruit, week=week, role=role, support=refs,
                image_sha256=pin(row["image_sha256"]))


def build_job(scope, frozen, held, prior, roster=None):
    fold = scope.fold
    before, count, validation, _ = BATCHES[fold]
    require(prior["fold"] == fold and prior["cutoff"] == scope.cutoff == 10,
            "Wrong fold or cutoff")
    rows = prior["frames"]
    source = rows if fold == 1 else {r["week"] + "__" + r["fruit_id"]: r for r in rows}
    require(len(source) == len(rows) == before, "Incomplete or duplicate prior frames")
    selected = selected_keys(roster, set(source)) if fold == 1 else set(source)
    frames = [query(scope, frozen, held, *k.split("__")[::-1], source[k])
              for k in sorted(selected)]
    if fold in (4, 5):
        require({(r["fruit_id"], r["week"]) for r in frames} == scope.permitted,
                "Partial outer roster")
    roles = Counter(r["role"] for r in frames)
    require(len(frames) == count and roles["inner_val"] == validation, "Wrong role counts")
    used = {k for r in frames for k in r["support"]}
    assets = {k: {f: frozen["items"][k][f] for f in ("image_sha256", "mask_sha256")}
              for k in used}
    return dict(fold=fold, cutoff=10, frames=frames, support_assets=assets)


def supplement_job(scope, frozen, held, proposal):
    """Prepare a new inner job from a proposal. No extraction or reuse rights are inherited."""
    fold = scope.fold
    require(fold in SUPPLEMENT and proposal["fold"] == fold and proposal["cutoff"] == scope.cutoff == 10
            and proposal["held"] == sorted(held) and proposal["inner_trees"] == [INNER[fold-1]]
            and proposal["scope_sha256"] == scope.digest and proposal["frozen_sha256"] == scope.frozen_sha256
            and proposal["status"] == "proposal_only" and proposal["approved"] is proposal["issued"] is False
            and proposal["extraction_allowed"] is False
            and all(v is False for k, v in proposal.items() if k.endswith("_allowed")),
            "Wrong pending supplement or scope")
    count, validation, affected, references, _ = SUPPLEMENT[fold]
    rows = proposal["candidates"]
    require(proposal["frames_needed"] == len(rows) == count
            and len({(r["fruit_id"], r["week"]) for r in rows}) == count, "Incomplete supplement")
    frames = []
    for row in rows:
        fruit, week = row["fruit_id"], row["week"]
        require((fruit, week) in scope.permitted and week <= "week_09", "Outside H38 development")
        plan = inspect_frame(frozen, fold, fruit, week, held)
        reason = "needs_inner" if plan["affected"] else "needs_outer_subset"
        require(row["reason"] == reason and row["role"] == plan["role"]
                and row["support"] == plan["support"]
                and all(tuple(k.split("__")[::-1]) in scope.support for k in plan["support"]),
                "Wrong supplement role, reason or ordered supports")
        frames.append(dict(fruit_id=fruit, week=week, role=plan["role"], support=plan["support"],
                           image_sha256=pin(row["image_sha256"])))
    require(sum(r["role"] == "inner_val" for r in frames) == validation
            and sum(r["reason"] == "needs_inner" for r in rows) == affected
            and sum(len(r["support"]) for r in frames) == references, "Changed supplement totals")
    used = {k for r in frames for k in r["support"]}
    assets = {k: {f: frozen["items"][k][f] for f in ("image_sha256", "mask_sha256")} for k in used}
    require(assets == proposal["support_assets"], "Different support assets")
    return dict(fold=fold, cutoff=10, frames=frames, support_assets=assets)


def documents(root, args):
    folder, digest = args.inputs
    folder = Path(folder)
    manifest = pinned(folder / "inputs.json", digest)
    fold = args.fold
    require(manifest["fold"] == fold, "Wrong input folder")
    change = pinned(folder / "support-change.json", manifest["change_sha256"])
    scope = load_scope(root, args.policy, fold=fold, cutoff=10)
    raw = (root / "local/a1/frozen.json").read_bytes()
    frozen = check_replacement(raw, change)
    require(scope.frozen_sha256 == change["candidate_frozen_sha256"], "Frozen scope drift")
    held = json.loads((root / "protocol/folds.json").read_bytes())[fold - 1]
    if "supplement_sha256" in manifest:
        proposal = pinned(folder / "proposal.json", pin(manifest["supplement_sha256"]))
        job = supplement_job(scope, frozen, held, proposal)
        source = dict(supplement_sha256=manifest["supplement_sha256"],
                      source_type=proposal["source_type"], source_sha256=pin(proposal["source_sha256"]),
                      work_order_sha256=pin(proposal["work_order_sha256"]),
                      reference_register_sha256=pin(proposal["reference_register_sha256"]))
        return assemble(args, scope, frozen, held, job, manifest, source, supplement=True)
    require(fold in BATCHES, "No original job for this fold")
    previous = pinned(folder / "previous-request.json", manifest["previous_request_sha256"])
    require(previous["fold"] == fold and previous["cutoff"] == 10, "Wrong previous request")
    prior = pinned(folder / "previous-job.json", previous["execution_job_sha256"])
    for row in change["changes"]:
        item = prior["support_assets"].get(row["key"])
        if item is not None:
            require(item["mask_sha256"] == row["old_mask_sha256"]
                    and item["image_sha256"] == row["image_sha256"], "Wrong previous support")
    roster = pinned(folder / "roster.json", manifest["roster_sha256"]) if fold == 1 else None
    job = build_job(scope, frozen, held, prior, roster)
    source = dict(previous_request_sha256=manifest["previous_request_sha256"])
    if fold == 1:
        source.update(roster_sha256=manifest["roster_sha256"],
                      source_index_sha256=pin(roster["source_review_sha256"]))
    elif fold == 3:
        source.update(source_index_sha256=pin(previous["source_index_sha256"]))
    return assemble(args, scope, frozen, held, job, manifest, source)


def assemble(args, scope, frozen, held, job, manifest, source, *, supplement=False):
    fold = scope.fold
    inner = [INNER[fold - 1]] if supplement or fold in (1, 3) else []
    split = frozen["folds"][fold - 1]
    split["support"] = [k for k in split["support"] if _tree(k.split("__")[1]) not in inner]
    revision = _commit(ROOT)
    deps = dict(execution_revision=revision, inputs_sha256=args.inputs[1], **source,
                support_change_sha256=manifest["change_sha256"],
                policy_sha256=sorted(p for _, p in args.policy),
                weights_sha256=WEIGHT_SHA256, dinov3_source_sha256=DINOV3_SHA,
                insid3_source_sha256=INSID3_SHA,
                requirements={p: sha256((ROOT / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                              for p in ("requirements.txt", "src/vision/requirements-insid3.txt")})
    cfg = config(dict(frozen_sha256=scope.frozen_sha256, groups_sha256=scope.groups_sha256,
                      allowlist_sha256=scope.digest), revision)
    cfg.update(fold=fold, cutoff=10, held=held, inner_trees=inner, seed=17,
               purpose="support_refresh_review_only", weights_sha256=WEIGHT_SHA256,
               support_policy="ordered_other_fruit_no_held_inner_or_future",
               job_sha256=config_digest(job), dependencies_sha256=config_digest(deps))
    count, cfg_pin = len(job["frames"]), config_digest(cfg)
    mode = "inner" if inner else "outer"
    output = (f"local/runs/A2/refresh/f{fold}-w10-inner/{cfg_pin}/review" if inner
              else f"local/runs/A2/folds/f{fold}-w10/{cfg_pin}")
    req = dict(schema="A-W10-support-refresh-request-v1", entrypoint="src.vision.a2_support_refresh",
               purpose=cfg["purpose"], fold=fold, cutoff=10, held=held, inner_trees=inner,
               frames=count, cpu_readback_frames=count, role=mode,
               slot_minutes=(SUPPLEMENT if supplement else BATCHES)[fold][-1],
               support_references=sum(len(r["support"]) for r in job["frames"]),
               scope_sha256=scope.digest, frozen_sha256=scope.frozen_sha256,
               actual_execution_revision=revision, actual_config_sha256=cfg_pin,
               dependencies_sha256=cfg["dependencies_sha256"], job_sha256=cfg["job_sha256"],
               output=output,
               min_free_bytes=RESERVE + count * (FRAME + 2**20),
               output_status="review", requires_new_segmentation=True, requires_fresh_features=True,
               approved=False, issued=False, extraction_allowed=False,
               **{k + "_allowed": False for k in DENY})
    if supplement:
        req.update(supplement_sha256=source["supplement_sha256"],
                   output=f"local/runs/A2/refresh/f{fold}-w10-inner-supplement/{cfg_pin}/review")
    return dict(request=req, config=cfg, dependencies=deps, job=job), frozen


def authorize(grant, request):
    expected = dict(request, schema="B-W10-support-refresh-grant-v1",
                    request_sha256=config_digest(request), issued=True, approved=True,
                    extraction_allowed=True, support_version_accepted=True)
    require(canonical(grant) == canonical(expected), "New grant bound to this request required")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    add_policy_args(cli)
    cli.add_argument("--fold", type=int, choices=sorted(BATCHES.keys() | SUPPLEMENT.keys()), required=True)
    cli.add_argument("--inputs", nargs=2, required=True, metavar=("FOLDER", "MANIFEST_SHA256"))
    cli.add_argument("--approval", nargs=2)
    cli.add_argument("--slot-end", type=int)
    cli.add_argument("--quota-bytes", type=int)
    cli.add_argument("--data", type=Path, default=ROOT.parent / "data")
    cli.add_argument("--deps", type=Path, default=ROOT / "local/a1-deps")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", type=Path)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--readback", action="store_true")
    args = cli.parse_args(argv)
    docs, frozen = documents(ROOT, args)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for name, doc in docs.items():
            (args.export / (name + ".json")).write_bytes(canonical(doc))
        return
    require(args.approval, "Need separate grant and digest")
    authorize(pinned(*args.approval), docs["request"])
    from .a2_inner_run import run
    run(ROOT, args, docs, docs["job"], frozen)


if __name__ == "__main__":
    main()
