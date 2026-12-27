"""Private single-fold fit or held prediction with separate, pinned authorizations."""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .a1 import ROOT
from .a2_allowlist import add_policy_args, load_scope
from .a2_cache import config_digest
from .a2_fold_release import check_npz, digest, document, keyed, read
from .a2_inner import canonical
from .a2_inner_plan import INNER
from .a2_labels import prepare
from .a2_plan import _tree, _week
from .a2_sources import WEIGHT_SHA256, check_evidence, pin, require
from .a2_train import SEEDS, fit_head, predict_head


def permission(grant, action):
    fit = action == "fit"
    require(action in ("fit", "predict") and grant["schema"] == "a2-stage-v1"
            and grant["purpose"] == ("stage_training" if fit else "stage_oof_prediction")
            and grant["approved"] is True and grant["synthetic"] is False
            and grant["training_allowed"] is fit and grant["prediction_allowed"] is (not fit)
            and grant["scoring_allowed"] is False, "Separate stage authorization required")
    for k, cap in (("fold", 5), ("cutoff", 10)):
        require(type(grant[k]) is int and 1 <= grant[k] <= cap, "Invalid context")
    require(type(grant["seed"]) is int and grant["seed"] in SEEDS
            and grant["method"] in ("A2-1", "A2-2", "A2-3", "A2-4")
            and type(grant["batch_size"]) is int and grant["batch_size"] > 0, "Invalid model")
    if fit:
        require(type(grant["epochs"]) is int and grant["epochs"] > 0
                and type(grant["lr"]) in (int, float) and math.isfinite(grant["lr"])
                and grant["lr"] > 0, "Invalid training settings")
    for k in ("index_sha256", "scope_sha256", "keys_sha256",
              "labels_sha256" if fit else "model_sha256"):
        pin(grant[k])


def qc11_history(index, folder, request):
    """QC11's training-side flag includes bank-only sources. Return only fit history."""
    require(folder is not None and request is not None, "Need the published grant and QC11 request")
    grant = document(folder/"publication.grant.json", index["provenance"]["train"]["grant_sha256"])
    req = document(request, grant["request_sha256"])
    windows = req["ordered_windows"]
    require(grant["release"] == index["version"] == req["proposed_version"]
            and index["inner_trees"] == grant["inner_trees"] == [9]
            and index["fold"] == grant["fold"] == 1 and index["cutoff"] == grant["cutoff"] == 10
            and grant["approved"] is grant["issued"] is grant["publication_allowed"] is True
            and grant["training_allowed"] is True and grant["scoring_allowed"] is False
            and digest(canonical(windows)) == grant["window_keys_sha256"] == req["window_keys_sha256"]
            and len(windows) == len(set(map(tuple, windows))) == 274
            and all(type(t) is int and 3 <= t <= 10 and _tree(f) not in (3, 7) for f, t in windows),
            "QC11 history binding mismatch")
    train = [(f, t) for f, t in windows if _tree(f) != 9]
    history = {(f, f"week_{w:02d}") for f, t in train for w in range(t-2, t+1)}
    rows = keyed(index["entries"])
    requested = keyed(req["rows"])
    require(len(train) == 204 and len(history) == 278 and len(rows) == 390
            and requested.keys() == rows.keys()
            and history == {k for k, r in requested.items() if r["history"] and r["requested_use"] == "fit"}
            and all(r["sha256"] == requested[k]["source_feature_sha256"] for k, r in rows.items()),
            "QC11 fit must use only the approved training windows")
    return history


def h38_history(index, folder):
    """Check source eligibility only. A separate pinned stage grant is mandatory for fitting."""
    require(folder is not None, "Missing H38 publication directory")
    pub = document(folder/"publication.grant.json", index["provenance"]["train"]["grant_sha256"])
    fold = index["fold"]
    require(pub["schema"] == "a2-fold-grant-v1" and pub["purpose"] == "supervised_training"
            and pub["release"] == index["version"] and pub["role"] == "train"
            and pub["fold"] == fold and pub["cutoff"] == index["cutoff"] == 10
            and pub["scope_sha256"] == index["allowlist_sha256"]
            and pub["config_sha256"] == index["config_sha256"]
            and pub["inner_trees"] == index["inner_trees"] == [INNER[fold-1]]
            and pub["approved"] is pub["issued"] is pub["publication_allowed"] is True
            and pub["training_allowed"] is pub["time_verified"] is pub["quality_accepted"] is True
            and pub["synthetic"] is pub["scoring_allowed"] is False, "H38 publication mismatch")
    configs = pub["source_index_sha256"]
    for cfg, source in configs.items():
        pin(cfg)
        pin(source)
    entries = keyed(index["entries"])
    included = {k: r for k, r in keyed(pub["rows"]).items() if r["include"] is True}
    require(entries.keys() == included.keys(), "H38 publication keys changed")
    history = set()
    for k, e in entries.items():
        fields = ("allowed_use", "model_fit_allowed", "history", "training_allowed",
                  "validation_allowed", "normal_bank_allowed", "source_role", "role",
                  "config_sha256", "sha256", "mask_sha256", "evidence_sha256")
        require(all(canonical(e[x]) == canonical(included[k][x]) for x in fields)
                and e["role"] == "train" and e["config_sha256"] in configs, "H38 source mismatch")
        if _tree(k[0]) in index["inner_trees"]:
            require(e["allowed_use"] == "validation_only" and e["source_role"] == "inner_val"
                    and e["validation_allowed"] is True and e["training_allowed"] is False
                    and e["model_fit_allowed"] is e["normal_bank_allowed"] is False,
                    "H38 validation leak")
            continue
        require(e["source_role"] == "inner_train" and e["validation_allowed"] is False,
                "Wrong H38 training role")
        if e["allowed_use"] == "normal_bank_only":
            require(e["normal_bank_allowed"] is True and e["model_fit_allowed"] is e["history"] is False,
                    "H38 bank-only leak")
            continue
        require(e["allowed_use"] == "fit_history" and e["history"] is e["model_fit_allowed"] is True
                and e["training_allowed"] is True, "Not a fit history frame")
        history.add(k)
    return history


def select(index, scope, grant, fit, *, folder=None, request=None):
    role = "train" if fit else "eval"
    fold, cutoff = scope.fold, scope.cutoff
    cfg = index["config"]
    scope.check_config(fold, cutoff, index["groups_sha256"], cfg)
    require(index["purpose"] == "d2_visual_source" and index["synthetic"] is False
            and index["schema"] == 1 and index.get("status", "ready") == "ready"
            and index.get("publication_allowed", True) is True
            and index["fold"] == fold and index["cutoff"] == cutoff
            and index["weights_sha256"] == WEIGHT_SHA256
            and index["allowlist_sha256"] == grant["scope_sha256"] == scope.digest
            and index["frozen_sha256"] == scope.frozen_sha256
            and index["config_sha256"] == config_digest(cfg)
            and index["scoring_allowed"] is False and index.get("time_verified", True) is True
            and index.get("quality_accepted", True) is True
            and (not fit or index["training_allowed"] is True), "Not an approved release")
    inner = index.get("inner_trees", [])
    require(inner in ([], [INNER[fold-1]]) and (fit or not inner), "Wrong validation split")
    history = None
    if fit and index.get("version") == "release-f1-w10-qc11-v1":
        history = qc11_history(index, folder, request)
    elif fit and ("-h38-" in index.get("version", "") or
                  any("model_fit_allowed" in e for e in index["entries"])):
        history = h38_history(index, folder)
    rows = []
    for (fruit, week), e in keyed(index["entries"]).items():
        if e["role"] != role or (not fit and _week(week) != cutoff):
            continue
        if fit and _tree(fruit) in inner:
            require(e["training_allowed"] is False, "Validation tree exposed to training")
            continue
        if history is not None and (fruit, week) not in history:
            require(e["normal_bank_allowed"] is True, "Unaccounted source outside fit history")
            continue
        require((fruit, week) in (scope.permitted if fit else scope.held_candidates)
                and _week(week) <= cutoff and e["status"] == "ready" and e["is_pilot"] is False
                and e["training_allowed"] is fit and e.get("synthetic", False) is False
                and e.get("time_verified", True) is True and e.get("quality_accepted", True) is True
                and e.get("scoring_allowed", False) is False
                and e.get("fold", fold) == fold and e.get("cutoff", cutoff) == cutoff
                and e["path"] == week+"__"+fruit+".npz"
                and (fit or (e["evaluation_allowed"] is True and e["normal_bank_allowed"] is False
                             and e.get("support_allowed", False) is False)), "Forbidden frame")
        refs = [(s["fruit_id"], s["week"]) for s in e["support"]]
        expected = {(f, w) for f, w in scope.support if f != fruit and w <= week and _tree(f) not in inner}
        require(expected and set(refs) == expected and len(refs) == len(expected), "Support leak")
        check_evidence(e, e["evidence_sha256"])
        require(e["mask_sha256"] == e["evidence"]["mask_sha256"], "Mask evidence mismatch")
        if e["evidence"]["revised"]:
            require(e["revision_chain_sha256"] == e["evidence"]["inputs"]["revision"]["basis_sha256"],
                    "Unverified revision")
        rows.append(e)
    require(rows and (history is None or keyed(rows).keys() == history), "Incomplete fit history")
    return rows


def load_frame(folder, entry, fold, cfg, cutoff):
    """Validate the NPZ, then return only valid patches and the CLS vector."""
    import torch
    raw = read(folder/entry["path"], entry["sha256"])
    check_npz(raw, entry, fold, cfg, cutoff=cutoff)
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        views, cells = np.nonzero(z["valid"])
        return dict(patches=torch.from_numpy(z["patches"][views, cells]),
                    valid=torch.ones(len(views), dtype=torch.bool),
                    view_id=torch.from_numpy(views.astype(np.int64, copy=False)),
                    global_cls=torch.from_numpy(z["global_cls"]))


def reader(folder, index, entries):
    """Read only the selected key and validate its per-frame configuration."""
    records = keyed(entries)
    allowed = {index["config_sha256"]}
    if any("model_fit_allowed" in e for e in entries):
        # select() already matched the per-frame configuration to the signed source registry.
        published = keyed(index["entries"])
        require(all(published.get(k) == e and e["model_fit_allowed"] is True
                    and e["allowed_use"] == "fit_history" and _tree(k[0]) not in index["inner_trees"]
                    for k, e in records.items()),
                "Unbound H38 training frame")
        allowed.update(e["config_sha256"] for e in records.values())
    if "source_config" in index:
        require(index["source_config_sha256"] == config_digest(index["source_config"]),
                "Parent configuration mismatch")
        allowed.add(index["source_config_sha256"])

    def load(row):
        e = records[row["fruit_id"], row["week"]]
        cfg = e.get("config_sha256", index["config_sha256"])
        require(cfg in allowed and e["role"] == row["role"], "Wrong frame provenance")
        return load_frame(folder, e, index["fold"], cfg, index["cutoff"])
    return load


def run(args):
    import torch
    from .a2_models import A2Model

    g = document(*args.approval)
    permission(g, args.action)
    fit = args.action == "fit"
    require((args.labels is not None) == fit and (args.model is not None) != fit,
            "Provide labels only for fit, model only for prediction")
    target = args.out.absolute()
    parent = (ROOT/"local").absolute()
    require(target.resolve() == target and target.is_relative_to(parent)
            and not target.exists() and not target.is_symlink(), "Use a new private directory")
    ctx = {k: g[k] for k in ("fold", "cutoff", "method", "seed", "scope_sha256")}
    scope = load_scope(getattr(args, "scope_root", ROOT), args.policy, fold=g["fold"], cutoff=g["cutoff"])
    index = document(args.index, g["index_sha256"])
    entries = select(index, scope, g, fit, folder=args.index.parent,
                     request=getattr(args, "qc11_request", None))
    if fit:
        rows = [r for r in prepare(args.labels, g["labels_sha256"], scope, entries) if r["stage"] >= 0]
    else:
        rows = [dict(e, stage=-1) for e in entries]
    keys = sorted([[r["fruit_id"], r["week"]] for r in rows])
    require(digest(canonical(keys)) == g["keys_sha256"], "Effective sample set mismatch")
    record = dict(ctx, purpose=g["purpose"], count=len(keys), approval_sha256=args.approval[1],
                  keys_sha256=g["keys_sha256"], index_sha256=g["index_sha256"],
                  synthetic=False, scoring_allowed=False)
    opts = dict(method=g["method"], seed=g["seed"], device=args.device, batch_size=g["batch_size"],
                load_features=reader(args.index.parent, index, entries))
    if args.check:
        return dict(record, preflight_only=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp)/"run"
        stage.mkdir()
        if fit:
            model = fit_head(rows, **opts, epochs=g["epochs"], lr=g["lr"])
            file = stage/"model.pt"
            torch.save(dict(context=ctx, state=model.state_dict(), provenance=record), file)
        else:
            payload = read(args.model, g["model_sha256"])
            saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            require(canonical(saved["context"]) == canonical(ctx)
                    and saved["provenance"]["purpose"] == "stage_training"
                    and saved["provenance"]["synthetic"] is False, "Unrelated checkpoint")
            model = A2Model(g["method"]).to(args.device)
            model.load_state_dict(saved["state"], strict=True)
            pred = predict_head(model, rows, **opts, fold=scope.fold, cutoff=scope.cutoff)
            file = stage/"oof.json"
            file.write_bytes(canonical([dict(r, role="eval", synthetic=False) for r in pred]))
        record.update(output=file.name, sha256=digest(file.read_bytes()))
        (stage/"receipt.json").write_bytes(canonical(record))
        require(not target.exists() and not target.is_symlink(), "Run already exists")
        stage.rename(target)
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("fit", "predict"))
    cli.add_argument("--approval", required=True, nargs=2)
    add_policy_args(cli)
    cli.add_argument("--scope-root", type=Path, default=ROOT,
                     help="Isolated protocol and frozen support checkout matching the release")
    cli.add_argument("--qc11-request", type=Path, help="Original QC11 request bound to publication.grant.json")
    for field in ("index", "labels", "model", "out"):
        cli.add_argument("--"+field, type=Path, required=field in ("index", "out"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--check", action="store_true")
    print(json.dumps(run(cli.parse_args())))
