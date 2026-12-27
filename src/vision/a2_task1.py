"""Same-week task-one predictions from approved sources. Never fit, score or open a forecast cache."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .a1 import ROOT
from .a2_allowlist import _unique
from .a2_fold_release import digest, document, read
from .a2_inner import canonical
from .a2_plan import _tree, _week
from .a2_sources import WEIGHT_SHA256, check_evidence, pin, require
from .a2_supervised import load_frame
from .a2_train import SEEDS, predict_head


def private_path(root, name):
    path = root / name
    require(not Path(name).is_absolute() and path.resolve() == path and path.is_relative_to(root),
            "Redirected task-one input")
    return path


def batches(entries, expected, groups):
    """Preserve tree isolation even for late weeks. No role conversion from W10."""
    seen = set()
    result = defaultdict(list)
    for e in entries:
        f, w = e["fruit_id"], e["week"]
        tree, t = _tree(f), _week(w)
        fold = e.get("fold")
        require((w, f) in expected and (w, f) not in seen and type(fold) is int and 1 <= fold <= 5
                and tree in groups[fold-1] and type(e["cutoff"]) is int and e["cutoff"] == t
                and e["path"] == w + "__" + f + ".npz"
                and e["role"] == "task1" and e["status"] == "ready" and e["synthetic"] is False
                and e["delivery_allowed"] is True and e["time_verified"] is True
                and e["quality_accepted"] is True and e["weights_sha256"] == WEIGHT_SHA256
                and e["training_allowed"] is e["scoring_allowed"] is False
                and type(e["is_pilot"]) is bool, "Invalid task-one source")
        refs = [(r["fruit_id"], r["week"]) for r in e["support"]]
        require(refs and len(set(refs)) == len(refs) and all(
            _tree(fid) not in groups[fold-1] and fid != f and _week(week) <= min(10, t)
            for fid, week in refs), "Held, duplicate or future support")
        check_evidence(e, e["evidence_sha256"])
        if e["evidence"]["revised"]:
            require(e["revision_chain_sha256"] == e["evidence"]["inputs"]["revision"]["basis_sha256"],
                    "Unbound mask revision")
        pin(e["config_sha256"])
        seen.add((w, f))
        result[fold, t].append(e)
    require(seen == expected and seen, "Incomplete task-one coverage")
    return result


def delivery_keys(raw, cutoff):
    """Use protocol keys only. A W10 grant never admits any later feature or checkpoint."""
    require(type(cutoff) is int and cutoff in (10, 14), "Unsupported delivery cutoff")
    keys = set()
    for line in raw.splitlines():
        row = json.loads(line, object_pairs_hook=_unique)
        if _week(row["week"]) <= cutoff:
            key = row["week"], row["fruit_id"]
            require(key not in keys, "Duplicate delivery key")
            keys.add(key)
    require(len(keys) == {10: 1939, 14: 2656}[cutoff], "Changed delivery roster")
    return keys


def run(approval, sha256, index, out, device, check=False):
    grant = document(approval, sha256)
    require(grant["purpose"] == "task1_stage_prediction" and grant["approved"] is True
            and grant["prediction_allowed"] is grant["delivery_allowed"] is True
            and grant["synthetic"] is grant["training_allowed"] is grant["scoring_allowed"] is False
            and grant["method"] in ("A2-1", "A2-2", "A2-3", "A2-4")
            and type(grant["seed"]) is int and grant["seed"] in SEEDS
            and type(grant["batch_size"]) is int and grant["batch_size"] > 0, "No task-one permission")
    protocol = ROOT/"protocol"
    groups = document(protocol/"folds.json", grant["folds.json"])
    require(len(groups) == 5 and all(len(g) == 2 for g in groups)
            and sorted(sum(groups, [])) == list(range(1, 11)), "Wrong tree protocol")
    raw = read(protocol/"labels_template.jsonl", grant["labels_template.jsonl"])
    cutoff = grant["cutoff"]
    expected = delivery_keys(raw, cutoff)
    doc = document(index, grant["index_sha256"])
    require(doc["purpose"] == "task1_stage_prediction" and doc["status"] == "ready"
            and doc["synthetic"] is False and doc.get("cutoff", cutoff) == cutoff,
            "Need dedicated task-one index for the approved weeks")
    parts = batches(doc["entries"], expected, groups)
    models = doc["models"]
    require(set(models) == {f"{fold}/{week}" for fold, week in parts}, "Wrong checkpoint coverage")
    base = index.absolute().parent
    for key, source in models.items():
        pin(source["sha256"])
        private_path(base, source["path"])
    for e in doc["entries"]:
        private_path(base, e["folder"])
    if check:
        return {"metadata_only": True, "rows": len(expected), "groups": len(parts), "cutoff": cutoff}
    out = out.absolute()
    require(out.resolve() == out and out.is_relative_to(ROOT/"local") and not out.exists()
            and not out.is_symlink(), "Need new private destination")
    import torch
    from .a2_models import A2Model

    def load(e):
        return load_frame(private_path(base, e["folder"]), e, e["fold"], e["config_sha256"], e["cutoff"])

    predictions = []
    for (fold, week), rows in sorted(parts.items()):
        source = models[f"{fold}/{week}"]
        payload = read(private_path(base, source["path"]), source["sha256"])
        saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
        ctx, provenance = saved["context"], saved["provenance"]
        require(all(ctx[k] == provenance[k] for k in ("method", "seed", "scope_sha256", "fold", "cutoff"))
                and provenance["purpose"] == "stage_training" and provenance["synthetic"] is False
                and ctx["fold"] == fold and type(ctx["cutoff"]) is int and 1 <= ctx["cutoff"] <= min(week, 10)
                and ctx["method"] == grant["method"] and ctx["seed"] == grant["seed"]
                and ctx["scope_sha256"] == pin(source["training_scope_sha256"]),
                "Different fold, future training or incompatible checkpoint")
        model = A2Model(ctx["method"]).to(device)
        model.load_state_dict(saved["state"], strict=True)
        pred = predict_head(model, [dict(e, stage=-1) for e in rows], method=ctx["method"],
                            seed=ctx["seed"], fold=fold, cutoff=week, batch_size=grant["batch_size"],
                            device=device, load_features=load)
        for r in pred:
            r.pop("stage")
            predictions.append(dict(r, role="task1", input_max_week=week, synthetic=False,
                                    time_verified=True, status="ready", delivery_allowed=True,
                                    model_sha256=source["sha256"]))
    require(len(predictions) == len(expected), "Incomplete predictions")
    data = canonical(sorted(predictions, key=lambda r: (r["week"], r["fruit_id"])))
    receipt = dict(rows=len(predictions), cutoff=cutoff, approval_sha256=sha256, index_sha256=grant["index_sha256"],
                   a2_sha256=digest(data), scoring_allowed=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"task1"
        stage.mkdir()
        (stage/"a2.json").write_bytes(data)
        (stage/"receipt.json").write_bytes(canonical(receipt))
        require(not out.exists() and not out.is_symlink(), "Existing output")
        stage.rename(out)
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--approval", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--index", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    print(json.dumps(run(**vars(cli.parse_args()))))
