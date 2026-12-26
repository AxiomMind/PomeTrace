"""First-fold H38 inner development only. No outer inference or scoring."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from .d2 import (A2Fold, WeatherHistory, Windows, digest, key_digest, persistence,
                 plan_folds, predict, save_json, save_probs, train, training_labels, unique)
from .d2_a2 import tree, verified
from .protocol import history_keys


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def split_inner(rows, windows, inner):
    keys = [(r["fruit_id"], int(r["origin"][-2:])) for r in rows]
    require(len(set(keys)) == len(keys) and sorted(keys) == sorted(map(tuple, windows)),
            "Window scope mismatch")
    fit, valid = [], []
    for row in rows:
        t = tree(row["fruit_id"])
        require(t == row["tree"] and t not in (7, 3), "Outer tree contamination")
        (valid if t == inner else fit).append(row)
    require(fit and valid, "Empty inner partition")
    return fit, valid


def residual_paths(rows):
    names = sorted(r["origin"] + "/" + w + "__" + f + ".npz"
                   for r in rows for f, w in history_keys(r))
    require(len(names) == len(set(names)) == 3 * len(rows), "Duplicate residual path")
    return names


def qc_report(rows, bank, plan):
    paths = residual_paths(rows)
    pin = hashlib.sha256(json.dumps(paths, separators=(",", ":")).encode()).hexdigest()
    require(pin == plan["residual_paths_sha256"], "Unexpected residual path digest")
    counts = []
    for t, o in sorted({(r["tree"], int(r["origin"][-2:])) for r in rows}):
        members = [k for k in bank if tree(k[0]) not in (9, t)
                   and int(k[1][-2:]) <= o - 2]
        require(members, "Empty normal bank group")
        counts.append(len(members))
    return dict(normal_candidates=len(bank), groups=len(counts), memberships=sum(counts),
                min_group=min(counts), residuals=len(paths), residual_paths_sha256=pin)


def visual_scope(fit, valid, bank, plan):
    """Exclude suspect visual inputs without discarding adjudicated targets."""
    held = set(map(tuple, plan["held"]))
    extra = set(map(tuple, plan.get("additional_hold", [])))
    require(len(extra) == len(plan.get("additional_hold", []))
            and len(extra) in (0, 2) and len(held - extra) == 9
            and extra <= held <= bank and all(tree(f) != 9 for f, _ in extra),
            "Unexpected visual hold")
    old = {k for r in fit + valid for k in history_keys(r)} | bank
    fit, valid = ([r for r in rows if not held.intersection(history_keys(r))]
                  for rows in (fit, valid))
    bank = bank - held
    history = {k for r in fit + valid for k in history_keys(r)}
    required = history | bank
    windows = [(r["fruit_id"], int(r["origin"][-2:])) for r in fit + valid]
    active = {(tree(f), o) for f, o in windows}
    for name, values in dict(windows=windows, history=history, required=required,
                             normal=bank, unused=old-required-held, held=held).items():
        require(sorted(values) == sorted(map(tuple, plan[name])), "Mismatch: " + name)
    expected = (204, 70, 368, 106, 390, 51) if extra else (205, 70, 369, 108, 392, 51)
    require((len(fit), len(valid), len(history), len(bank), len(required), len(active))
            == expected, "Unexpected visual partition")
    if extra:
        for field, value in dict(fold=1, cutoff=10, seed=29, train_windows=204, validation_windows=70,
                                 development_windows=274, residual_references=822, history_count=368,
                                 history_or_bank_count=390, normal_candidates=106, active_bank_groups=51,
                                 train_side_frames=300, validation_side_frames=90).items():
            require(type(plan.get(field)) is int and plan[field] == value, "Wrong plan field: " + field)
    return fit, valid, history, bank


def prepare(receipt, pin, qc=None):
    with ZipFile(BytesIO(verified(receipt, pin))) as archive, TemporaryDirectory(dir=receipt.parent) as tmp:
        grant = json.loads(archive.read("F1-label-grant.json"), object_pairs_hook=unique)
        scope = json.loads(archive.read("F1-B2-scope.json"), object_pairs_hook=unique)
        version = grant["version"]
        require(version == "train-PT2-H38-F1-v1", "Unexpected receipt version")
        data = Path(tmp) / version
        data.mkdir()
        for name in ("manifest.json", "original.json", "candidate.json", "train.jsonl"):
            (data/name).write_bytes(archive.read(version + "/" + name))
        meta = json.loads((data/"manifest.json").read_bytes(), object_pairs_hook=unique)
        require(meta["label_grant_sha256"] == hashlib.sha256(archive.read("F1-label-grant.json")).hexdigest()
                and grant["training_allowed"] is True and grant["allowed_folds"] == [1]
                and grant["inner_validation_trees"] == scope["inner_validation"] == [9]
                and grant["held_trees"] == scope["held_trees"] == [7, 3]
                and grant["scope_sha256"] == scope["scope_sha256"]
                and all(grant[k] == meta[k] for k in ("train_sha256", "training_fruits",
                                                       "training_keys_sha256", "policies")),
                "Grant mismatch")
        labels = training_labels(data)
        rows, _ = plan_folds([1], data)[0][1]
    fit, valid = split_inner(rows, scope["windows"], 9)
    frames = {k for r in rows for k in history_keys(r)}
    require(frames == set(map(tuple, scope["history"])), "History mismatch")
    bank = set(map(tuple, scope["normal_candidates"]))
    groups = {(g["origin"], g["exclude"]) for g in scope["groups"]}
    require(scope["normal_seed"] == 29 and len(scope["groups"]) == len(groups)
            and groups == {(o, t) for o in range(3, 10) for t in range(1, 11) if t not in (7, 3)},
            "Unexpected bank plan")
    for group in scope["groups"]:
        keys = sorted(k for k in bank if tree(k[0]) not in (9, group["exclude"])
                      and int(k[1][-2:]) <= group["origin"] - 2)
        require(len(keys) == group["count"] and key_digest(keys) == group["members_sha256"],
                "Bank group mismatch")
    if qc is not None:
        fit, valid, frames, bank = visual_scope(fit, valid, bank, qc)
        if qc.get("additional_hold"):
            require(pin == qc["labels_receipt_sha256"], "QC11 label receipt mismatch")
            print(json.dumps(qc_report(fit + valid, bank, qc), sort_keys=True))
    fit_fruits = {r["fruit_id"] for r in fit}
    labels = tuple({k: v for k, v in part.items() if k[0] in fit_fruits} for part in labels)
    weather = WeatherHistory()
    scale = weather.fit(fit, held_fold=1)
    wx, wy = [weather.batch(part, scale=scale, held_fold=1)[0] for part in (fit, valid)]
    print("fit/validation:", len(fit), len(valid), "weather:", wx.shape, wy.shape,
          "history/bank-only:", len(frames), len(bank - frames))
    return fit, valid, labels, wx, wy, frames | bank, version


def run_models(parts, source, out, device, lock, resume=False):
    fit, valid, labels, wx, wy, _, version = parts
    pins = {}
    for variant in ("last", "history", "defects", "full"):
        args = (1, 17, variant, source, version)
        training = Windows(fit, wx, *args, labels=labels)
        validation = Windows(valid, wy, *args)
        model = train(training, out/variant, device, epochs=2, batch_size=16,
                      lr=.001, lock=lock, resume=resume)
        probs, current = predict(model, validation, 16, device)
        name = "persistence" if variant == "last" else variant
        path = out/(name + ".npz")
        save_probs(path, valid, persistence(current) if variant == "last" else probs)
        pins[path.name] = digest(path)
        del model
    save_json(out/"inner_predictions.json", pins)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("sha256")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--fit", action="store_true")
    action.add_argument("--check-release", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--release-sha256")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--qc-plan", type=Path, help="QC9 or QC11 visual scope; fitting requires separate approval")
    args = cli.parse_args()
    if args.resume and not args.fit:
        cli.error("Use --resume with --fit")
    raw = args.qc_plan.read_bytes() if args.qc_plan else None
    qc = json.loads(raw, object_pairs_hook=unique) if raw is not None else None
    if (args.fit or args.check_release) and (not isinstance(qc, dict) or not qc.get("additional_hold")):
        cli.error("Only QC11 may be submitted for separately authorized fitting")
    parts = prepare(args.receipt, args.sha256, qc)
    if not (args.fit or args.check_release):
        return
    if not args.release_sha256 or (args.fit and not args.output):
        cli.error("Fit requires approved release digest and new output directory")
    root = args.receipt.parent
    release = json.loads(verified(root/"inner_release.json", args.release_sha256),
                         object_pairs_hook=unique)
    require(isinstance(qc, dict) and release.get("qc_plan_sha256") == hashlib.sha256(raw).hexdigest()
            and release["receipt_sha256"] == args.sha256 and release["inner_training_allowed"] is True
            and type(release["fold"]) is int and release["b2_sha256"]
            and release["validation_allowed"] is True and release["normal_seed"] == 29
            and release["inner_trees"] == [9] and release["fold"] == 1,
            "Missing approved inner release")
    source = A2Fold(root/"fold_1", 1, release["index_sha256"], for_training=True,
                    b2_sha=release["b2_sha256"], inner_tree=9,
                    additional_holds=qc.get("additional_hold", []))
    if qc.get("additional_hold"):
        require(release["receipt_sha256"] == qc["labels_receipt_sha256"]
                and source.bank_keys == set(map(tuple, qc["normal"]))
                and digest(root/"fold_1"/"job.json") == qc["refresh_job_sha256"]
                and digest(root/"fold_1"/"F1-dev.grant.json") == qc["refresh_grant_sha256"]
                and source.refresh and source.meta["config_sha256"] == qc["refresh_config_sha256"]
                and isinstance(source.source_pin, str) and len(source.source_pin) == 64
                and source.source_pin == qc["refresh_source_sha256"],
                "QC11 requires the matching refreshed release")
    require(set(source.files) == {f"{w}__{fid}" for fid, w in parts[5]}, "Wrong A2 scope")
    expected = residual_paths(parts[0] + parts[1])
    require(len(expected) == 822 and sorted(source.b2) == expected, "Wrong B2 scope")
    if args.check_release:
        for r in parts[0] + parts[1]:
            for f, w in history_keys(r):
                source.frame(r["origin"], f, w, True)
        for f, w in parts[5] - set(map(tuple, qc["history"])):
            source.frame(w, f, w, False)
        print("Release verified, no training started")
        return
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 GPU required")
    cfg = dict(release=release, seed=17, epochs=2, batch=16, lr=.001, scoring_allowed=False,
               code={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
               weather=digest(Path(__file__).resolve().parents[2]/"local/weather_all.jsonl"))
    config = args.output/"inner_config.json"
    if args.resume:
        require(not (args.output/"inner_predictions.json").exists(), "Already frozen")
        require(json.loads(config.read_bytes()) == cfg, "Changed inner experiment")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        save_json(config, cfg)
    run_models(parts, source, args.output, torch.device("cuda"), digest(config), args.resume)


if __name__ == "__main__":
    main()
