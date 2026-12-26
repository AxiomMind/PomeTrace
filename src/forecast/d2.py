"""D2 experiments. Fit without opening outer truth. Score frozen predictions separately."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from src.weather.history import WeatherHistory
from .d2_scope import plan_folds, key_digest, unique, _approved_keys
from .d2_a2 import A2Fold
from .d2_data import Windows, fixtures, read_labels
from .d2_train import VARIANTS, atomic_save, predict, save_json, train
from .evaluation import fit_week_only, persistence, score_horizons, week_only
from .protocol import ROOT, target_matrix

BASE = ROOT / "local/d2"
SEEDS = (17, 29, 43)
ALL = ("persistence", "week_only") + VARIANTS
CORE = ("persistence", "history", "defects", "full")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config(args, data):
    inputs = [ROOT / "local/weather_all.jsonl", ROOT / "protocol/folds.json"]
    inputs += [ROOT / "protocol" / f"{name}.jsonl" for name in
               ("train_joint", "test_joint", "labels_template", "targets_11_14")]
    inputs += sorted(Path(__file__).parent.glob("*.py")) + [ROOT / "src/weather/history.py"]
    if data:
        inputs += [data / "train.jsonl", data / "manifest.json", data/"original.json", data/"candidate.json"]
    return dict(mode=args.mode, version=args.version, device=args.device, epochs=args.epochs,
                suite="core" if getattr(args, "core", False) else "standard",
                batch=args.batch, lr=args.lr, folds=args.folds, seeds=args.seeds,
                variants=args.variants, limit=args.limit, torch=str(torch.__version__),
                hashes={str(p.relative_to(ROOT).as_posix()):digest(p) for p in inputs})


def save_probs(path, rows, prob):
    if (prob.shape != (len(rows), 4, 3) or not np.isfinite(prob).all()
            or (prob < 0).any() or not np.allclose(prob.sum(axis=-1), 1, atol=1e-5)):
        raise ValueError("Invalid four-horizon probabilities")
    atomic_save(path, lambda f: np.savez_compressed(
        f, fruit_id=[r["fruit_id"] for r in rows], origin=[r["origin"] for r in rows], prob=prob))


def window_digests(splits):
    return {str(fold): {role: key_digest((r["fruit_id"], r["origin"]) for r in rows)
                        for role, rows in zip(("fit", "held"), pair)}
            for fold, pair in splits.items()}


def training_labels(data):
    _, keys = _approved_keys(data)
    meta = json.loads((data / "manifest.json").read_bytes(), object_pairs_hook=unique)
    path = data / "train.jsonl"
    if digest(path) != meta.get("train_sha256"):
        raise ValueError("Training file digest mismatch")
    labels = read_labels(path, purpose="training_allowed")
    if labels[0].keys() != keys:
        raise ValueError("Training labels differ from approved supervision")
    return labels


def scoring_labels(data, folder, rows):
    """Approval is issued separately after predictions freeze. Never infer it from training."""
    permit = json.loads((data / "scoring.json").read_bytes(), object_pairs_hook=unique)
    if (permit.get("scoring_allowed") is not True or permit.get("version") != data.name
            or permit.get("predictions_sha256") != digest(folder / "predictions.json")):
        raise ValueError("Missing approval for these frozen predictions")
    _, keys = _approved_keys(data)
    fruits = {f for f, _ in keys}
    possible = {(r["fruit_id"], w) for r in rows if r["fruit_id"] in fruits
                for w in r["target_weeks"] if w}
    path = data / "outer.jsonl"
    pin = digest(path)
    if pin != permit.get("outer_sha256"):
        raise ValueError("Scoring file digest mismatch")
    truth, _ = read_labels(path, scoring=True, purpose="scoring_allowed")
    if (not truth or not truth.keys() <= possible or -1 in truth.values()
            or key_digest(truth) != permit.get("scoring_keys_sha256")):
        raise ValueError("Unapproved or quarantined scoring keys")
    return truth, pin


def fit(args):
    out = BASE / "runs" / args.run
    data = BASE / "inputs" / args.version if args.mode == "real" else None
    if args.version == "b2-interface-only":
        raise ValueError("Interface-only B2 bundle cannot be trained")
    if data:
        meta = json.loads((data / "manifest.json").read_bytes(), object_pairs_hook=unique)
        if meta.get("feature_release_pending") or meta.get("label_grant_sha256"):
            raise ValueError("Label-only or inner-fold grant cannot authorize outer training")
        if (meta["version"] != args.version or meta.get("fold_isolation_checked") is not True
                or meta.get("reviewed") is not True or args.limit):
            raise ValueError("Real runs require reviewed fold-local inputs and no smoke limit")
        if meta.get("layout", "legacy") not in ("legacy", "a2"):
            raise ValueError("Unknown feature layout")
    dev = torch.device(args.device)
    if dev.type == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("This run requires a BF16 GPU")
    torch.set_num_threads(2)
    splits, coverage = plan_folds(args.folds, data)
    if data:
        labels = training_labels(data)
    weather = WeatherHistory()
    cfg = config(args, data)
    if data:
        cfg["tree_windows"] = coverage
        cfg["window_digests"] = window_digests(splits)
    out.mkdir(parents=True, exist_ok=args.resume)
    lock = out / "config.json"
    if lock.exists():
        if json.loads(lock.read_text()) != cfg:
            raise ValueError("Configuration or code changed. Choose a new run ID.")
    else:
        save_json(lock, cfg)
    if (out / "predictions.json").exists():
        raise FileExistsError("Predictions already frozen. Use score or a new run ID.")
    elapsed = 0.
    files = {}
    files_added = False
    for fold in args.folds:
        marker = out / f"fold{fold}" / "complete.json"
        if marker.exists():
            done = json.loads(marker.read_text())
            expected = {f"fold{fold}/seed{s}/{v}.npz" for s in args.seeds for v in args.variants}
            if (done["config"] != digest(lock) or set(done["files"]) != expected
                    or any(digest(out / p) != h for p,h in done["files"].items())):
                raise ValueError("Completed fold changed")
            elapsed += done["seconds"]
            files.update(done["files"])
            print("Verified completed fold", fold, flush=True)
            continue
        if args.next_fold and files_added:
            print("Paused before fold", fold, flush=True)
            return
        start = time.monotonic()
        source = data
        if data and meta.get("layout") == "a2":
            entry = meta["folds"][str(fold)]
            use_b = bool({"defects","full"}.intersection(args.variants))
            source = A2Fold(data / f"fold_{fold}", fold, entry["index_sha256"],
                            b2_sha=entry["b2_sha256"] if use_b else None, for_training=True,
                            mixed=entry.get("mixed"))
        tr, te = splits[fold]
        if args.limit:
            tr, te = tr[:args.limit], te[:args.limit]
        scale = weather.fit(tr, held_fold=fold)
        wx, wy = [weather.batch(rows, scale=scale, held_fold=fold)[0] for rows in (tr, te)]
        if not data:
            labels = fixtures(tr)
        for seed in args.seeds:
            folder = out / f"fold{fold}" / f"seed{seed}"
            folder.mkdir(exist_ok=True, parents=True)
            def record(name, p):
                file = folder / (name + ".npz")
                save_probs(file, te, p)
                files[file.relative_to(out).as_posix()] = digest(file)

            if "week_only" in args.variants:
                record("week_only", week_only(fit_week_only(tr, labels[0]), [10]*len(te)))
            for name in VARIANTS:
                if name not in args.variants and not (name == "last" and "persistence" in args.variants):
                    continue
                common = (fold, seed, name, source, args.version)
                training = Windows(tr, wx, *common, labels=labels)
                held = Windows(te, wy, *common)
                model = train(training, folder / name, dev, epochs=args.epochs,
                              batch_size=args.batch, lr=args.lr, lock=digest(lock), resume=args.resume)
                prob, current = predict(model, held, args.batch, dev)
                if name in args.variants:
                    record(name, prob)
                if name == "last" and "persistence" in args.variants:
                    record("persistence", persistence(current))
                del model, training, held
                print(args.mode, fold, seed, name, len(tr), len(te), flush=True)
        del source
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        subset = {p:h for p,h in files.items() if p.startswith(f"fold{fold}/")}
        seconds = time.monotonic()-start
        elapsed += seconds
        save_json(marker, dict(config=digest(lock), files=subset, seconds=seconds))
        files_added = True
        print("Completed fold", fold, flush=True)
    runtime = dict(seconds=elapsed, peak_mib=(
        torch.cuda.max_memory_allocated()/2**20 if dev.type == "cuda" else None))
    save_json(out / "predictions.json", dict(config=digest(lock), files=files, runtime=runtime))
    print("Frozen", len(files), runtime)


def score(run):
    out = BASE / "runs" / run
    cfg = json.loads((out / "config.json").read_text())
    frozen = json.loads((out / "predictions.json").read_text())
    expected = {f"fold{f}/seed{s}/{v}.npz" for f in cfg["folds"]
                for s in cfg["seeds"] for v in cfg["variants"]}
    if (digest(out / "config.json") != frozen["config"] or set(frozen["files"]) != expected
            or any(digest(out / p) != h for p,h in frozen["files"].items())
            or any(digest(ROOT / p) != h for p,h in cfg["hashes"].items())):
        raise ValueError("Inputs, code or frozen predictions changed")
    data = BASE / "inputs" / cfg["version"] if cfg["mode"] == "real" else None
    splits, coverage = plan_folds(cfg["folds"], data)
    if data:
        if coverage != cfg.get("tree_windows") or window_digests(splits) != cfg.get("window_digests"):
            raise ValueError("Fold coverage changed since training")
        truth, truth_id = scoring_labels(data, out, [r for _, held in splits.values() for r in held])
    else:
        truth, _ = fixtures([r for _, test in splits.values() for r in test], scoring=True)
        truth_id = "SYNTHETIC_ONLY"
    report = {}
    for f in cfg["folds"]:
        _, rows = splits[f]
        if cfg["limit"]:
            rows = rows[:cfg["limit"]]
        y = target_matrix(rows, truth)
        if (y == -1).all():
            raise ValueError("No usable outer labels")
        for s in cfg["seeds"]:
            for v in cfg["variants"]:
                key = f"fold{f}/seed{s}/{v}"
                with np.load(out / (key+".npz"), allow_pickle=False) as z:
                    for col in ("fruit_id", "origin"):
                        if list(z[col]) != [r[col] for r in rows]:
                            raise ValueError("Misaligned predictions")
                    report[key] = score_horizons(y, z["prob"])
    score_file = out / "scores.json"
    if score_file.exists() and json.loads(score_file.read_text())["truth"] != truth_id:
        raise ValueError("Score labels changed. Retain original evaluation.")
    save_json(score_file, dict(mode=cfg["mode"], truth=truth_id, results=report))
    print(cfg["mode"], "scored", len(report), "groups x 4 horizons")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("fit", "score"))
    cli.add_argument("--run", required=True)
    cli.add_argument("--mode", choices=("smoke", "real"), default="smoke")
    cli.add_argument("--version", default="synthetic")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--batch", type=int, default=16)
    cli.add_argument("--lr", type=float, default=0.001)
    cli.add_argument("--folds", nargs="+", type=int, choices=range(1,6), default=[1])
    cli.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[17])
    models = cli.add_mutually_exclusive_group()
    models.add_argument("--variants", nargs="+", choices=ALL)
    models.add_argument("--core", action="store_true", help="Run the four prespecified comparisons")
    cli.add_argument("--limit", type=int, default=0)
    cli.add_argument("--next-fold", action="store_true", help="Finish one pending fold and pause")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    args.variants = list(CORE) if args.core else args.variants or list(ALL)
    if args.core and args.seeds not in ([17], list(SEEDS)):
        cli.error("Core suite uses seed 17 or the full 17 29 43 sequence")
    if not all(re.fullmatch("[A-Za-z0-9_-]+", v) for v in (args.run, args.version)):
        cli.error("Invalid run or version ID")
    if args.action == "score":
        score(args.run)
        return
    if (args.mode == "smoke") != (args.version == "synthetic"):
        cli.error("Real inputs require a unique version, smoke uses synthetic")
    if args.limit < 0 or any(len(set(x)) != len(x) for x in (args.folds,args.seeds,args.variants)):
        cli.error("Invalid limit or duplicate setting")
    fit(args)


if __name__ == "__main__":
    main()
