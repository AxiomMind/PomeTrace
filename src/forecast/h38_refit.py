"""Real H38 fold_0 refit from B2 joint frames and frozen, unscored outer predictions.

Run with python -m src.forecast.h38_refit DATA MANIFEST_SHA OUTER FREEZE_SHA
WEATHER WEATHER_SHA DEST. Use a separate directory from every backtest.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .d2 import ALL, ROOT, SEEDS, digest, save_probs, training_labels
from .d2_a2 import verified
from .d2_data import Windows
from .d2_scope import approved_rows, unique
from .d2_train import atomic_save, predict, save_json, train
from .d3 import check_refit_cache, _workbook
from .protocol import load_protocol, weather_batches, weather_index, week
from .temporal_refine import refine_full


def locked_json(path, pin):
    return json.loads(verified(path, pin), object_pairs_hook=unique)


def check_outer(root, pin):
    manifest = locked_json(root / "predictions.json", pin)
    cfg = locked_json(root / "config.json", manifest["config"])
    names = {f"fold{f}/seed{s}/{v}.npz" for f in range(1, 6) for s in SEEDS for v in ALL}
    if (cfg["mode"] != "real" or cfg["scope"] != "outer" or cfg["version"] != "H38-outer-W10"
            or cfg["seeds"] != list(SEEDS) or cfg["folds"] != list(range(1, 6))
            or sorted(cfg["variants"]) != sorted(ALL) or set(manifest["files"]) != names):
        raise ValueError("Require the full frozen five-fold H38 run")
    for name in names:
        verified(root / name, manifest["files"][name])


def prepare(data, pin, weather, weather_pin):
    m = locked_json(data / "manifest.json", pin)
    if (m.get("mode", "real") != "real" or m.get("target_inference_allowed") is not True
            or m.get("normal_bank_allowed") is not True or m.get("refit_approved") is not True
            or m.get("training_allowed") is not True or m.get("synthetic_bank") is not False
            or (m["seed"], m["rank"], m["per_fruit"]) != (29, 16, 256)
            or m["version"] in ("synthetic", "b2-interface-only") or data.name != m["version"]):
        raise ValueError("Real joint refit and target inference approvals required")
    for name in ("folds.json", "train_joint.jsonl", "targets_11_14.jsonl", "labels_template.jsonl"):
        verified(ROOT / "protocol" / name, m["protocol"][name])
    _, candidates, _, keys = load_protocol()
    rows = approved_rows(data, candidates, training=True)
    target = [dict(fruit_id=f, origin=week(10), history=[week(i) for i in (8, 9, 10)])
              for f in sorted({r["fruit_id"] for r in keys})]
    y = training_labels(data)
    fruits = {f for f, w in y[0]}
    if (len(rows) != 457 or len(target) != 17 or len(fruits) != 87 or len(y[0]) != 710
            or any(r["fruit_id"] in fruits for r in target)
            or any(-1 in labels.values() for labels in y)):
        raise ValueError("Invalid supervision or target overlap")
    pins = check_refit_cache(data, m, rows, target)
    audit = locked_json(data / "refit_audit.json", m["refit_audit_sha256"])
    if len(pins) != 1422 or len(audit["banks"]) != 72:
        raise ValueError("Incomplete H38 bank or joint frame set")
    records = [json.loads(line, object_pairs_hook=unique)
               for line in verified(weather, weather_pin).splitlines() if line.strip()]
    wx, wy = weather_batches(rows, target, weather_index(
        r for r in records if r["week"] in {week(i) for i in range(1, 11)}))
    return rows, target, y, pins, wx, wy


@torch.no_grad()
def fit_pools(net, ds, device):
    if ds.fold != 0 or ds.variant != "full" or ds.labels is None:
        raise ValueError("Only use supervised fold_0 histories for continuation")
    features, met, origin, truth = [], [], [], []
    net.eval()
    handle = net.visible.register_forward_pre_hook(
        lambda module, args: features.append(args[0].contiguous()))
    try:
        for i in range(0, len(ds.rows), 4):
            x, y = ds.batch(range(i, min(i + 4, len(ds.rows))), device)
            if not x["observed"].all():
                raise ValueError("Incomplete fit history")
            net(**x, use_weather=True)
            met.append(x["met"])
            origin.append(x["origin"])
            truth.append(y[0])
    finally:
        handle.remove()
    return tuple(torch.cat(chunk) for chunk in (features, met, origin, truth))


def run(data, manifest_sha, outer, freeze_sha, weather, weather_sha, dest):
    import openpyxl  # Fail before fitting if the required workbook exporter is unavailable.

    check_outer(outer, freeze_sha)
    rows, target, y, pins, wx, wy = prepare(data, manifest_sha, weather, weather_sha)
    config = dict(manifest=manifest_sha, frozen=freeze_sha, weather=weather_sha,
                  strategy="full-2-plus-10-unweighted-v1", seeds=list(SEEDS),
                  lr=.001, batch=16, device="cpu")
    lock = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()) and (not (dest / "settings.json").exists()
                                or json.loads((dest / "settings.json").read_bytes()) != config):
        raise ValueError("Refusing mixed refit versions")
    if (dest / "receipt.json").exists():
        receipt = json.loads((dest / "receipt.json").read_bytes(), object_pairs_hook=unique)
        if (receipt["lock"] != lock or receipt["forecast"] != digest(dest / "forecast.npz")
                or receipt["models"] != {str(s): {k: digest(dest / str(s) / k)
                    for k in ("last.pt", "refined.pt", "forecast.npz")} for s in SEEDS}):
            raise ValueError("Changed refit output")
        deliver(dest)
        return
    save_json(dest / "settings.json", config)
    device = torch.device("cpu")
    torch.set_num_threads(2)
    preds, artifacts = [], {}
    for s in SEEDS:
        path = dest / str(s)
        args = (0, s, "full", data, data.name)
        fit = Windows(rows, wx, *args, labels=y, frame_pins=pins)
        net = train(fit, path, device, epochs=2, batch_size=16, lr=.001, lock=lock, resume=True)
        net, losses = refine_full(net, *fit_pools(net, fit, device), seed=s, balanced=False)
        atomic_save(path / "refined.pt", lambda f: torch.save(
            dict(model=net.state_dict(), seed=s, losses=losses, lock=lock), f))
        q = predict(net, Windows(target, wy, *args, frame_pins=pins), 4, device)[0]
        save_probs(path / "forecast.npz", target, q)
        preds.append(q)
        artifacts[str(s)] = {n: digest(path / n) for n in ("last.pt", "refined.pt", "forecast.npz")}
    save_probs(dest / "forecast.npz", target, np.mean(preds, axis=0))
    save_json(dest / "receipt.json", dict(lock=lock, models=artifacts, forecast=digest(dest / "forecast.npz")))
    deliver(dest)


def deliver(dest):
    (ROOT / "final").mkdir(exist_ok=True)
    if not (ROOT / "final" / "result3.xlsx").exists():
        _workbook(dest, True, False)
    _workbook(dest, True, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "manifest_sha", "outer", "freeze_sha", "weather", "weather_sha", "dest"):
        parser.add_argument(key, type=str if key.endswith("_sha") else Path)
    run(**vars(parser.parse_args()))
