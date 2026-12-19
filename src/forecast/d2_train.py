"""Fixed-budget D2 training. No holdout labels or early stopping on outer folds."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from .research_head import ForecastHead, joint_loss, ordinal_prob

VARIANTS = ("last", "history", "order_shuffle", "calendar", "weather",
            "weather_shuffle", "defects", "full")
USE_WEATHER = {"weather", "weather_shuffle", "full"}
USE_WEEK = {"calendar", "weather", "weather_shuffle", "defects", "full"}


def atomic_save(path, write):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def save_json(path, data):
    payload = json.dumps(data, allow_nan=False, indent=2).encode()
    atomic_save(path, lambda f: f.write(payload))


def train(dataset, folder, device, *, epochs, batch_size, lr, lock, resume, until=None):
    if dataset.version == "b2-interface-only":
        raise ValueError("Synthetic B2 handoff is for interface checks only")
    variant, seed = dataset.variant, dataset.seed
    if variant not in VARIANTS or epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("Invalid experiment settings")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "last.pt"
    torch.manual_seed(seed)
    model = ForecastHead(1025, calendar=variant in USE_WEEK).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    identity = (lock, dataset.fold, variant, seed, epochs, batch_size, lr)
    log = []
    if path.exists():
        if not resume:
            raise FileExistsError("Use --resume or a new run ID")
        state = torch.load(path, map_location=device, weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Checkpoint configuration mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        log = state["log"]
        save_json(folder / "loss.json", log)
    for epoch in range(len(log), epochs if until is None else min(epochs, until)):
        # All stochastic operations are reseeded at the epoch boundary.
        torch.manual_seed(seed + epoch)
        order = np.random.default_rng(seed + epoch).permutation(len(dataset.rows))
        total = 0.
        model.train()
        for start in range(0, len(order), batch_size):
            ids = order[start:start+batch_size]
            inputs, (future, stage, scratch) = dataset.batch(ids, device)
            if variant not in ("defects", "full"):
                scratch = torch.full_like(scratch, -1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(**inputs, use_weather=variant in USE_WEATHER)
                loss = joint_loss(out, future, stage, scratch, inputs["observed"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        log.append(dict(epoch=epoch+1, loss=total/len(order)))
        state = dict(identity=identity, log=log, model=model.state_dict(),
                     optimizer=optimizer.state_dict())
        atomic_save(path, lambda f: torch.save(state, f))
        save_json(folder / "loss.json", log)
        print(folder.name, "epoch", epoch+1, "loss", round(log[-1]["loss"],6), flush=True)
    return model


@torch.inference_mode()
def predict(model, dataset, batch_size, device):
    if dataset.labels is not None:
        raise ValueError("Use an unlabeled inference dataset")
    model.eval()
    probs, current = [], []
    for start in range(0, len(dataset.rows), batch_size):
        ids = range(start, min(start+batch_size, len(dataset.rows)))
        inputs, _ = dataset.batch(ids, device)
        result = model(**inputs, use_weather=dataset.variant in USE_WEATHER)
        probs.append(result["prob"].cpu().numpy())
        current.append(ordinal_prob(result["stage_logits"][:, -1]).cpu().numpy())
    return np.concatenate(probs), np.concatenate(current)
