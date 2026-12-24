"""D2: join fold-local A/B patches and historical C weather without score labels."""
from collections import defaultdict
from io import BytesIO
import hashlib

import numpy as np
import torch

from .d2_a2 import A2Fold, verified
from .protocol import history_keys, read_rows, target_matrix, week


def stable_seed(*parts):
    data = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little")


def read_labels(path, *, scoring=False, purpose=None):
    stages, scratches = {}, {}
    weeks = {week(i) for i in (range(11, 15) if scoring else range(1, 11))}
    for row in read_rows(path):
        if purpose and row.get(purpose) is not True:
            raise ValueError("Missing row-level label permission")
        key = row["fruit_id"], row["week"]
        if row.get("reviewed") is not True or key in stages or key[1] not in weeks:
            raise ValueError("Expected unique reviewed labels in the correct time partition")
        y, s = row["stage"], row.get("scratch", -1)
        if type(y) != int or y not in (-1, 0, 1, 2) or type(s) != int or s not in (-1, 0, 1):
            raise ValueError("Invalid stage/scratch code")
        stages[key], scratches[key] = y, s
    return stages, scratches


def fixtures(rows, *, scoring=False):
    """Repeatable random labels for interface tests only."""
    keys = {(r["fruit_id"], w) for r in rows
            for w in (r["target_weeks"] if scoring else r["history"] + r["target_weeks"]) if w}
    return ({k: stable_seed("stage", *k) % 3 for k in keys},
            {k: stable_seed("scratch", *k) % 2 for k in keys})


def permute_weather(rows, met, seed):
    """Reassign complete weather vectors within week and partition, once per fruit-week."""
    pool = defaultdict(dict)
    for row, block in zip(rows, met):
        for (fid, w), v in zip(history_keys(row), block):
            pool[w][fid] = v
    out = {}
    for w, records in pool.items():
        ids = sorted(records)
        rng = np.random.default_rng(stable_seed("weather", seed, w))
        for dst, src in zip(ids, rng.permutation(ids)):
            out[dst, w] = records[src]
    return np.stack([[out[key] for key in history_keys(r)] for r in rows])


def _integer_scalar(archive, key):
    value = archive.get(key)
    if value is None or value.ndim != 0 or value.dtype.kind not in "iu":
        raise ValueError(f"Expected integer scalar for {key}")
    return value.item()


def load_frame(root, fold, origin, fid, w, residual, version, *, frame_pins=None):
    """One NPZ per image and origin. The A/B producer joins by patch coordinates."""
    if isinstance(root, A2Fold):
        if fold != root.fold:
            raise ValueError("Wrong fold")
        return root.frame(origin, fid, w, residual)
    if root is None:
        rng = np.random.default_rng(stable_seed("image", fid, w))
        x = rng.standard_normal((4, 1024), dtype=np.float32)
        r = rng.random((4, 1), dtype=np.float32) if residual else np.zeros((4, 1), np.float32)
        return np.concatenate((x, r), axis=1)
    file = root / f"fold_{fold}" / origin / f"{fid}__{w}.npz"
    source = file
    if frame_pins is not None:
        if file.resolve() != file.absolute():
            raise ValueError("Redirected joint frame")
        source = BytesIO(verified(file, frame_pins.get(file.relative_to(root).as_posix())))
    with np.load(source, allow_pickle=False) as z:
        held = _integer_scalar(z, "held_fold")
        support_week = _integer_scalar(z, "support_max_week")
        if residual:
            normal_week = _integer_scalar(z, "normal_max_week")
        expected = dict(origin=origin, fruit_id=fid, week=w, version=version)
        if held != fold or any(z[k].item() != v for k, v in expected.items()):
            raise ValueError(f"Cache identity mismatch: {file.name}")
        limit = int(w[-2:])
        if not 1 <= support_week <= limit or w > origin:
            raise ValueError("Future support or image")
        x, keep, xy = z["patch"], z["keep"], z["xy"]
        if (x.ndim != 2 or x.shape[1] != 1024 or keep.shape != (len(x),)
                or keep.dtype != np.bool_ or xy.shape[0] != len(x) or not keep.any()):
            raise ValueError("Bad A2 patch shape or empty mask")
        if fold == 0 and (not residual or xy.shape != (len(x), 4)
                          or not np.isfinite(xy).all()):
            raise ValueError("Expected joint refit frame with view, cell and XY")
        if residual:
            if (not np.array_equal(z["residual_xy"], xy)
                    or not 1 <= normal_week <= limit
                    or z["residual"].shape != (len(x), 1)):
                raise ValueError("B2 coordinate, normal bank cutoff or residual shape mismatch")
            r = z["residual"]
        else:
            r = np.zeros((len(x), 1), np.float32)
        values = np.concatenate((x[keep], r[keep]), axis=1).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Invalid visual feature")
        return values


class Windows:
    def __init__(self, rows, met, fold, seed, variant, root=None, version="synthetic", labels=None, *, frame_pins=None):
        self.frame_pins = frame_pins
        self.rows, self.fold, self.seed = rows, fold, seed
        self.variant, self.root, self.version = variant, root, version
        if met.shape != (len(rows), 3, 4):
            raise ValueError("Expected [N,3,4] weather")
        self.met = permute_weather(rows, met, seed) if variant == "weather_shuffle" else met
        self.labels = labels
        if labels is not None:
            self.y = target_matrix(rows, labels[0])
            if (self.y < 0).all():
                raise ValueError("No supervised future labels in training fold")

    def batch(self, ids, device):
        frames, origins, stages, scratches, weather = [], [], [], [], []
        for i in ids:
            row = self.rows[i]
            keys = history_keys(row)
            origins.append(int(row["origin"][-2:]))
            order = [2] if self.variant == "last" else [0, 1, 2]
            if self.variant == "order_shuffle" and stable_seed(self.seed, row["fruit_id"], row["origin"]) % 2:
                order = [1, 0, 2]
            keys = [keys[j] for j in order]
            weather.append(self.met[i, order])
            frames.append([load_frame(self.root, self.fold, row["origin"], *key,
                                        self.variant in ("defects", "full"), self.version,
                                        frame_pins=self.frame_pins)
                           for key in keys])
            if self.labels is not None:
                stages.append([self.labels[0].get(k, -1) for k in keys])
                scratches.append([self.labels[1].get(k, -1) for k in keys])
        k = max(len(x) for block in frames for x in block)
        keep = np.zeros((len(ids), len(frames[0]), k), bool)
        patch = np.zeros((*keep.shape, 1025), np.float32)
        for i, block in enumerate(frames):
            for j, x in enumerate(block):
                patch[i, j, :len(x)] = x
                keep[i, j, :len(x)] = True
        inputs = dict(patch=patch, keep=keep, observed=keep.any(-1), met=np.stack(weather),
                      origin=np.array(origins))
        inputs = {name: torch.as_tensor(v, device=device) for name, v in inputs.items()}
        targets = None
        if self.labels is not None:
            targets = tuple(torch.as_tensor(v, dtype=torch.long, device=device)
                            for v in (self.y[list(ids)], stages, scratches))
        return inputs, targets
