"""Self-contained synthetic B2/D3 contract. No repository data, weights or approvals."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .bridge import WEIGHT_SHA256
from .subspace import fingerprint, tree


def _write(path, value):
    rows = value if path.suffix == ".jsonl" else [value]
    data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def _weeks(start, stop):
    return [f"week_{t:02d}" for t in range(start, stop + 1)]


def _frozen(groups):
    items = {}
    for t in range(1, 11):
        for n in range(501, 505):
            key = f"week_01__{t}_{n}"
            items[key] = dict(tree=t, role="support" if n == 501 else "evaluation",
                              image_sha256=fingerprint(["image", key]),
                              mask_sha256=fingerprint(["mask", key]))
    folds = [{role: [key for key, item in items.items() if item["role"] == role
                     and (item["tree"] in held) == (role == "evaluation")]
              for role in ("support", "evaluation")} for held in groups]
    return dict(items=items, folds=folds, seed=17, per_tree=3)


def _frames(source, config_sha, support, keys, *, fold=0):
    rng = np.random.default_rng(17)
    boxes = np.array([[0, 0, 160, 160], [0, 0, 96, 96], [64, 0, 160, 96],
                      [0, 64, 96, 160], [64, 64, 160, 160]], np.int32)
    y, x = np.divmod(np.arange(1024), 32)
    low, high = boxes[:, None, :2], boxes[:, None, 2:]
    coords = low + (np.column_stack((x, y)) + .5) / 32 * (high - low)
    patches = np.zeros((5, 1024, 1024), np.float16)
    for i, (fid, w, role) in enumerate(keys):
        key = f"{w}__{fid}"
        path = source / f"{key}.npz"
        count = 3 + i % 3  # Unequal sequence lengths exercise padding in Windows.batch.
        valid = np.zeros((5, 1024), bool)
        valid[np.arange(count), (np.arange(count) * 43 + i) % 1024] = True
        patches[valid] = rng.standard_normal((count, 1024), dtype=np.float32)
        np.savez_compressed(path, key=key, fold=fold, cutoff=10,
                            weights_sha256=WEIGHT_SHA256, config_sha256=config_sha,
                            patches=patches, valid=valid, coords=coords.astype(np.float32),
                            boxes=boxes, coverage=valid.astype(np.float32),
                            image_hw=np.array([160, 160], np.int32),
                            global_cls=np.zeros(1024, np.float16))
        patches[valid] = 0
        yield dict(fruit_id=fid, week=w, role=role, status="ready", is_pilot=False,
                   path=path.name, support=support, sha256=sha256(path.read_bytes()).hexdigest())


def make_fixture(tmp: Path, *, bank_seed=17, with_hold=False):
    """Create a new disposable fixture. Only the two dedicated normal fruits can seed a bank."""
    protocol, source = tmp / "protocol", tmp / "source"
    protocol.mkdir()
    source.mkdir()
    groups = [[7, 3], [9, 4], [8, 2], [10, 1], [5, 6]]
    groups_sha = _write(protocol / "folds.json", groups)
    frozen = _frozen(groups)
    a1_sha = _write(source / "a1.json", frozen)
    support = [dict(fruit_id=key.split("__")[1], week="week_01")
               for key, item in frozen["items"].items() if item["role"] == "support"]
    development, normal = ("3_101", "5_101"), ("1_201", "2_201")
    targets = [f"{i % 10 + 1}_{301 + i}" for i in range(17)]
    _write(protocol / "targets_11_14.jsonl",
           [dict(fruit_id=f, week=w) for f in targets for w in _weeks(11, 14)])
    folds = {t: n for n, group in enumerate(groups, 1) for t in group}
    _write(protocol / "train_joint.jsonl", [
        dict(fruit_id=f, tree=tree(f), fold=folds[tree(f)], origin=f"week_{t:02d}",
             history=_weeks(t - 2, t), target_weeks=_weeks(t + 1, t + 4))
        for f in development for t in (3, 4)])
    allowed = {f: _weeks(1, 8) for f in development} | {f: ["week_01"] for f in normal}
    candidate = {**allowed, "9_401": ["week_01"]}
    labels = [dict(fruit_id=f, week=w, co_review=None)
              for f, weeks in candidate.items() for w in weeks]
    labels.extend(dict(fruit_id=k.split("__")[1], week="week_01", co_review=None)
                  for k in frozen["items"])
    _write(protocol / "labels_template.jsonl", labels)
    policies = {name: _write(source / name, dict(version="B1-holdout-v1", groups=groups, allowed=data))
                for name, data in (("original.json", allowed), ("candidate.json", candidate))}
    if with_hold:
        held, *development = development
        allowed = {f: weeks for f, weeks in allowed.items() if f != held}
    labels_sha = _write(source / "train.jsonl", [
        dict(fruit_id=f, week=w, stage=int(f not in normal), scratch=0, reviewed=True,
             training_allowed=False, normal_eligible=f in normal)
        for f, weeks in allowed.items() for w in weeks])
    config = dict(groups_sha256=groups_sha, frozen_sha256=a1_sha, revision="refit-v1",
                  allowlist_sha256=fingerprint([0, 10, groups_sha, a1_sha, sorted(policies.values())]),
                  synthetic=True, support_policy="training_tree_other_fruit_through_query_week",
                  views=["full", "TL", "TR", "BL", "BR"], local_fraction=.6, image_size=512,
                  patch_size=16, feature_dim=1024, valid_min_fraction=.5)
    config_sha = fingerprint(config)
    keys = [(f, w, "train") for f in development for w in _weeks(1, 4)]
    keys += [(f, "week_01", "train") for f in normal]
    keys += [(f, w, "inference") for f in targets for w in _weeks(8, 10)]
    index_sha = _write(source / "index.json", dict(
        schema=1, fold=0, cutoff=10, weights_sha256=WEIGHT_SHA256, groups_sha256=groups_sha,
        config=config, config_sha256=config_sha, entries=list(_frames(source, config_sha, support, keys))))
    plan = dict(version="synthetic", synthetic_bank=True, refit_layout="joint_npz",
                final_variant="full", refit_approved=False, training_allowed=False,
                reviewed=False, policies_confirmed=False, fold_isolation_checked=False,
                target_inference_allowed=False, policies=policies, rank=2, per_fruit=3, seed=bank_seed,
                protocol={p.name: sha256(p.read_bytes()).hexdigest() for p in protocol.iterdir()},
                a1_sha256=a1_sha, labels_sha256=labels_sha, index_sha256=index_sha, config_sha256=config_sha)
    if with_hold:
        kept = sorted((f, w) for f, weeks in allowed.items() for w in weeks)
        plan["development_filter"] = dict(withheld_fruits=[held], keys_sha256=fingerprint(kept))
        plan["refit_windows_sha256"] = fingerprint([(f, t) for f in development for t in (3, 4)])
    return dict(protocol=protocol, source=source, out=tmp / "synthetic",
                plan_sha256=_write(source / "plan.json", plan))
