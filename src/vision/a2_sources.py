"""W10 source contracts. Metadata only; no dataset access or production release."""
from dataclasses import dataclass
import hashlib
import json
import re
from io import BytesIO
from pathlib import Path

import numpy as np

from .a2_archive_plan import BYTES, GIB
from .a2_cache import _ARRAYS, _check_views, config_digest
from .a2_extract import config
from .a2_plan import _tree, _week
from .insid3_backend import WEIGHT_SHA256

EVAL_COUNTS = (84, 48, 48, 48, 78)


def require(condition, why):
    if not condition:
        raise ValueError(why)


def pin(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Invalid SHA-256")
    return value


def budget():
    """NPZ only. The 1087-key development union is an upper bound."""
    counts = dict(eval_history=sum(EVAL_COUNTS), remaining_train=3575,
                  inference=17 * 3, refit_upper=1087 + 51,
                  d2_added=3575 + sum(EVAL_COUNTS),
                  combined_upper=3575 + sum(EVAL_COUNTS) + 1087 + 51)
    counts.update({f"fold_{i}_eval": n for i, n in enumerate(EVAL_COUNTS, 1)})
    return {k: dict(frames=n, bytes=n * BYTES, gib=round(n * BYTES / GIB, 3))
            for k, n in counts.items()}


def history(windows):
    keys = set()
    seen = set()
    for fruit, t in windows:
        _tree(fruit)
        require(type(t) is int and 3 <= t <= 9 and (fruit, t) not in seen,
                "Duplicate or invalid development origin")
        seen.add((fruit, t))
        keys.update((fruit, f"week_{i:02}") for i in range(t - 2, t + 1))
    return keys


def _unique(items):
    keys = list(items)
    require(len(keys) == len(set(keys)), "Duplicate source keys")
    for fruit, week in keys:
        _tree(fruit)
        require(_week(week) <= 10, "Future key")
    return frozenset(keys)


@dataclass(frozen=True)
class Scope:
    fold: int
    held: frozenset
    train: frozenset
    other: frozenset
    support: frozenset
    targets: frozenset

    @property
    def query_role(self):
        return "eval" if self.fold else "inference"

    def refs(self, key):
        fruit, week = key
        refs = sorted((f, w) for f, w in self.support if f != fruit and w <= week)
        require(refs, "No causal support")
        return [dict(fruit_id=f, week=w) for f, w in refs]


def scope(fold, groups, permitted, targets, support, *, evaluation_keys=(),
          held_candidates=(), windows=(), normal=()):
    """Use only protocol metadata. Candidate bounds never imply permission."""
    require(type(fold) is int and 0 <= fold <= 5, "Invalid fold")
    require(len(groups) == 5 and all(len(g) == 2 for g in groups)
            and all(type(t) is int for g in groups for t in g)
            and sorted(t for g in groups for t in g) == list(range(1, 11)), "Invalid groups")
    held = frozenset(groups[fold-1]) if fold else frozenset()
    permitted, support = _unique(permitted), _unique(support)
    roster = tuple(targets)
    targets = frozenset(roster)
    require(len(roster) == len(targets), "Repeated target fruit")
    for f in targets:
        _tree(f)
    require(permitted and support and all(_tree(f) not in held and f not in targets
                                         for f, _ in permitted | support), "Held or target leak")
    isolated = {f for f, _ in support}
    require(not isolated.intersection(f for f, _ in permitted), "Support fruit in development")
    if fold:
        require(not windows and not normal, "Refit fields in D2")
        other = _unique(evaluation_keys)
        require(other and other <= _unique(held_candidates), "Need explicit evaluation keys")
        require(all(_tree(f) in held and f not in targets and _week(w) >= 8
                    for f, w in other), "Invalid evaluation history")
        require(len(other) == EVAL_COUNTS[fold-1] == 3 * len({f for f, _ in other}),
                "Incomplete history or protocol drift")
        train = permitted
    else:
        require(not evaluation_keys and not held_candidates and len(targets) == 17,
                "Refit needs separate target roster")
        development = history(windows)
        train = frozenset(development | _unique(normal))
        require(development and train <= permitted, "Invalid refit history or bank keys")
        other = frozenset((f, f"week_{i:02}") for f in targets for i in (8, 9, 10))
    return Scope(fold, held, train, other, support, targets)


def synthetic_config(s, groups_sha, frozen_sha, policy_pins, commit):
    pins = sorted(pin(p) for p in policy_pins)
    require(len(pins) == 2 and len(set(pins)) == 2, "Two distinct policies required")
    context = [s.fold, 10, pin(groups_sha), pin(frozen_sha), pins]
    raw = json.dumps(context, separators=(",", ":")).encode()
    cfg = config(dict(groups_sha256=groups_sha, frozen_sha256=frozen_sha,
                      allowlist_sha256=hashlib.sha256(raw).hexdigest()), commit)
    cfg.update(synthetic=True, revision="d2-source-v1" if s.fold else "refit-v1")
    return cfg


def check_evidence(row, expected):
    """Fail closed: review timestamps do not establish input availability."""
    t = _week(row["week"])
    proof = row["evidence"]
    require(config_digest(proof) == pin(expected), "Unpinned evidence")
    for name in ("image_sha256", "mask_sha256", "sha256", "fruit_id", "week", "role"):
        require(proof[name] == row[name], "Frame/evidence mismatch")
        if name.endswith("sha256"):
            pin(row[name])
    require(proof["support_sha256"] == config_digest(dict(refs=row["support"])),
            "Support list drift")
    require(type(proof["revised"]) is bool, "Missing revision state")
    required = {"mask", "support"} | ({"revision"} if proof["revised"] else set())
    require(set(proof["inputs"]) == required, "Missing evidence or unknown source")
    for item in proof["inputs"].values():
        pin(item["basis_sha256"])
        w = item["max_week"]
        require(type(w) is int and 1 <= w <= t and item["verified"] is True,
                "Unknown or future evidence")
    require(proof["inputs"]["support"]["max_week"] ==
            max(_week(r["week"]) for r in row["support"]), "Support timing mismatch")


def check_window(s, key, role, origin, *, normal_max_week=None):
    """Match B2's t-2 window bound in both layouts."""
    require(type(origin) is int and 3 <= origin <= 10, "Invalid origin")
    if origin == 10:
        require(role == s.query_role and key in s.other, "Query role mismatch")
    else:
        require(role == "train" and key in s.train, "Not a training history")
    week = _week(key[1])
    require(origin - 2 <= week <= origin, "Frame outside history")
    if normal_max_week is not None:
        limit = origin - 2
        require(type(normal_max_week) is int and 1 <= normal_max_week <= limit,
                "Future normal bank")
    return f"week_{origin:02}/{key[1]}__{key[0]}.npz" if s.fold else (
        f"fold_0/week_{origin:02}/{key[0]}__{key[1]}.npz")


def joint_index(s, cfg, by_role, evidence_pins, source_pins, version):
    """Compose fresh synthetic ready rows. Never edit input indexes or write files."""
    require(cfg.get("synthetic") is True and cfg["revision"] ==
            ("d2-source-v1" if s.fold else "refit-v1"), "Synthetic source only")
    require(cfg.get("support_policy") == "training_tree_other_fruit_through_query_week",
            "Unsupported support policy")
    require(isinstance(version, str) and re.fullmatch("mock-[a-z0-9-]+", version),
            "Independent mock version required")
    require(set(by_role) == set(source_pins) == {"train", s.query_role}, "Missing role index")
    digest = config_digest(cfg)
    require(set(evidence_pins) == s.train | s.other, "Evidence scope mismatch")
    entries = []
    for role, allowed in (("train", s.train), (s.query_role, s.other)):
        doc = by_role[role]
        require(config_digest(doc) == pin(source_pins[role]), "Source manifest changed")
        require(doc["config_sha256"] == digest and doc["weights_sha256"] == WEIGHT_SHA256
                and type(doc["fold"]) is int and doc["fold"] == s.fold
                and type(doc["cutoff"]) is int and doc["cutoff"] == 10
                and doc["purpose"] == "synthetic" and doc["training_allowed"] is False,
                "Wrong source or purpose")
        rows = doc["entries"]
        require(_unique((r["fruit_id"], r["week"]) for r in rows) == allowed,
                "Missing, extra or misrouted keys")
        for r in rows:
            f, w = key = r["fruit_id"], r["week"]
            require(set(r) == {"fruit_id", "week", "role", "path", "status", "support",
                               "sha256", "image_sha256", "mask_sha256", "is_pilot",
                               "training_allowed", "normal_bank_allowed", "evidence"},
                    "Use an explicit metadata projection, never labels")
            require(r["role"] == role and r["status"] == "review" and r["is_pilot"] is False
                    and r["path"] == f"{w}__{f}.npz" and r["training_allowed"] is False
                    and r["normal_bank_allowed"] is False, "Invalid role, path or use")
            require(sorted(r["support"], key=lambda x: (x["fruit_id"], x["week"])) == s.refs(key),
                    "Wrong support set")
            check_evidence(r, evidence_pins[key])
            entries.append(dict(r, status="ready", evidence_sha256=evidence_pins[key]))
    result = dict(schema=1, fold=s.fold, cutoff=10, config=cfg, config_sha256=digest,
                  weights_sha256=WEIGHT_SHA256, groups_sha256=cfg["groups_sha256"],
                  frozen_sha256=cfg["frozen_sha256"], allowlist_sha256=cfg["allowlist_sha256"],
                  version=version, purpose="synthetic", source_pins=source_pins,
                  training_allowed=False, normal_bank_allowed=False, scoring_allowed=False,
                  entries=entries)
    return json.loads(json.dumps(result, allow_nan=False))


def read_mock_frame(directory, index_pin, s, key, role, origin, *, normal_max_week=None):
    """Read one synthetic NPZ under an independently pinned joint index."""
    check_window(s, key, role, origin, normal_max_week=normal_max_week)
    root = Path(directory).absolute()

    def verified(name, digest):
        path = root / name
        require(path.resolve() == path and path.is_file(), "Missing or redirected file")
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == pin(digest), "File digest mismatch")
        return raw

    doc = json.loads(verified("index.json", index_pin))
    cfg = doc["config"]
    require(doc["purpose"] == "synthetic" and cfg["synthetic"] is True
            and doc["training_allowed"] is False and doc["normal_bank_allowed"] is False
            and doc["scoring_allowed"] is False and doc["schema"] == 1
            and type(doc["fold"]) is int and doc["fold"] == s.fold and doc["cutoff"] == 10
            and cfg["revision"] == ("d2-source-v1" if s.fold else "refit-v1")
            and doc["weights_sha256"] == WEIGHT_SHA256 and doc["config_sha256"] == config_digest(cfg),
            "Unexpected source version or use")
    rows = doc["entries"]
    require(_unique((r["fruit_id"], r["week"]) for r in rows) == s.train | s.other,
            "Incomplete joint index")
    row = next(r for r in rows if (r["fruit_id"], r["week"]) == key)
    stem = f"{key[1]}__{key[0]}"
    require(row["role"] == role and row["status"] == "ready" and row["is_pilot"] is False
            and row["path"] == stem + ".npz" and row["training_allowed"] is False
            and row["normal_bank_allowed"] is False
            and sorted(row["support"], key=lambda x: (x["fruit_id"], x["week"])) == s.refs(key),
            "Wrong frame role, support or status")
    check_evidence(row, row["evidence_sha256"])
    meta = dict(key=stem, fold=s.fold, cutoff=10, weights_sha256=WEIGHT_SHA256,
                config_sha256=doc["config_sha256"])
    with np.load(BytesIO(verified(row["path"], row["sha256"])), allow_pickle=False) as data:
        require(set(data.files) == set(_ARRAYS) | set(meta)
                and len(data.files) == len(set(data.files)), "Unexpected NPZ layout")
        for name, value in meta.items():
            x = data[name]
            require(x.shape == () and type(x.item()) is type(value) and x.item() == value,
                    "Wrong NPZ identity")
        arrays = {name: data[name] for name in _ARRAYS}
    _check_views(arrays)
    return arrays
