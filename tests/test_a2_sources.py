"""Generated IDs and evidence only. No image, label or private index access."""
from copy import deepcopy
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.vision.a2_sources import (EVAL_COUNTS, WEIGHT_SHA256, budget, check_window,
                                   config_digest, joint_index, scope, synthetic_config,
                                   read_mock_frame)

GROUPS = [[7, 3], [9, 4], [8, 2], [10, 1], [5, 6]]
TARGETS = [f"2_{9000+i}" for i in range(17)]
WINDOWS = [("1_8001", 3), ("1_8001", 4)]
NORMAL = {("1_8002", "week_05")}
TRAIN = NORMAL | {("1_8001", f"week_{i:02}") for i in range(1, 5)}
SUPPORT = {("5_8003", "week_01"), ("6_8004", "week_08")}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def eval_keys(fold):
    tree = GROUPS[fold-1][0]
    return {(f"{tree}_{7000+i}", f"week_{t:02}")
            for i in range(EVAL_COUNTS[fold-1] // 3) for t in (8, 9, 10)}


def fixture(fold):
    if fold:
        keys = eval_keys(fold)
        return scope(fold, GROUPS, TRAIN, TARGETS, SUPPORT,
                     evaluation_keys=keys, held_candidates=keys)
    return scope(0, GROUPS, TRAIN, TARGETS, SUPPORT, windows=WINDOWS, normal=NORMAL)


def inputs(s, groups_sha=None):
    cfg = synthetic_config(s, groups_sha or sha("groups"), sha("a1"),
                           [sha("one"), sha("two")], "mock")
    docs = {}
    for role, keys in (("train", s.train), (s.query_role, s.other)):
        rows = []
        docs[role] = dict(fold=s.fold, cutoff=10, config_sha256=config_digest(cfg),
                          weights_sha256=WEIGHT_SHA256, purpose="synthetic",
                          training_allowed=False, entries=rows)
        for f, w in sorted(keys):
            refs = s.refs((f, w))
            ident = dict(fruit_id=f, week=w, role=role, sha256=sha(f+w),
                         image_sha256=sha("image"+f+w), mask_sha256=sha("mask"+f+w))
            evidence = dict(**ident, revised=True, support_sha256=config_digest(dict(refs=refs)),
                            inputs={k: dict(verified=True, basis_sha256=sha(k), max_week=t)
                                    for k, t in (("mask", int(w[-2:])), ("revision", int(w[-2:])),
                                                 ("support", max(int(x["week"][-2:]) for x in refs)))})
            rows.append(dict(**ident, path=f"{w}__{f}.npz", support=refs, status="review",
                             is_pilot=False, training_allowed=False, normal_bank_allowed=False,
                             evidence=evidence))
    return cfg, docs


def pins(docs):
    return ({(r["fruit_id"], r["week"]): config_digest(r["evidence"])
             for d in docs.values() for r in d["entries"]},
            {role: config_digest(d) for role, d in docs.items()})


def build(s, cfg, docs):
    return joint_index(s, cfg, docs, *pins(docs), "mock-v1")


def demo(root, s, groups_sha=None):
    """One materialized probe per role; remaining entries are metadata stubs."""
    cfg, docs = inputs(s, groups_sha)
    boxes = np.array([[0, 0, 100, 100], [0, 0, 60, 60], [40, 0, 100, 60],
                      [0, 40, 60, 100], [40, 40, 100, 100]], np.int32)
    offsets = (np.indices((32, 32))[::-1].reshape(2, -1).T + .5) / 32
    xy = boxes[:, None, :2] + offsets * (boxes[:, None, 2:] - boxes[:, None, :2])
    valid = np.zeros((5, 1024), bool)
    valid[:, 0] = True
    patches = np.zeros((5, 1024, 1024), np.float16)
    patches[valid] = 1
    for doc in docs.values():
        row = doc["entries"][0]
        path = root / row["path"]
        np.savez_compressed(path, key=path.stem, fold=s.fold, cutoff=10,
                            weights_sha256=WEIGHT_SHA256, config_sha256=config_digest(cfg),
                            patches=patches, valid=valid, coords=xy.astype(np.float32),
                            coverage=valid.astype(np.float32), boxes=boxes,
                            image_hw=np.array([100, 100], np.int32), global_cls=np.ones(1024, np.float16))
        row["sha256"] = row["evidence"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    raw = json.dumps(build(s, cfg, docs)).encode()
    (root / "index.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest(), cfg


class SourceTests(unittest.TestCase):
    def test_read_only_probe(self):
        for fold in (0, 1):
            s = fixture(fold)
            with TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                digest, _ = demo(root, s)
                read_mock_frame(root, digest, s, sorted(s.train)[0], "train", 3)
                key = sorted(s.other)[0]
                args = (s, key, s.query_role, 10)
                arrays = read_mock_frame(root, digest, *args)
                self.assertEqual(arrays["valid"].sum(), 5)
                with self.assertRaises(ValueError):
                    read_mock_frame(root, sha("wrong"), *args)
                with self.assertRaises(ValueError):
                    read_mock_frame(root, digest, s, key, "train", 3)
                (root / f"{key[1]}__{key[0]}.npz").write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    read_mock_frame(root, digest, *args)

    def test_all_folds_and_bounds(self):
        for i, n in enumerate(EVAL_COUNTS, 1):
            keys = eval_keys(i)
            trees = [t for t in range(1, 11) if t not in GROUPS[i-1]]
            s = scope(i, GROUPS, {(f"{trees[0]}_8001", "week_03")}, TARGETS,
                      {(f"{trees[1]}_8002", "week_01")}, evaluation_keys=keys, held_candidates=keys)
            index = build(s, *inputs(s))
            self.assertEqual(sum(r["role"] == "eval" for r in index["entries"]), n)
        self.assertEqual(budget()["combined_upper"]["frames"], 5019)
        self.assertEqual(budget()["eval_history"]["frames"], 306)

    def test_no_implicit_eval(self):
        keys = eval_keys(1)
        for selection in ([], sorted(keys)[:-1], [*keys, next(iter(keys))]):
            with self.assertRaises(ValueError):
                scope(1, GROUPS, TRAIN, TARGETS, SUPPORT, evaluation_keys=selection, held_candidates=keys)
        for train, refs in ((TRAIN | keys, SUPPORT), (TRAIN, SUPPORT | keys),
                            (TRAIN | {(TARGETS[0], "week_08")}, SUPPORT)):
            with self.assertRaises(ValueError):
                scope(1, GROUPS, train, TARGETS, refs, evaluation_keys=keys, held_candidates=keys)

    def test_separate_refit(self):
        s = fixture(0)
        self.assertEqual(s.train, TRAIN)
        cfg, docs = inputs(s)
        before = deepcopy(docs)
        idx = build(s, cfg, docs)
        self.assertEqual(docs, before)
        self.assertEqual(idx["config"]["revision"], "refit-v1")
        self.assertEqual(len(s.other), 51)
        self.assertFalse(idx["training_allowed"])
        self.assertTrue(all(not r["training_allowed"] and r["status"] == "ready"
                            for r in idx["entries"]))
        cfg["revision"] = "d2-source-v1"
        with self.assertRaises(ValueError):
            build(s, cfg, docs)
        for bad in (TARGETS[:-1], TARGETS + TARGETS[:1]):
            with self.assertRaises(ValueError):
                scope(0, GROUPS, TRAIN, bad, SUPPORT, windows=WINDOWS)
        with self.assertRaises(ValueError):
            scope(0, GROUPS, TRAIN, TARGETS, SUPPORT, windows=WINDOWS,
                  normal={(TARGETS[0], "week_09")})

    def test_origin_rules(self):
        s = fixture(1)
        e = sorted(s.other)[2]
        self.assertTrue(check_window(s, e, "eval", 10, normal_max_week=8).startswith("week_10/"))
        for params in [(e, "train", 10, 8), (e, "eval", 9, 7), (e, "eval", 10, 9),
                       (("1_8001", "week_04"), "train", 3, 1)]:
            with self.assertRaises(ValueError):
                check_window(s, *params[:3], normal_max_week=params[3])
        zero = fixture(0)
        k = (TARGETS[0], "week_08")
        self.assertTrue(check_window(zero, k, "inference", 10).startswith("fold_0/week_10/"))
        with self.assertRaises(ValueError):
            check_window(zero, k, "inference", 10, normal_max_week=9)

    def test_mixed_roles_and_versions(self):
        s = fixture(1)
        for patch in ({"fold": 0}, {"fold": True}, {"cutoff": 9},
                      {"config_sha256": sha("stale")}, {"purpose": "train"}):
            cfg, docs = inputs(s)
            docs["eval"].update(patch)
            with self.assertRaises(ValueError):
                build(s, cfg, docs)
        cfg, docs = inputs(s)
        r = docs["train"]["entries"][0]
        r["support"].append(dict(fruit_id="6_8004", week="week_08"))
        with self.assertRaises(ValueError):
            build(s, cfg, docs)
        with self.assertRaises(ValueError):
            check_window(fixture(0), (TARGETS[0], "week_10"), "inference",
                         10, normal_max_week=9)

    def test_time_and_source_fail_closed(self):
        s = fixture(1)
        for item in ("mask", "revision", "support"):
            for patch in ({"max_week": 2}, {"verified": False}, {"max_week": True}):
                cfg, docs = inputs(s)
                docs["train"]["entries"][0]["evidence"]["inputs"][item].update(patch)
                with self.assertRaises(ValueError):
                    build(s, cfg, docs)
        for change in ({"role": "train"}, {"training_allowed": True}, {"status": "ready"},
                       {"support": []}, {"path": "../bad.npz"}, {"stage": 1}):
            cfg, docs = inputs(s)
            docs["eval"]["entries"][0].update(change)
            with self.assertRaises(ValueError):
                build(s, cfg, docs)
        cfg, docs = inputs(s)
        evidence, sources = pins(docs)
        docs["train"]["entries"][0]["evidence"]["inputs"].pop("revision")
        with self.assertRaises(ValueError):
            build(s, cfg, docs)
        with self.assertRaises(ValueError):
            joint_index(s, cfg, docs, evidence, sources, "mock-v2")
        cfg["synthetic"] = False
        with self.assertRaises(ValueError):
            build(s, cfg, docs)
