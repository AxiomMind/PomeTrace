"""完全合成的候选包和 NPZ。只复用 A2 测试夹具，不依赖真实文件。"""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import numpy as np

from src.defects import test_subspace as fixtures
from src.defects.bridge import WEIGHT_SHA256, selected_entries
from src.defects.check_candidates import inspect
from src.defects.subspace import fingerprint


class TestCandidates(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.TestA2Cache()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root = fixture.root.resolve()
        self.scope = fixture.scope()
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.row = dict(fixture.row, status="review", image_sha256="a"*64, valid_patches=2)
        self.key = self.row["path"][:-4]
        cfg = dict(fixture.config, revision="candidate", commit="fixture",
                   allowlist_sha256=self.scope.allowlist_sha256)
        self.index = dict(fixture.index, entries=[self.row], config=cfg, config_sha256=fingerprint(cfg),
                          allowlist_sha256=self.scope.allowlist_sha256,
                          frozen_sha256=self.scope.frozen_sha256, training_allowed=False)
        self.pins = dict(fixture.pins, policies=fixture.policies, config_sha256=fingerprint(cfg),
                         fold=1, cutoff=3, keys_sha256=fingerprint(sorted(self.scope.permitted)),
                         images_sha256=fingerprint([[self.row[k] for k in ("fruit_id", "week", "image_sha256")]]))
        self.support = {f"{w}__{f}": {"image_sha256": "d"*64, "mask_sha256": "c"*64}
                        for f, w in self.scope.support}
        self.mask = dict(key=self.key, old_mask="1"*64, mask="2"*64, old_feature="3"*64,
                         valid=2, human_review=True, reencoded=True)
        self.summary = dict(fold=1, cutoff=3, frames=1, fruits=1, reviewed=1, reencoded=1, reused=0,
                            valid_patches=2, updated_valid=2, total_patches=5120, min_valid=2, max_valid=2,
                            invalid_files=0, training_allowed=False, commit="fixture", version="v2", npz_bytes=1)

    def publish(self):
        self.mask["feature"] = self.row["sha256"]
        review = dict(version="v2", released=False, source_index="1"*64, review_archive="2"*64,
                      records=[self.mask])
        docs = {"candidates.json": self.index, "summary.json": self.summary, "config.json": self.index["config"],
                "support.json": self.support, "mask-review.json": review}
        data = {name: json.dumps(obj).encode() for name, obj in docs.items()}
        data["verify.py"] = b"raise RuntimeError"
        data["README.txt"] = b"fixture"
        data["FEATURES.sha256"] = f"{self.row['sha256']}  {self.row['path']}\n".encode()
        meta = "".join(f"{sha256(raw).hexdigest()}  {k}\n" for k, raw in data.items()).encode()
        self.pins.update(index_sha256=sha256(data["candidates.json"]).hexdigest(),
                         meta_sha256=sha256(meta).hexdigest())
        data["META.sha256"] = meta
        for name, raw in data.items():
            (self.root / name).write_bytes(raw)

    def make_frame(self, bad_grid=False):
        boxes = [(2, 4, 103, 81), (2, 4, 63, 51), (42, 4, 103, 51),
                 (2, 34, 63, 81), (42, 34, 103, 81)]
        arrays = fixtures.TestA2Cache.arrays(boxes)
        if bad_grid:
            arrays["coords"][4, 100] += 1
        path = self.cache / self.row["path"]
        np.savez_compressed(path, key=self.key, fold=1, cutoff=3, config_sha256=self.pins["config_sha256"],
                            weights_sha256=WEIGHT_SHA256, **arrays)
        self.summary["npz_bytes"] = path.stat().st_size
        self.row["sha256"] = sha256(path.read_bytes()).hexdigest()
        self.publish()
        return path

    def test_index_only_is_not_readback(self):
        self.publish()
        out = inspect(self.root, self.root, self.pins)
        self.assertEqual((out["mode"], out["npz_verified"], out["verified_valid_patches"]), ("index_only", 0, 0))
        self.assertEqual(out["declared"]["valid_patches"], 2)
        self.assertNotIn(self.key, json.dumps(out))
        with self.assertRaises(ValueError):
            inspect(self.root, self.root, self.pins, self.cache)

    def test_readback_does_not_release(self):
        self.make_frame()
        snapshot = {p: sha256(p.read_bytes()).digest() for p in self.root.rglob("*") if p.is_file()}
        out = inspect(self.root, self.root, self.pins, self.cache)
        self.assertEqual((out["mode"], out["npz_verified"], out["verified_valid_patches"]), ("npz_readback", 1, 2))
        self.assertFalse(any(v for k, v in out.items() if k.endswith("_allowed")))
        self.assertEqual(out["declared"]["ready"], 0)
        self.assertEqual(snapshot, {p: sha256(p.read_bytes()).digest() for p in self.root.rglob("*") if p.is_file()})
        with self.assertRaisesRegex(ValueError, "角色"):
            selected_entries(self.index, replace(self.scope, config=self.pins["config_sha256"]))

    def test_reject_malformed_before_any_npz_read(self):
        self.make_frame()
        original = deepcopy(self.row)
        with patch("src.defects.check_candidates._read_verified") as read:
            for change in (dict(status="ready"), dict(is_pilot=True), dict(role="inference"),
                           dict(path="../bad.npz"), dict(week="week_04"), dict(support=[]),
                           dict(support=original["support"]*2), dict(image_sha256="c"*64)):
                with self.subTest(change=list(change)), self.assertRaises(ValueError):
                    self.row.update(original, **change)
                    self.publish()
                    inspect(self.root, self.root, self.pins, self.cache)
            read.assert_not_called()

    def test_reject_changed_provenance_or_totals(self):
        for obj, k, value in [(self.index, "training_allowed", True), (self.mask, "human_review", False),
                              (self.mask, "reencoded", False), (self.mask, "old_mask", self.mask["mask"]),
                              (self.mask, "valid", True), (self.summary, "reused", 1),
                              (self.summary, "training_allowed", True), (self.support, next(iter(self.support)), {})]:
            old = obj[k]
            obj[k] = value
            self.publish()
            with self.subTest(key=k), self.assertRaises(ValueError):
                inspect(self.root, self.root, self.pins)
            obj[k] = old

    def test_reject_modified_pins_and_manifests(self):
        self.publish()
        for key in ("keys_sha256", "images_sha256", "index_sha256", "meta_sha256", "config_sha256"):
            with self.subTest(pin=key), self.assertRaises(ValueError):
                inspect(self.root, self.root, dict(self.pins, **{key: "0"*64}))
        (self.root / "FEATURES.sha256").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "摘要"):
            inspect(self.root, self.root, self.pins)

    def test_reject_bad_bytes_and_grid(self):
        path = self.make_frame(bad_grid=True)
        with self.assertRaisesRegex(ValueError, "坐标"):
            inspect(self.root, self.root, self.pins, self.cache)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "摘要"):
            inspect(self.root, self.root, self.pins, self.cache)

    def receipt(self, **changes):
        self.publish()
        doc = dict(schema="B-readback-v2", checked_utc="2024-01-01T10:00:01.123456+00:00", version="v2",
                   candidates_sha256=self.pins["index_sha256"], fold=1, cutoff=3, files=1, npz_bytes=1,
                   valid_patches=2, verified=True, status="review", training_allowed=False,
                   normal_bank_created=False, scoring_allowed=False, python="3.11.1", numpy="2.2.2")
        doc.update(changes)
        raw = json.dumps(doc).encode()
        path = self.root / "receipt.json"
        path.write_bytes(raw)
        return dict(receipt=path, receipt_sha256=sha256(raw).hexdigest())

    def test_delegated_report_is_not_local_read_or_release(self):
        with patch("src.defects.check_candidates._read_verified") as read:
            out = inspect(self.root, self.root, self.pins, **self.receipt())
            read.assert_not_called()
        self.assertEqual(out["mode"], "delegated_readback")
        self.assertEqual((out["npz_verified"], out["verified_valid_patches"]), (0, 0))
        self.assertEqual(out["server_receipt"]["files"], 1)
        self.assertEqual(out["server_receipt"]["valid_patches"], 2)
        for flag in ("training_allowed", "normal_bank_allowed", "scoring_allowed", "tuning_allowed"):
            self.assertIs(out[flag], False)
        self.assertNotIn(self.pins["index_sha256"], json.dumps(out))

    def test_receipt_requires_own_digest_and_no_cache(self):
        args = self.receipt()
        for kwargs in (dict(receipt=args["receipt"]), dict(receipt_sha256=args["receipt_sha256"]),
                       dict(args, receipt_sha256="a"*64), dict(args, cache=self.cache)):
            with self.assertRaises(ValueError):
                inspect(self.root, self.root, self.pins, **kwargs)
        args["receipt"].write_bytes(args["receipt"].read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "摘要"):
            inspect(self.root, self.root, self.pins, **args)

    def test_receipt_must_match_verified_manifest(self):
        for k, v in (("files", 2), ("valid_patches", 3), ("npz_bytes", 9), ("version", "v3"),
                     ("fold", 2), ("cutoff", 4), ("candidates_sha256", "1"*64), ("schema", "other"),
                     ("checked_utc", "2024-01-01"), ("checked_utc", "9999-12-31T00:00:00Z"), ("numpy", "")):
            with self.subTest(field=k), self.assertRaises(ValueError):
                inspect(self.root, self.root, self.pins, **self.receipt(**{k: v}))
        args = self.receipt()
        with self.assertRaisesRegex(ValueError, "正式冻结文件"):
            inspect(self.root, self.root, dict(self.pins, reconstructed_for_smoke=True), **args)

    def test_receipt_strict_types_and_no_permissions(self):
        for k, v in (("verified", 1), ("verified", False), ("files", True), ("fold", True),
                     ("valid_patches", 2.0), ("npz_bytes", 1.0), ("normal_bank_created", 0),
                     ("training_allowed", 0), ("training_allowed", True), ("scoring_allowed", True),
                     ("status", "ready"), ("release", True), ("tuning_allowed", False)):
            with self.subTest(field=k), self.assertRaises(ValueError):
                inspect(self.root, self.root, self.pins, **self.receipt(**{k: v}))
