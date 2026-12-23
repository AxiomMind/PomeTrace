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


class TestFirstPassIndex(unittest.TestCase):
    """A fresh extraction has automatic checks, without a mask revision log."""
    def setUp(self):
        f = fixtures.TestA2Cache()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.root = f.root.resolve()
        self.pins = dict(f.pins, policies=f.policies)
        self.file = self.root / "index.zip"
        self.approval = self.root / "approval.json"
        self.images = self.root / "image_index.jsonl"
        self.images.write_text(json.dumps(dict(fruit_id="1_7", week="week_03", path="fruit.jpg",
                                               readable=True, in_target_set=False)))
        self.row = dict(f.row, status="review", image_sha256="a"*64, valid_patches=2)
        s = f.scope()
        cfg = dict(f.config, commit="7"*40, allowlist_sha256=s.allowlist_sha256)
        self.index = dict(f.index, entries=[self.row], config=cfg, config_sha256=fingerprint(cfg),
                          allowlist_sha256=s.allowlist_sha256, frozen_sha256=s.frozen_sha256,
                          training_allowed=False)
        self.support = {f"{w}__{fruit}": dict(image_sha256="d"*64, mask_sha256="c"*64)
                        for fruit, w in s.support}
        keys = [r["week"]+"__"+r["fruit_id"] for r in f.row["support"]]
        inputs = dict(rows=[dict(fruit_id="1_7", week="week_03", image_sha256="a"*64, path="fruit.jpg")])
        self.state = dict(fold=1, cutoff=3, config=fingerprint(cfg), allowlist=s.allowlist_sha256,
                          inputs=fingerprint(inputs))
        self.grant = dict(schema="A2-extraction-v1", purpose="A2_feature_extraction_only", fold=1, cutoff=3,
                          config_sha256=fingerprint(cfg), frozen_sha256=s.frozen_sha256,
                          weights_sha256=WEIGHT_SHA256, groups_sha256=s.groups_sha256,
                          scope_sha256=s.allowlist_sha256, held=[7,3], policy_sha256=list(s.policy_pins),
                          keys_sha256=fingerprint(sorted(s.permitted)), images_sha256=fingerprint(
                              [["1_7", "week_03", "a"*64]]),
                          support_sha256=fingerprint(dict(refs=[["1_7", "week_03", keys]])),
                          support_references=len(keys), revision="7"*40, frames=1, fruits=1,
                          role="train", output_status="review", extraction_allowed=True, refit_approved=False)
        for name in ("training", "normal_bank", "tuning", "inference", "evaluation", "scoring",
                     "publication", "target_inference", "other_windows"):
            self.grant[name+"_allowed"] = False
        self.qc = dict(key="week_03__1_7", support_max_week="week_03", query_week="week_03",
                       bytes=10, feature_sha256="0"*64, mask_sha256="b"*64, mask_fraction=.5,
                       removed_fraction=.01, global_valid=1, valid_patches=2, total_patches=5120,
                       peak_mib=1, encode_peak_mib=1, seg_peak_mib=1, seconds=1,
                       encode_seconds=.1, seg_seconds=.5, boundary_mass=1,
                       background_invariant=True, revision=False)
        self.summary = dict(version="candidate-v1", status="review", manual_reviewed=0, fold=1, cutoff=3,
                            training_allowed=False, frames=1, fruits=1, support_references=len(keys),
                            peak_mib=1, valid_patches=2, npz_bytes=10,
                            timing=[dict(start=10, elapsed=2, completed=True)])

    def run_index(self, *, pin=None, original=None, extra=False, corrupt=False):
        from zipfile import ZipFile
        from src.defects.check_fold_index import inspect as check
        self.approval.write_text(json.dumps(self.grant))
        index = json.dumps(self.index).encode()
        h = sha256(index).hexdigest()
        raw = {"candidates.json": index, "checks.json": json.dumps(dict(index_sha256=h, rows=[self.qc])).encode(),
               "state.json": json.dumps(self.state).encode(), "support.json": json.dumps(self.support).encode(),
               "README.txt": b"test", "summary.json": json.dumps(dict(self.summary, source_sha256=h)).encode(),
               "FEATURES.sha256": ("0"*64+"  week_03__1_7.npz\r\n").encode()}
        meta = "".join(sha256(b).hexdigest()+"  "+k+"\r\n" for k,b in raw.items())
        if corrupt:
            raw["checks.json"] += b" "
        with ZipFile(self.file, "w") as z:
            for k, b in raw.items():
                z.writestr(k,b)
            z.writestr("META.sha256", meta)
            if extra:
                z.writestr("../unexpected", b"wrong")
        return check(self.file, pin or sha256(self.file.read_bytes()).hexdigest(), self.approval,
                     original or sha256(self.approval.read_bytes()).hexdigest(), self.pins, self.root, self.images)

    def test_index_only_including_crlf_digests(self):
        report = self.run_index()
        self.assertEqual((report["review"], report["ready"], report["npz_verified"]), (1, 0, 0))
        self.assertFalse(report["normal_bank_allowed"] or report["training_allowed"])

    def test_unbound_or_changed_metadata_rejected(self):
        for kwargs in (dict(pin="1"*64), dict(original="2"*64), dict(extra=True), dict(corrupt=True)):
            with self.subTest(args=kwargs), self.assertRaises(ValueError):
                self.run_index(**kwargs)

    def test_rehashed_but_inconsistent_documents(self):
        for obj, key, value in [(self.row,"status","ready"), (self.row,"image_sha256","7"*64),
                                (self.qc,"support_max_week","week_04"), (self.qc,"revision",True),
                                (self.qc,"feature_sha256","7"*64), (self.qc,"valid_patches",True),
                                (self.qc,"global_valid",0), (self.qc,"boundary_mass",float("nan")),
                                (self.grant,"held",[7,7]), (self.grant,"other_windows_allowed",True),
                                (self.grant,"support_sha256","e"*64), (self.summary,"manual_reviewed",False),
                                (self.summary,"frames",True), (self.state,"inputs","a"*64),
                                (self.support,next(iter(self.support)),{})]:
            old = obj[key]
            obj[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.run_index()
            obj[key] = old

    def test_unexpected_permission_and_independent_input_order(self):
        self.row["normal_bank_allowed"] = True
        with self.assertRaises(ValueError):
            self.run_index()
        del self.row["normal_bank_allowed"]
        self.images.write_text("")
        with self.assertRaises(ValueError):
            self.run_index()


class TestIncrementReview(unittest.TestCase):
    """Two fabricated keys exercise both the re-encode and the reuse paths."""

    def setUp(self):
        config = dict(commit="fixture")
        index = dict(fold=1, cutoff=3, config=config, config_sha256=fingerprint(config), entries=[])
        checks, rows, records = [], [], []
        for i, changed in enumerate((True, False), 1):
            week = f"week_{i:02d}"
            key = week + "__1_701"
            old, feature = fingerprint(["mask", key]), fingerprint(["feature", key])
            final = fingerprint(["revision", key]) if changed else old
            index["entries"].append(dict(path=key+".npz", week=week, sha256=feature))
            checks.append(dict(key=key, mask_sha256=old, feature_sha256=feature))
            rows.append(dict(key=key, original=old, final=final, feature=feature, changed=changed,
                             hand_edit=changed, status="review", query_week=week, time_verified=False,
                             human_basis="current", human_last=i))
            records.append(dict(key=key, old_mask=old, mask=final, old_feature=feature,
                                feature=fingerprint(["updated", key]) if changed else feature,
                                human_review=True, reencoded=changed))
        pin, archive = fingerprint(index), fingerprint(rows)
        docs = dict(candidates=index, checks=dict(index_sha256=pin, rows=checks))
        request = dict(fold=1, cutoff=3, baseline="fixture", config_sha256=index["config_sha256"],
                       source_sha256=pin, review_zip_sha256=archive, approved=False, status="review",
                       time_verified=False, pixel_changed=1, reuse_pending=1)
        self.args = dict(docs=docs, source_pin=pin, request=request, review=dict(source=archive, rows=rows))
        self.readback = dict(source_index=pin, review_archive=archive, released=False, records=records)

    def reject(self, *path, **changes):
        from src.defects.check_fold_index import reconcile_increment
        args = deepcopy(dict(self.args, readback=self.readback))
        item = args
        for key in path:
            item = item[key]
        item.update(changes)
        with self.subTest(path=path, changes=changes), self.assertRaises(ValueError):
            reconcile_increment(**args)

    def test_pending_and_readback_never_imply_release(self):
        from src.defects.check_fold_index import reconcile_increment
        pending = reconcile_increment(**self.args)
        self.assertFalse(pending["readback_metadata_checked"])
        self.assertEqual((pending["changed"], pending["reuse_pending"], pending["hand_edit"]), (1, 1, 1))
        self.assertNotEqual(pending["changed_sha256"], pending["reuse_sha256"])
        self.readback["records"].reverse()
        self.assertEqual(reconcile_increment(**self.args, readback=self.readback),
                         dict(pending, readback_metadata_checked=True, time_verified=False, ready=0))

    def test_changed_requires_reencoding_and_unchanged_preserves_cache(self):
        self.reject("readback", "records", 0, reencoded=False)
        self.reject("readback", "records", 0, feature=self.readback["records"][0]["old_feature"])
        self.reject("readback", "records", 1, feature="a"*64)
        self.reject("readback", "records", 1, reencoded=True)

    def test_stale_or_swapped_provenance(self):
        self.reject("request", config_sha256="a"*64)
        self.reject("review", "rows", 0, feature=self.args["review"]["rows"][1]["feature"])
        self.reject("review", "rows", 1, original="a"*64)
        self.reject("readback", review_archive="a"*64)
        self.reject("readback", "records", 0, mask="a"*64)

    def test_no_promoted_permissions_or_wrong_counts(self):
        self.reject("request", training_allowed=True)
        self.reject("review", "rows", 0, status="ready")
        self.reject("review", "rows", 1, scoring_allowed=True)
        self.reject("readback", released=True)
        self.reject("readback", released=None)
        self.reject("readback", "records", 0, training_allowed=True)
        self.reject("readback", "records", 0, status="ready")
        self.reject("readback", "records", 1, time_verified=True)
        self.reject("request", pixel_changed=True)
        self.reject("request", reuse_pending=1.0)

    def test_duplicate_or_incomplete_panel(self):
        self.reject("review", rows=self.args["review"]["rows"][:1]*2)
        self.reject("docs", "checks", rows=self.args["docs"]["checks"]["rows"][:1]*2)
        self.reject("readback", records=self.readback["records"][:1]*2)
        self.reject("readback", records=self.readback["records"][:1])

    def test_current_week_claim_must_match_and_stay_unverified(self):
        self.reject("request", time_verified=True)
        for change in (dict(time_verified=True), dict(query_week="week_02"), dict(human_last=True),
                       dict(human_basis="other"), dict(human_last=2)):
            self.reject("review", "rows", 0, **change)
