"""Synthetic-only checks for the inner-mask delta."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image

from src.vision import a2_inner_delta as gate
from src.vision import a2_inner_delta_run as run
from src.vision.a2_inner_run import metadata


class DeltaTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.dst = self.root/"v2"
        (self.dst/"qc").mkdir(parents=True)
        self.a, self.b = "a"*64, "b"*64
        self.row = dict(fruit_id="9_1", week="week_02", role="inner_val",
                        image_sha256="c"*64, support=["week_01__4_1"])
        self.old = gate.identity(self.row, self.a)
        self.old.update(mask_sha256="d"*64, sha256="e"*64)
        self.action = dict(self.row, source_mask_sha256="d"*64, target_mask_sha256="d"*64,
                           source_feature_sha256="e"*64, action="reuse_pending_dependency_check",
                           in_review_export=False)

    def test_support_and_role_guard(self):
        self.assertFalse(gate.frame_check(self.old, self.action, self.a))
        for ref in ("week_03__4_1", "week_01__9_2", "week_02__9_1", "week_01__7_1", "week_01__3_2"):
            row = dict(self.row, support=[ref])
            old = dict(self.old, **gate.identity(row, self.a))
            with self.assertRaises(ValueError):
                gate.frame_check(old, dict(self.action, support=[ref]), self.a)
        for fields in (dict(role="inner_train"), dict(image_sha256="0"*64),
                       dict(config_sha256=self.b), dict(sha256="0"*64), dict(mask_sha256="0"*64)):
            with self.assertRaises(ValueError):
                gate.frame_check(dict(self.old, **fields), self.action, self.a)

    def test_changed_mask_requires_review_and_correct_action(self):
        act = dict(self.action, target_mask_sha256="0"*64, action="reencode_pending")
        with self.assertRaises(ValueError):
            gate.frame_check(self.old, act, self.a)
        self.assertTrue(gate.frame_check(self.old, dict(act, in_review_export=True), self.a))
        with self.assertRaises(ValueError):
            gate.frame_check(self.old, dict(self.action, target_mask_sha256="0"*64), self.a)

    def test_grant_fail_closed(self):
        req = dict(approved=False, issued=False, execution_revision="a"*40, reuse_allowed=False)
        with self.assertRaises(ValueError):
            gate.check_grant(None, req)
        grant = dict(req, schema="B-H38-F1-delta39-grant-v1", approved=True, issued=True,
                     extraction_allowed=True, incremental_extraction_allowed=True,
                     inner_extraction_allowed=True, reuse_allowed=True,
                     execution_request_sha256=gate.config_digest(req),
                     **{k+"_allowed": False for k in gate.FORBIDDEN})
        path = self.root/"test.json"

        def verify(obj):
            b = gate.canonical(obj)
            path.write_bytes(b)
            gate.check_grant((path, sha256(b).hexdigest()), req)

        verify(grant)
        for obj in (req, dict(grant, issued=False), dict(grant, training_allowed=True),
                    dict(grant, reuse_allowed=False), dict(grant, execution_revision="b"*40),
                    dict(grant, execution_request_sha256="0"*64), dict(grant, extra=1)):
            with self.assertRaises(ValueError):
                verify(obj)

    def fixture(self, delta):
        size = (128, 128)
        mask = np.zeros(size, dtype=bool)
        mask[12:100, 10:109] = True
        png = self.root/"mask.png"
        Image.fromarray(mask.astype("uint8")*255).save(png)
        blob = png.read_bytes()
        pin = sha256(blob).hexdigest()
        engine = Mock()
        engine._torch.cuda.max_memory_allocated.return_value = 100
        engine.encode.return_value = (np.ones((5, 1024, 1024), np.float16), np.ones(1024, np.float16))
        arrays, stats = run.encode_mask(engine, Image.new("RGB", size, "red"), mask)
        engine.predict.assert_not_called()
        src = self.root/"source.npz"
        np.savez(src, **arrays, **metadata(self.row, self.a))
        original = run.file_hash(src)
        self.old.update(stats=stats, valid_patches=stats["valid_patches"], sha256=original)
        self.action.update(source_feature_sha256=original, target_mask_sha256=pin)
        if delta:
            self.action.update(action="reencode_pending", in_review_export=True)
        else:
            self.action["source_mask_sha256"] = self.old["mask_sha256"] = pin
        cb = Mock(return_value=(arrays, stats))
        return src, blob, cb

    def exercise(self, delta):
        src, blob, cb = self.fixture(delta)
        args = (self.dst, self.old, self.action, self.b)
        run.stage_frame(*args, src, blob, cb)
        run.stage_frame(*args, src, blob, cb)
        e, qc = run.inspect_frame(*args)
        self.assertEqual(cb.call_count, int(delta))
        self.assertEqual(e["config_sha256"], self.b if delta else self.a)
        self.assertEqual(e["revision"], delta)
        self.assertEqual(e["human_reviewed"], delta)
        self.assertEqual(run.file_hash(src), self.old["sha256"])
        self.assertEqual(qc["feature_sha256"] == self.old["sha256"], not delta)
        with self.assertRaises(ValueError):
            run.stage_frame(*args, src, blob+b"x", cb)
        (self.dst/e["path"]).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            run.inspect_frame(*args)
        with self.assertRaises(ValueError):
            run.stage_frame(*args, src, blob, cb)

    def test_reuse_keeps_source_bytes(self):
        self.exercise(False)

    def test_reencode_and_restart(self):
        self.exercise(True)

    def test_duplicate_batch(self):
        with self.assertRaises(ValueError):
            gate.split([self.old]*405, {"frames": {self.old["key"]: self.action}}, self.a)

    def test_single_config_reencodes_even_when_mask_is_unchanged(self):
        src, blob, cb = self.fixture(False)
        self.old.update(revision=False)
        self.action.update(action="encode_frozen_mask", in_review_export=False)
        args = (self.dst, self.old, self.action, self.b)
        run.stage_frame(*args, src, blob, cb)
        run.stage_frame(*args, src, blob, cb)
        e, _ = run.inspect_frame(*args)
        self.assertEqual(cb.call_count, 1)
        self.assertFalse(e["revision"])
        self.assertEqual(e["config_sha256"], self.b)
        self.assertEqual(e["source_config_sha256"], self.a)
        self.assertEqual(e["origin"], "frozen_mask_encoding")
        self.assertEqual(run.file_hash(src), self.old["sha256"])
        with self.assertRaises(ValueError):
            run.provenance(self.old, dict(self.action, target_mask_sha256="0"*64), self.b)
