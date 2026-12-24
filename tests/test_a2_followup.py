"""CPU-only synthetic review gates, fold identity and mixed-config checkpoints."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.vision import a2_followup as gate
from src.vision import a2_followup_run as run
from src.vision import a2_inner_run as inner


class FollowupTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root/"qc").mkdir()
        self.row = dict(fruit_id="6_1", week="week_02", role="inner_val",
                        image_sha256="a"*64, support=["week_01__5_2"], fold=2)

    def test_scope_and_digest_bound(self):
        req = dict(fold=2, approved=False, execution_job_sha256="a"*64, training_allowed=False)
        grant = gate.expected_grant(req)
        self.assertFalse(grant["reuse_allowed"])
        path = self.root/"grant.json"
        path.write_bytes(gate.canonical(grant))
        pair = path, gate.file_hash(path)
        gate.authorize(pair, req)
        for other in (dict(req, fold=3), dict(req, training_allowed=True),
                      dict(req, execution_job_sha256="b"*64)):
            with self.assertRaises(ValueError):
                gate.authorize(pair, other)
        for bad in (None, (path, "f"*64)):
            with self.assertRaises(ValueError):
                gate.authorize(bad, req)
        path.write_bytes(gate.canonical(req))
        with self.assertRaises(ValueError):
            gate.authorize((path, gate.file_hash(path)), req)

    def test_duplicate_frames(self):
        with self.assertRaises(ValueError):
            gate.by_key([self.row, dict(self.row, role="train")])

    def test_inner_no_future_or_validation_support(self):
        keys = ["week_02__6_2", "week_01__5_2", "week_03__1_1"]
        frozen = dict(items={k: dict(tree=int(k.split("__")[1][0]), role="support") for k in keys},
                      folds=[{}, dict(support=keys, evaluation=[])])
        info = gate.inspect_frame(frozen, 2, "6_1", "week_02", [9, 4])
        self.assertEqual(info, dict(role="inner_val", affected=True, support=[keys[1]]))
        with self.assertRaises(ValueError):
            gate.inspect_frame(frozen, 2, "9_1", "week_02", [9, 4])

    def test_export_binding(self):
        path = self.root/"export.zip"
        with ZipFile(path, "w") as z:
            z.writestr("masks/"+gate.key(self.row)+".png", b"one")
        job = dict(review_zip_sha256=gate.file_hash(path),
                   frames=[dict(self.row, target_mask_sha256=sha256(b"one").hexdigest())])
        self.assertEqual(list(run.confirmed(path, job).values()), [b"one"])
        job["frames"][0]["target_mask_sha256"] = sha256(b"two").hexdigest()
        with self.assertRaises(ValueError):
            run.confirmed(path, job)

    def fixture(self):
        mask = np.zeros((128, 128), dtype=bool)
        mask[12:100, 10:109] = True
        engine = Mock()
        engine.encode.return_value = np.ones((5, 1024, 1024), np.float16), np.ones(1024, np.float16)
        engine._torch.cuda.max_memory_allocated.return_value = 1024
        arrays, stats = run.encode_mask(engine, Image.new("RGB", (128, 128)), mask)
        return mask, arrays, stats

    def test_f2_checkpoint(self):
        mask, arrays, stats = self.fixture()
        writer = Mock(return_value=(mask, mask, arrays, stats))
        for _ in range(2):
            inner.checkpoint(self.root, self.row, "b"*64, writer)
        writer.assert_called_once()
        e, c = inner.inspect_npz(self.root, self.row, "b"*64)
        self.assertEqual(e["fold"], 2)
        self.assertEqual(c["valid_patches"], stats["valid_patches"])
        with self.assertRaises(ValueError):
            inner.inspect_npz(self.root, dict(self.row, fold=1), "b"*64)

    def test_f3_reuse_and_reencode(self):
        mask, arrays, stats = self.fixture()
        png = self.root/"mask.png"
        Image.fromarray(mask.astype("uint8")*255).save(png)
        blob = png.read_bytes()
        row = dict(self.row, fold=3, role="train")
        src = self.root/"source.npz"
        np.savez(src, **arrays, **inner.metadata(row, "a"*64))
        for changed in (True, False):
            folder = self.root/str(changed)
            (folder/"qc").mkdir(parents=True)
            old = inner.identity(row, "a"*64)
            old.update(sha256=gate.file_hash(src), stats=stats, valid_patches=stats["valid_patches"],
                       mask_sha256="d"*64 if changed else gate.file_hash(png))
            action = dict(target_mask_sha256=gate.file_hash(png), in_review_export=True,
                          action="reencode_pending" if changed else "reuse_pending")
            encoder = Mock(return_value=(arrays, stats))
            run.stage_frame(folder, old, action, "b"*64, src, blob, encoder)
            e, c = run.inspect_frame(folder, old, action, "b"*64)
            self.assertEqual(encoder.call_count, int(changed))
            self.assertEqual(e["fold"], 3)
            self.assertEqual(c["config_sha256"], ("b" if changed else "a")*64)
            if not changed:
                self.assertEqual(c["feature_sha256"], old["sha256"])

    def test_fold4_partial_review_is_not_full_human_confirmation(self):
        path = self.root/"review.zip"
        changed = dict(self.row, in_review_export=True, target_mask_sha256=sha256(b"new").hexdigest())
        same = dict(changed, fruit_id="6_2", in_review_export=False)
        with ZipFile(path, "x") as z:
            z.writestr("masks/week_02__6_1.png", b"new")
        job = dict(fold=4, frames=[same, changed], review_zip_sha256=gate.file_hash(path))
        self.assertEqual(run.confirmed(path, job), {"week_02__6_1": b"new"})
        self.assertFalse(gate.expected_grant({"fold": 4, "training_allowed": False})["training_allowed"])
        self.assertTrue(gate.expected_grant({"fold": 4})["reuse_allowed"])
