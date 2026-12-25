import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from src.vision import a2_inner as gate
from src.vision import a2_inner_run as runner
from src.vision.a2_views import make_views


class InnerExecution(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        (self.root / "qc").mkdir()
        self.cfg = "a" * 64
        self.row = dict(fruit_id="9_12", week="week_02", role="inner_val",
                        support=["week_01__4_1"], image_sha256="b" * 64)
        keys = ["week_01__9_1", "week_01__4_1", "week_03__2_1"]
        self.frozen = dict(folds=[dict(support=keys, evaluation=[])],
                           items={k: dict(tree=t, role="support") for k, t in zip(keys, (9, 4, 2))})
        self.scope = SimpleNamespace(permitted={("9_12", "week_02"), ("9_12", "week_03")})

    def test_inner_support_role_time_and_order(self):
        job = gate.match_row(self.frozen, self.scope, self.row)
        self.assertEqual(job[2]["support"], ["week_01__4_1"])
        for change in (dict(role="inner_train"), dict(fruit_id="7_1"),
                       dict(support=[]), dict(support=["week_01__9_1"]),
                       dict(support=["week_03__2_1"]), dict(week="week_10"),
                       dict(week="week_03", support=["week_03__2_1", "week_01__4_1"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                gate.match_row(self.frozen, self.scope, dict(self.row, **change))

    def test_config_depends_on_actual_revision_and_asset_pins(self):
        spec = {k: "f"*64 for k in ("frozen_sha256", "groups_sha256", "scope_sha256", "assets_sha256",
                                     "images_sha256", "ordered_support_sha256", "key_role_sha256",
                                     "d_fold_sha256")}
        spec["policy_sha256"] = ["1"*64, "2"*64]
        def export(commit):
            return gate.documents(gate.ROOT, commit * 40, "3"*64, spec, {"jobs": []})
        initial = export("a")
        second = export("b")
        spec["assets_sha256"] = "c"*64
        third = export("b")
        self.assertEqual(len({d["request"]["output"] for d in (initial, second, third)}), 3)
        for d in (initial, second, third):
            self.assertEqual(gate.config_digest(d["dependencies"]), d["config"]["dependencies_sha256"])
            self.assertEqual(gate.config_digest(d["config"]), d["request"]["actual_config_sha256"])

    def test_prepared_is_never_a_grant(self):
        doc = {"schema": "B-H38-inner-W10-prepared-v1", "issued": False}
        path = self.root / "b.json"
        path.write_bytes(gate.canonical(doc))
        with self.assertRaises(ValueError):
            gate.check_grant(None, {})
        with self.assertRaises(ValueError):
            gate.pinned(path, "c"*64)
        with self.assertRaises(ValueError):
            gate.check_grant((path, gate.config_digest(doc)), self.docs())

    def docs(self):
        req = dict(fold=1, cutoff=10, inner_trees=[9], frames=405, purpose=gate.PURPOSE,
                   actual_config_sha256=self.cfg, actual_execution_revision="f"*40,
                   output="test", output_status="review", dependencies_sha256="d"*64,
                   plan_id="e"*64, approved=False, extraction_allowed=False)
        return dict(request=req, config=dict(allowlist_sha256="a"*64, groups_sha256="b"*64,
                                             frozen_sha256="c"*64))

    def test_grant_binds_every_field(self):
        docs = self.docs()
        req = docs["request"]
        doc = dict(req, schema="B-H38-inner-W10-grant-v1", issued=True,
                   approved=True, extraction_allowed=True, inner_extraction_allowed=True,
                   requires_new_segmentation=True, requires_fresh_features=True, refit_approved=False,
                   request_sha256=gate.config_digest(req),
                   **{k + "_allowed": False for k in gate.FORBIDDEN})
        path = self.root / "mock.json"
        for change in ({}, {"frames": 405.0}, {"training_allowed": True}, {"approved": 1},
                       {"output": "other"}, {"actual_config_sha256": "0"*64},
                       {"issued": False}, {"inner_trees": [6]}, {"extra": True}):
            proposed = dict(doc, **change)
            path.write_bytes(gate.canonical(proposed))
            approval = (path, gate.config_digest(proposed))
            if not change:
                gate.check_grant(approval, docs)
            else:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    gate.check_grant(approval, docs)

    def test_slot_and_space(self):
        end = int(time.time())+500
        high = 9 * 2**30
        runner.check_slot(end, high, high, 405)
        for args in [(None, high, high), (end+2000, high, high), (0, high, high),
                     (end, 1, high), (end, high, 1)]:
            with self.assertRaises(ValueError):
                runner.check_slot(*args, 405)

    @staticmethod
    def simulate(row):
        mask = np.zeros((48, 64), dtype=bool)
        mask[5:43, 10:54] = True
        mask[5:9, 10:14] = False
        raw = mask.copy()
        raw[0, 0] = True
        _, boxes, coords, coverage = make_views(Image.new("RGB", (64, 48)), mask)
        valid = coverage >= 0.5
        arrays = dict(boxes=boxes, coords=coords, coverage=coverage, valid=valid,
                      patches=np.zeros((5, 1024, 1024), np.float16),
                      global_cls=np.zeros(1024, np.float16), image_hw=np.array(mask.shape, np.int32))
        stats = dict(valid_patches=int(valid.sum()), global_valid=int(valid[0].sum()),
                     background_invariant=True, peak_mib=0, seconds=1)
        return raw, mask, arrays, stats

    def test_checkpoint_restore_readback_and_corruption(self):
        writer = Mock(side_effect=self.simulate)
        entry = runner.checkpoint(self.root, self.row, self.cfg, writer)
        self.assertEqual(entry["role"], "inner_val")
        self.assertEqual(entry["priority"], "single_support")
        # Simulate interruption before flat NPZ promotion.
        path = self.root / entry["path"]
        path.rename(self.root / "qc" / entry["key"] / path.name)
        self.assertEqual(entry, runner.checkpoint(self.root, self.row, self.cfg, writer))
        writer.assert_called_once()
        with self.assertRaises(ValueError):
            runner.checkpoint(self.root, dict(self.row, role="inner_train"), self.cfg, writer)
        with self.assertRaises(ValueError):
            runner.inspect_npz(self.root, self.row, "d"*64)
        runner.audit(self.root, [self.row], self.docs(), {"support_assets": {}})
        idx = json.loads((self.root / "candidates.json").read_bytes())
        self.assertEqual(idx["entries"][0]["status"], "review")
        self.assertFalse(idx["training_allowed"])
        with path.open("ab") as stream:
            stream.write(b"bad")
        with self.assertRaises(ValueError):
            runner.inspect_npz(self.root, self.row, self.cfg)

    def test_damaged_masks_and_existing_artefacts(self):
        with self.assertRaises(RuntimeError):
            runner.checkpoint(self.root, self.row, self.cfg, Mock(side_effect=RuntimeError))
        entry = runner.checkpoint(self.root, self.row, self.cfg, self.simulate)
        (self.root / "qc" / entry["key"] / "mask.png").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            runner.checkpoint(self.root, self.row, self.cfg, self.simulate)
        with self.assertRaises(ValueError):
            runner.publish(self.root / entry["path"], b"replacement")

    def test_readback_rejects_another_mask_geometry(self):
        def wrong(row):
            raw, mask, arrays, stats = self.simulate(row)
            mask[20:31, 20:31] = False
            raw[20:31, 20:31] = False
            return raw, mask, arrays, stats
        runner.checkpoint(self.root, self.row, self.cfg, wrong)
        with self.assertRaisesRegex(ValueError, "misaligned"):
            runner.inspect_npz(self.root, self.row, self.cfg)

    def test_eval_other_fold_does_not_default_to_first(self):
        row = dict(self.row, fold=5, role="eval", fruit_id="5_716", week="week_08")
        runner.checkpoint(self.root, row, self.cfg, self.simulate)
        docs = self.docs()
        docs["request"].update(role="eval", fold=5)
        with self.assertRaises(ValueError):
            runner.audit(self.root, [row], docs, {"fold": 3, "support_assets": {}})
        runner.audit(self.root, [row], docs, {"fold": 5, "support_assets": {}})
        idx = json.loads((self.root/"candidates.json").read_bytes())
        self.assertEqual((idx["fold"], idx["entries"][0]["fold"]), (5, 5))
        self.assertFalse(idx["evaluation_allowed"])

    def test_refresh_keeps_actual_fold_and_inner_tree(self):
        for fold, trees, role in ((3, [10], "inner_val"), (4, [], "train")):
            folder = self.root / str(fold)
            (folder / "qc").mkdir(parents=True)
            row = dict(self.row, fold=fold, fruit_id="10_12" if trees else "2_1", role=role)
            runner.checkpoint(folder, row, self.cfg, self.simulate)
            docs = self.docs()
            docs["request"].update(fold=fold, inner_trees=trees)
            docs["config"].update(inner_trees=trees)
            runner.audit(folder, [row], docs, {"fold": fold, "support_assets": {}})
            index = json.loads((folder / "candidates.json").read_bytes())
            self.assertEqual((index["fold"], index["inner_trees"]), (fold, trees))
            self.assertEqual(index["entries"][0]["role"], role)
            self.assertFalse(index["publication_allowed"])
