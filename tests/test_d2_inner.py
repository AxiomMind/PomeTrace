import hashlib
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from src.forecast.d2_a2 import A2Fold, ROOT, join_b2, checked_policy
from src.forecast.d2_data import fixtures
from src.forecast.d2_inner import run_models, split_inner, qc_report, residual_paths


def row(t):
    return dict(tree=t, fruit_id=f"{t}_1", origin="week_03",
                history=["week_01", "week_02", "week_03"],
                target_weeks=["week_04", "week_05", "week_06", "week_07"])


class Inner(unittest.TestCase):
    def test_refresh_needs_a_separate_development_release(self):
        cfg = dict(support_policy="ordered_other_fruit_no_held_inner_or_future", seed=17,
                   purpose="support_refresh_review_only", fold=1, cutoff=10, held=[7, 3], inner_trees=[9])
        idx = dict(config=cfg, purpose="d2_visual_source", status="ready", inner_trees=[9],
                   scoring_allowed=False, evaluation_allowed=False, quality_accepted=True,
                   time_verified=True, publication_allowed=True, training_allowed=True, synthetic=False)
        self.assertTrue(checked_policy(idx, 1, [7, 3], 9))
        for change in (dict(status="review"), dict(time_verified=False),
                       dict(evaluation_allowed=True), dict(synthetic=True),
                       dict(config=dict(cfg, inner_trees=[]))):
            self.assertFalse(checked_policy(dict(idx, **change), 1, [7, 3], 9))

    def test_residual_scope_excludes_query_validation_and_future(self):
        rows = [row(9), row(1)]
        keys = residual_paths(rows)
        self.assertEqual(len(keys), 6)
        plan = dict(residual_paths_sha256=hashlib.sha256(
            json.dumps(keys, separators=(",", ":")).encode()).hexdigest())
        bank = {("1_2", "week_01"), ("9_2", "week_01"), ("2_1", "week_02")}
        with self.assertRaisesRegex(ValueError, "Empty"):
            qc_report(rows, bank, plan)
        report = qc_report(rows, bank | {("2_1", "week_01")}, plan)
        self.assertEqual((report["groups"], report["memberships"]), (2, 3))
        with self.assertRaisesRegex(ValueError, "digest"):
            qc_report(rows, bank, dict(residual_paths_sha256="wrong"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            residual_paths(rows + rows)

    def test_frozen_policy_requires_approved_single_release(self):
        cfg = dict(support_policy="frozen_order_exclude_held_inner_same_fruit_and_future",
                   fold=1, cutoff=10, held=[7, 3], inner_trees=[9], version="inner405-single-v1",
                   purpose="inner_fixed_mask_review", mask_source="frozen_final_png")
        idx = dict(config=cfg, purpose="d2_visual_source", status="ready", inner_trees=[9],
                   scoring_allowed=False, evaluation_allowed=False, quality_accepted=True,
                   time_verified=True, publication_allowed=True, training_allowed=True)
        def accepted(index):
            return checked_policy(index, 1, [7, 3], 9)
        self.assertTrue(accepted(idx))
        self.assertFalse(checked_policy(idx, 1, [7, 3], None))
        for change in (dict(time_verified=False), dict(status="review"), dict(inner_trees=[9.0]),
                       dict(scoring_allowed=True), dict(quality_accepted=False),
                       dict(config=dict(cfg, fold=True)), dict(config=dict(cfg, version="mixed")),
                       dict(config=dict(cfg, support_policy="training_tree_other_fruit_through_query_week"))):
            with self.subTest(change=change):
                self.assertFalse(accepted(dict(idx, **change)))

    def test_partition(self):
        a, b = row(1), row(9)
        windows = [["1_1", 3], ["9_1", 3]]
        self.assertEqual(split_inner([a, b], windows, 9), ([a], [b]))
        for rows, keys in (([a, b], windows[:1]), ([a, b, b], windows + windows[1:]),
                           ([row(3), b], [["3_1", 3], ["9_1", 3]])):
            with self.assertRaises(ValueError):
                split_inner(rows, keys, 9)

    def test_inner_support_and_permissions(self):
        def sha(b):
            return hashlib.sha256(b).hexdigest()
        cfg = dict(support_policy="training_tree_other_fruit_through_query_week", inner_trees=[9])
        ref = dict(fruit_id="1_1", week="week_01")
        entry = dict(fruit_id="9_1", week="week_03", role="train", support=[ref],
                     status="ready", path="week_03__9_1.npz", sha256="dummy", is_pilot=False,
                     validation_allowed=True, training_allowed=False, normal_bank_allowed=False)
        idx = dict(schema=1, fold=1, cutoff=10, inner_trees=[9], training_allowed=True,
                   groups_sha256=sha((ROOT/"protocol/folds.json").read_bytes().replace(b"\r\n", b"\n")),
                   entries=[entry], config=cfg, weights_sha256="abc",
                   config_sha256=sha(json.dumps(cfg,sort_keys=True,separators=(",", ":")).encode()))
        with tempfile.TemporaryDirectory() as tmp:
            def load(inner=9):
                raw = json.dumps(idx).encode()
                (Path(tmp)/"index.json").write_bytes(raw)
                return A2Fold(Path(tmp), 1, sha(raw), for_training=True, inner_tree=inner)
            load()
            with self.assertRaises(ValueError):
                load(None)
            for k in ("training_allowed", "normal_bank_allowed", "validation_allowed"):
                entry[k] = not entry[k]
                with self.assertRaises(ValueError):
                    load()
                entry[k] = not entry[k]
            ref["fruit_id"] = "9_2"
            with self.assertRaises(ValueError):
                load()

    def test_bank_cutoff(self):
        xy = np.zeros((1, 4))
        def read(limit):
            buf = BytesIO()
            np.savez(buf, fold=1, origin="week_06", key="week_06__1_1", a2_sha256="abc",
                     residual=np.zeros((1, 1)), normal_max_week=limit, view_id=[0], cell=[0], xy=xy)
            return join_b2(buf.getvalue(), 1, "week_06", "week_06__1_1", "abc",
                           np.array([[True]]), xy, inner=True)
        read(4)
        with self.assertRaises(ValueError):
            read(5)

    def test_synthetic_inner_predictions(self):
        x = np.zeros((1, 3, 4), dtype=np.float32)
        parts = ([row(1)], [row(9)], fixtures([row(1)]), x, x, set(), "synthetic")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_models(parts, None, out, torch.device("cpu"), "synthetic")
            pins = json.loads((out/"inner_predictions.json").read_text())
            self.assertEqual(len(pins), 4)
            for name in pins:
                with np.load(out/name) as data:
                    self.assertEqual(data["fruit_id"].tolist(), ["9_1"])
                    self.assertEqual(data["prob"].shape, (1, 4, 3))
