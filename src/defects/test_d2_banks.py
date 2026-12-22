"""Only fabricated rows and in-memory patch vectors. No private sources needed."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
from unittest.mock import patch

import numpy as np

from src.defects import d2_banks as db
from src.defects.bridge import WEIGHT_SHA256
from src.defects.d2_residuals import _plan, at_origin, export_residuals
from src.defects.refit_fixture import _frames, _write
from src.defects.subspace import Scope, fingerprint


class BankPlanTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name).resolve()
        self.plan, self.labels = d / "bank.json", d / "train.jsonl"
        pins = ("1"*64, "2"*64)
        permitted = {(f, f"week_{w:02d}") for f in ("1_1", "1_2", "2_1", "4_1", "5_1")
                     for w in range(1, 6)}
        self.held = frozenset(("7_1", f"week_{w:02d}") for w in (8, 9, 10))
        ctx = fingerprint([1, 10, "3"*64, "4"*64, list(pins)])
        self.scope = Scope(1, 10, "5"*64, frozenset({7, 3}), frozenset({"8_2"}),
                           frozenset(permitted), groups_sha256="3"*64, frozen_sha256="4"*64,
                           allowlist_sha256=ctx, policy_pins=pins, held_candidates=self.held)
        self.windows = [("1_1", 3), ("1_2", 3), ("2_1", 4), ("7_1", 10)]
        self.rows = [dict(fruit_id=f, week=w, stage=0, scratch=0, reviewed=True,
                          training_allowed=True, normal_eligible=True, normal_bank_allowed=True,
                          excluded_patches=[0]) for f, w in sorted(permitted)]
        self.cfg = dict(fold=1, residual_export_allowed=True, schema="b2-d2-banks-v1", seed=29, allowlist_sha256=ctx,
                        index_sha256="6"*64, normal_bank_allowed=True, training_allowed=True,
                        quality_reviewed=True, fold_isolation_checked=True, synthetic_bank=False,
                        windows=self.windows, evaluation_keys=sorted(self.held), evaluation_allowed=True,
                        inner_trees=[5], labels_sha256=_write(self.labels, self.rows))
        self.entries = {k:dict(key=k, normal_bank_allowed=k in permitted) for k in permitted | self.held}

    def run_plan(self, **changes):
        return db.build_banks(source=self.plan.parent, scope=self.scope,
                              plan_file=self.plan, plan_sha256=_write(self.plan, dict(self.cfg, **changes)),
                              labels_file=self.labels)

    def test_leave_tree_out_and_mask_before_fit(self):
        rng = np.random.default_rng(17)
        def frame(source, row, ctx):
            k = row["key"]
            self.assertIn(k, ctx.permitted)
            self.assertNotEqual(k[0], "5_1")
            x = rng.normal(size=(30, 24)).astype(np.float32)
            x[0] = np.nan  # explicitly excluded at quality review
            return x, None

        with patch.object(db, "_source", return_value=self.entries), \
                patch.object(db, "_read_verified", side_effect=frame):
            banks = self.run_plan()
        self.assertEqual(set(banks), set(self.windows))
        a = banks["1_1", 3]
        self.assertIs(a, banks["1_2", 3])
        self.assertEqual(a.members, {"2_1", "4_1"})
        self.assertEqual(a.audit["count"], 58)
        self.assertEqual(a.scope, at_origin(self.scope, 3))
        self.assertEqual(banks["2_1", 4].audit["normal_max_week"], 2)
        self.assertEqual(banks["7_1", 10].members, {"1_1", "1_2", "2_1", "4_1"})

    def test_missing_or_invalid_grant_before_source_read(self):
        with patch.object(db, "_source") as read:
            for change in [dict(normal_bank_allowed=1), dict(residual_export_allowed=1), dict(training_allowed=False), dict(fold=True),
                           dict(quality_reviewed=False), dict(seed=23), dict(synthetic_bank=True),
                           dict(seed=17), dict(seed=43), dict(seed=29.0),
                           dict(allowlist_sha256="7"*64), dict(labels_sha256="0"*64),
                           dict(inner_trees=[7]), dict(inner_trees=[True]), dict(inner_trees=[2,4,5]),
                           dict(windows=self.windows*2), dict(evaluation_allowed=False),
                           dict(evaluation_keys=[]), dict(evaluation_keys=sorted(self.held)*2),
                           dict(windows=self.windows+[("8_2", 5)]), dict(windows=[("1_1", 10)]),
                           dict(windows=[("7_1", 9)]), dict(windows=[("2_1", 6)])]:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    self.run_plan(**change)
            read.assert_not_called()

    def test_label_and_quality_fail_closed(self):
        with patch.object(db, "_source") as read:
            for change in [dict(reviewed=False), dict(normal_bank_allowed=False), dict(stage=1),
                           dict(scratch=1), dict(training_allowed=False), dict(excluded_patches=[-1]),
                           dict(excluded_patches=[1,1]), dict(excluded_patches=[True])]:
                rows = [dict(self.rows[0], **change)] + self.rows[1:]
                with self.subTest(change=change), self.assertRaises(ValueError):
                    self.run_plan(labels_sha256=_write(self.labels, rows))
            read.assert_not_called()

    def test_damaged_or_missing_input(self):
        with patch.object(db, "_source", return_value={}), patch.object(db, "_read_verified") as read:
            with self.assertRaises(ValueError):
                self.run_plan()
            read.assert_not_called()
        with patch.object(db, "_source", return_value=self.entries), \
                patch.object(db, "_read_verified", return_value=(np.ones((1, 24)), None)):
            with self.assertRaisesRegex(ValueError, "quality exclusion"):
                self.run_plan()

    def index(self, *, synthetic=False, status="ready"):
        s = self.scope
        cfg = dict(views=["full", "TL", "TR", "BL", "BR"], synthetic=synthetic,
                   groups_sha256=s.groups_sha256, frozen_sha256=s.frozen_sha256,
                   local_fraction=.6, image_size=512, patch_size=16, feature_dim=1024,
                   valid_min_fraction=.5, allowlist_sha256=s.allowlist_sha256,
                   support_policy="training_tree_other_fruit_through_query_week")
        self.scope = replace(s, config=fingerprint(cfg), support=frozenset({("6_500", "week_01")}))
        entries = [dict(fruit_id=f, week=w, status=status, is_pilot=False, sha256="7"*64,
                        role="eval" if (f, w) in self.held else "train", path=f"{w}__{f}.npz",
                        training_allowed=(f, w) not in self.held, evaluation_allowed=(f, w) in self.held,
                        normal_bank_allowed=(f, w) not in self.held,
                        support=[dict(fruit_id="6_500", week="week_01")])
                   for f,w in sorted(self.entries)]
        return _write(self.plan.parent / "index.json", dict(
            schema=1, config=cfg, config_sha256=self.scope.config, cutoff=10, fold=1,
            weights_sha256=WEIGHT_SHA256, groups_sha256=s.groups_sha256,
            training_allowed=not synthetic, entries=entries))

    def test_interface_only_and_review_indices_rejected(self):
        with patch.object(db, "_read_verified") as read:
            with self.assertRaisesRegex(ValueError, "来源"):
                self.run_plan(index_sha256=self.index(synthetic=True))
            with self.assertRaisesRegex(ValueError, "角色"):
                self.run_plan(index_sha256=self.index(status="review"))
            read.assert_not_called()
            read.side_effect = FileNotFoundError("mock read")
            with self.assertRaisesRegex(FileNotFoundError, "mock read"):
                self.run_plan(index_sha256=self.index())
            read.assert_called_once()

    def test_train_only_plan_requires_no_held_data(self):
        allowed = {k:self.entries[k] for k in self.scope.permitted}
        rng = np.random.default_rng(17)
        with patch.object(db, "_source", return_value=allowed), patch.object(
                db, "_read_verified", side_effect=lambda *_: (rng.normal(size=(31, 24)), None)):
            banks = self.run_plan(windows=self.windows[:-1], evaluation_keys=[], evaluation_allowed=False)
        self.assertEqual(set(banks), set(self.windows[:-1]))
        self.assertTrue(all(b.audit["through"] == t-2 for (_, t), b in banks.items()))

    def test_export_keeps_granted_source_windows_and_exclusions(self):
        rng = np.random.default_rng(17)
        with patch.object(db, "_source", return_value=self.entries), patch.object(
                db, "_read_verified", side_effect=lambda *_: (rng.normal(size=(31, 24)), None)):
            banks = self.run_plan()
        keys = self.windows
        pin = self.cfg["index_sha256"]
        def check(mapping, src=pin):
            return _plan(self.scope, self.entries, mapping, list(mapping), False, src)
        self.assertEqual(check(banks), (sorted(keys), 29))
        with self.assertRaises(ValueError):
            check(banks, "8"*64)
        with self.assertRaises(ValueError):
            check({k:banks[k] for k in keys[:-1]})
        for change in (dict(residual_export_allowed=False), dict(excluded_tree=2), dict(excluded_tree=True),
                       dict(plan_sha256="7"*64)):
            b = banks[keys[0]]
            with self.subTest(change=change), self.assertRaises(ValueError):
                check({**banks, keys[0]:replace(b, audit=dict(b.audit, **change))})

    def test_unplanned_or_unapproved_banks_cannot_export(self):
        rng = np.random.default_rng(17)
        with patch.object(db, "_source", return_value=self.entries), patch.object(
                db, "_read_verified", side_effect=lambda *_: (rng.normal(size=(31, 24)), None)):
            banks = self.run_plan()
        for missing in ("plan_sha256", "residual_export_allowed", "labels_sha256"):
            bare = {k:replace(b, audit={a:v for a,v in b.audit.items() if a != missing})
                    for k,b in banks.items()}
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                _plan(self.scope, self.entries, bare, self.windows, False, self.cfg["index_sha256"])
        for change in [dict(seed=17), dict(seed=43), dict(seed=100), dict(residual_export_allowed=False)]:
            bad = {k:replace(b, audit=dict(b.audit, **change)) for k,b in banks.items()}
            with self.subTest(change=change), self.assertRaises(ValueError):
                _plan(self.scope, self.entries, bad, self.windows, False, self.cfg["index_sha256"])

    def test_generated_vectors_to_separate_residuals_with_held_history(self):
        # Everything, including the release-shaped index, lives in the disposable fixture.
        self.index()
        root = self.plan.parent
        path = root / "index.json"
        info = json.loads(path.read_bytes())
        items = [(r["fruit_id"], r["week"], r["role"]) for r in info["entries"]]
        support = info["entries"][0]["support"]
        for row, generated in zip(info["entries"], _frames(root, self.scope.config, support, items, fold=1)):
            row.update(generated)
        pin = _write(path, info)
        windows = [("1_1", 5), ("7_1", 10)]
        banks = self.run_plan(index_sha256=pin, windows=windows, seed=29, inner_trees=[])
        out = root / "b2"
        note = export_residuals(source=root, index_sha256=pin, scope=self.scope, windows=windows,
                                banks=banks, version="unit-test-only", out=out, evaluation_keys=self.held)
        self.assertEqual(note, json.loads((out / "audit.json").read_bytes()))
        self.assertEqual((note["seed"], note["windows"], note["frames"]), (29, 2, 6))
        self.assertEqual(len(list(out.glob("*/*.npz"))), 6)
        self.assertTrue(all("7_1" not in b.members for b in banks.values()))
        for f, t in windows:
            name = f"week_{t:02d}__{f}.npz"
            with np.load(out / f"week_{t:02d}" / name) as z, np.load(root / name) as a:
                self.assertEqual(z["residual"].shape, (a["valid"].sum(), 1))
                np.testing.assert_array_equal(z["xy"], a["coords"][a["valid"]])
                self.assertLessEqual(int(z["normal_max_week"]), t - 2)

    def test_bank_denied_on_feature_even_if_label_is_approved(self):
        self.entries["2_1", "week_01"]["normal_bank_allowed"] = False
        with patch.object(db, "_source", return_value=self.entries), patch.object(db, "_read_verified") as read:
            with self.assertRaisesRegex(ValueError, "A2 frame not authorized"):
                self.run_plan()
            read.assert_not_called()
