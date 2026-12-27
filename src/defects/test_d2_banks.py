"""Only fabricated rows and in-memory patch vectors. No private sources needed."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
from unittest.mock import patch

import numpy as np

from src.defects import d2_banks as db
from src.defects import fold_cpu
from src.defects.bridge import WEIGHT_SHA256, _read_verified
from src.defects.test_d2_residuals import release_fixture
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
        self.entries = {k:dict(key=k, support=[], normal_bank_allowed=k in permitted) for k in permitted | self.held}

    def run_plan(self, *, cache_mib=0, **changes):
        return db.build_banks(source=self.plan.parent, scope=self.scope, cache_mib=cache_mib,
                              plan_file=self.plan, plan_sha256=_write(self.plan, dict(self.cfg, **changes)),
                              labels_file=self.labels)

    def test_cpu_plan_requires_fold_specific_use_and_excludes_outer_evaluation(self):
        bound = replace(self.scope, fold=2)
        order = dict(inner_trees=[6], development_filter={"withheld_fruits": ["4_1"]})
        plan = dict(self.cfg, **order, fold=2, schema="b2-d2-banks-v2",
                    evaluation_keys=[], evaluation_allowed=False, windows=self.windows[:-1])
        fold_cpu.check_plan(plan, 2, order, bound)
        for change in (dict(fold=1), dict(approved=False), dict(normal_bank_allowed=1),
                       dict(status="pending"), dict(status="review"), dict(synthetic=True),
                       dict(residual_export_allowed=False), dict(evaluation_keys=sorted(self.held)),
                       dict(scoring_allowed=True), dict(inner_trees=[9]), dict(development_filter={})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                fold_cpu.check_plan(dict(plan, **change), 2, order, bound)

    def test_visual_hold_filters_histories_and_bank_members_without_changing_scope(self):
        before = self.scope.permitted
        windows = [("1_1", 3), ("1_1", 4), ("2_1", 4), ("5_1", 4)]
        held = ("1_1", "week_02")
        def schedule(exclusions):
            return db.development_schedule(self.scope, windows, before, inner_trees=[5],
                                           excluded_frames=exclusions)
        result = schedule([held])
        self.assertEqual(result["removed"], windows[:2])
        self.assertEqual(result["windows"], windows[2:])
        self.assertEqual(len(result["residual_paths"]), 6)
        self.assertIn("week_04/week_02__5_1.npz", result["residual_paths"])
        self.assertEqual([g["exclude"] for g in result["groups"]], [2, 5])
        self.assertNotIn(held, result["required"])
        self.assertIn(held, self.scope.permitted)
        self.assertIn(("1_1", "week_01"), result["normal"])
        self.assertFalse(any(f == "5_1" for f, w in result["normal"]))
        for exclusions in ([held, held], [("7_1", "week_09")], list(before)):
            with self.assertRaises(ValueError):
                schedule(exclusions)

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
        out = self.plan.parent / "banks"
        index = db.save_banks(banks, out)
        self.assertEqual(len(index["groups"]), 3)
        v = index["windows"]["week_03/1_1"]
        self.assertEqual(v, index["windows"]["week_03/1_2"])
        with np.load(out/index["groups"][v]["file"], allow_pickle=False) as saved:
            self.assertEqual(set(saved.files), {"mean", "axes", "members"})
            np.testing.assert_array_equal(saved["axes"], a.axes)
            np.testing.assert_array_equal(saved["mean"], a.mean)
        with self.assertRaises(ValueError):
            db.save_banks(banks, out)

        args = dict(source=self.plan.parent, scope=self.scope, plan_file=self.plan,
                    plan_sha256=a.audit["plan_sha256"], labels_file=self.labels, bank_dir=out,
                    bank_index_sha256=sha256((out/"index.json").read_bytes()).hexdigest())
        with patch.object(db, "_source", return_value=self.entries), \
                patch.object(db, "_read_verified", side_effect=AssertionError), \
                patch.object(db, "fit_normal", side_effect=AssertionError):
            loaded = db.load_banks(**args)
            self.assertEqual(loaded.keys(), banks.keys())
            self.assertIs(loaded["1_1", 3], loaded["1_2", 3])
            for key, bank in banks.items():
                saved = loaded[key]
                self.assertEqual((saved.scope, saved.audit, saved.members), (bank.scope, bank.audit, bank.members))
                np.testing.assert_array_equal(saved.axes, bank.axes)
                np.testing.assert_array_equal(saved.mean, bank.mean)
            with patch.dict(self.entries["2_1", "week_01"], revision=2), self.assertRaises(ValueError):
                db.load_banks(**args)
            (out / index["groups"][v]["file"]).write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                db.load_banks(**args)

    def test_published_exclusions_cannot_be_dropped_by_bank_labels(self):
        with patch.object(db, "_source", return_value=self.entries), patch.object(db, "_read_verified") as read:
            for exclusions in ([0, 1], [False], [0, 0], None):
                self.entries[("2_1", "week_01")]["excluded_patches"] = exclusions
                with self.subTest(exclusions=exclusions), self.assertRaisesRegex(ValueError, "Published patch"):
                    self.run_plan()
            read.assert_not_called()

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
        return _write(self.plan.parent / "index.json", release_fixture(dict(
            schema=1, config=cfg, config_sha256=self.scope.config, cutoff=10, fold=1,
            weights_sha256=WEIGHT_SHA256, groups_sha256=s.groups_sha256,
            training_allowed=not synthetic, entries=entries), self.scope))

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
                       dict(plan_sha256="7"*64), dict(inner_trees=[True]), dict(inner_trees=[2]),
                       dict(inner_trees=[6]), dict(inner_trees=[5,5])):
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
        pin = _write(path, release_fixture(info, self.scope))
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

    def test_frame_restriction_applies_to_export_history_only(self):
        with patch.object(db, "_source", return_value=self.entries), patch.object(db, "_read_verified") as read:
            self.entries["4_1", "week_01"]["residual_export_allowed"] = False
            self.version_report()
            self.entries["1_1", "week_02"]["residual_export_allowed"] = False
            with self.assertRaisesRegex(ValueError, "History frame forbids"):
                self.run_plan()
            self.version_report(residual_export_allowed=False)
            read.assert_not_called()

    def test_bank_denied_on_feature_even_if_label_is_approved(self):
        self.entries["2_1", "week_01"]["normal_bank_allowed"] = False
        with patch.object(db, "_source", return_value=self.entries), patch.object(db, "_read_verified") as read:
            with self.assertRaisesRegex(ValueError, "A2 frame not authorized"):
                self.run_plan()
            read.assert_not_called()

    def test_missing_or_drifted_release_rejected_before_arrays(self):
        self.index()
        path = self.plan.parent / "index.json"
        raw = path.read_bytes()
        with patch.object(db, "_read_verified") as read:
            for change in [lambda d: d.pop("purpose"), lambda d: d.pop("provenance"),
                           lambda d: d.update(normal_bank_allowed=False),
                           lambda d: d.update(residual_export_allowed=False),
                           lambda d: d["entries"].pop(0),
                           lambda d: d["provenance"]["train"].pop("quality_sha256"),
                           lambda d: d.update(scoring_allowed=True),
                           lambda d: d.update(frozen_sha256="e"*64),
                           lambda d: d["entries"][0].update(mask_sha256="d"*64),
                           lambda d: d["entries"][0].update(valid_patches=True),
                           lambda d: d["entries"][0].pop("evidence"),
                           lambda d: d["entries"][0].update(scoring_allowed=True),
                           lambda d: d["entries"][0].update(evidence_sha256="9"*64)]:
                doc = json.loads(raw)
                change(doc)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    self.run_plan(index_sha256=_write(path, doc))
            read.assert_not_called()

    def test_revision_chain_cannot_borrow_future_evidence(self):
        self.index()
        path = self.plan.parent / "index.json"
        doc = json.loads(path.read_bytes())
        row = doc["entries"][0]
        proof = row["evidence"]
        proof["revised"] = True
        basis = dict(max_week=1, verified=True, basis_sha256="a"*64)
        row["revision_chain_sha256"] = basis["basis_sha256"]

        def verify():
            row["evidence_sha256"] = fingerprint(proof)
            return db._source(path.parent, _write(path, doc), self.scope, False, self.held)
        with self.assertRaises(ValueError):
            verify()
        for change in [dict(max_week=2), dict(max_week=True), dict(verified=1), dict(basis_sha256="b"*64)]:
            proof["inputs"]["revision"] = dict(basis, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify()
        proof["inputs"]["revision"] = basis
        self.assertEqual(len(verify()), len(self.entries))
        proof["support_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            verify()

    def test_exclusion_counts_are_exact_integers(self):
        self.index()
        path = self.plan.parent / "index.json"
        doc = json.loads(path.read_bytes())
        omitted = doc["entries"].pop(0)
        audit = doc["provenance"]["train"]
        audit["excluded"] = [dict(fruit_id=omitted["fruit_id"], week=omitted["week"], reason="bad_mask")]
        for n in [True, 1.0, 0, 2]:
            audit["counts"] = {"bad_mask": n}
            with self.assertRaises(ValueError):
                db._source(path.parent, _write(path, doc), self.scope, False, self.held)
        audit["counts"] = {"bad_mask": 1}
        rows = db._source(path.parent, _write(path, doc), self.scope, False, self.held)
        self.assertEqual(len(rows), len(self.entries)-1)

    def test_inner_tree_support_on_bank_or_query_cannot_reach_fit(self):
        with patch.object(db, "_read_verified") as read:
            with self.assertRaisesRegex(ValueError, "支持图使用"):
                self.run_plan(index_sha256=self.index(), inner_trees=[6])
            with patch.object(db, "_source", return_value=self.entries):
                for key in [("4_1", "week_01"), ("7_1", "week_09")]:
                    self.entries[key]["support"] = [dict(fruit_id="5_14", week="week_01")]
                    with self.assertRaisesRegex(ValueError, "支持图使用"):
                        self.run_plan()
                    self.entries[key]["support"] = []
            read.assert_not_called()

    def inner_source(self):
        self.index()
        path = self.plan.parent / "index.json"
        doc = json.loads(path.read_bytes())
        doc["entries"] = [row for row in doc["entries"] if row["role"] == "train"]
        doc["config"]["inner_trees"] = [5]
        doc["config_sha256"] = fingerprint(doc["config"])
        support = self.scope.support | {("5_501", "week_01")}
        self.scope = replace(self.scope, config=doc["config_sha256"], support=support)
        return path, release_fixture(doc, self.scope)

    def test_inner_release_binds_full_remaining_support_and_split(self):
        from src.defects.d2_residuals import inspect_release
        path, doc = self.inner_source()
        pin = _write(path, doc)
        args = dict(source=path.parent, index_sha256=pin, scope=self.scope)
        self.assertEqual(inspect_release(**args, inner_trees=[5])["support_conflicts"], 0)
        for trees in ([], [6], [5, 6], [5, 5], [5.0]):
            with self.subTest(trees=trees), self.assertRaises(ValueError):
                inspect_release(**args, inner_trees=trees)
        with self.assertRaises(ValueError):
            inspect_release(**args, inner_trees=[5], evaluation_keys=self.held)
        with self.assertRaises(ValueError):
            inspect_release(**dict(args, scope=replace(self.scope, support=self.scope.support |
                            {("8_501", "week_01")})), inner_trees=[5])
        doc["entries"][0]["support"].append(dict(fruit_id="5_501", week="week_01"))
        args["index_sha256"] = _write(path, release_fixture(doc, self.scope))
        with self.assertRaises(ValueError):
            inspect_release(**args, inner_trees=[5])

    def test_inner_release_cannot_reuse_outer_arrays_by_changing_index(self):
        path, doc = self.inner_source()
        outer = dict(doc["config"])
        outer.pop("inner_trees")
        row = doc["entries"][0]
        key = row["fruit_id"], row["week"], row["role"]
        row.update(next(_frames(path.parent, fingerprint(outer), row["support"], [key], fold=1)))
        pin = _write(path, release_fixture(doc, self.scope))
        entries = db._source(path.parent, pin, self.scope, False, set(), inner_trees=[5])
        with self.assertRaisesRegex(ValueError, "帧版本"):
            _read_verified(path.parent, entries[key[:2]], self.scope)

    def test_inner_bank_residual_and_patch_review_round_trip(self):
        from src.defects.patch_review import export_patch_review
        from hashlib import sha256
        path, doc = self.inner_source()
        root = path.parent
        keys = [(r["fruit_id"], r["week"], r["role"]) for r in doc["entries"]]
        support = doc["entries"][0]["support"]
        for row, payload in zip(doc["entries"], _frames(root, self.scope.config, support, keys, fold=1)):
            row.update(payload)
        pin = _write(path, release_fixture(doc, self.scope))
        windows = [("5_1", 5), ("1_1", 5)]
        banks = self.run_plan(index_sha256=pin, windows=windows, inner_trees=[5],
                              evaluation_allowed=False, evaluation_keys=[])
        self.assertTrue(all("5_1" not in b.members for b in banks.values()))
        residuals = root / "b2"
        common = dict(source=root, index_sha256=pin, scope=self.scope)
        note = export_residuals(**common, windows=windows, banks=banks, version="example", out=residuals)
        self.assertEqual((note["inner_trees"], note["frames"]), ([5], 6))
        audit = sha256((residuals / "audit.json").read_bytes()).hexdigest()
        with TemporaryDirectory() as d:
            out = Path(d).resolve() / "qc"
            result = export_patch_review(**common, residuals=residuals, audit_sha256=audit,
                                         fruit_id="5_1", week="week_05", origin=5, out=out)
            self.assertGreater(result["valid"], 0)
            self.assertFalse(result["scoring_allowed"])

    def test_released_valid_count_rechecked_on_disk(self):
        self.index()
        root = self.plan.parent
        item = json.loads((root / "index.json").read_bytes())["entries"][0]
        key = (item["fruit_id"], item["week"], "train")
        item.update(next(_frames(root, self.scope.config, item["support"], [key], fold=1)))
        with self.assertRaisesRegex(ValueError, "图块"):
            _read_verified(root, dict(item, valid_patches=4), self.scope)

    def test_release_preflight_is_metadata_only_by_default(self):
        from src.defects.d2_residuals import inspect_release
        pin = self.index()
        args = dict(source=self.plan.parent, index_sha256=pin, scope=self.scope)
        with patch("src.defects.d2_residuals._read_verified") as read:
            with self.assertRaises(ValueError):
                inspect_release(**args)
            args.update(evaluation_keys=self.held)
            info = inspect_release(**args, inner_trees=[6])
            self.assertTrue(info["verification_only"])
            self.assertEqual((info["train"], info["evaluation"]), (25, 3))
            self.assertEqual((info["npz_verified"], info["support_conflicts"]), (0, 28))
            for inner in ([6], [True], [5, 5], [7], [5]):
                with self.assertRaises(ValueError):
                    inspect_release(**args, inner_trees=inner, read_arrays=True)
            read.assert_not_called()

    def test_release_preflight_checks_all_files_and_rejects_extras(self):
        from src.defects.d2_residuals import inspect_release
        self.index()
        root = self.plan.parent
        path = root / "index.json"
        doc = json.loads(path.read_bytes())
        keys = [(r["fruit_id"], r["week"], r["role"]) for r in doc["entries"]]
        support = doc["entries"][0]["support"]
        for row, payload in zip(doc["entries"], _frames(root, self.scope.config, support, keys, fold=1)):
            row.update(payload)
        pin = _write(path, release_fixture(doc, self.scope))
        args = dict(source=root, index_sha256=pin, scope=self.scope, read_arrays=True,
                    evaluation_keys=self.held, inner_trees=[5])
        info = inspect_release(**args)
        self.assertEqual(info["npz_verified"], len(keys))
        self.assertEqual(info["verified_valid_patches"], sum(3+i%3 for i in range(len(keys))))
        (root / "stray.npz").touch()
        with self.assertRaisesRegex(ValueError, "多余"):
            inspect_release(**args)

    def test_bounded_reuse_preserves_sampling_space_and_residuals(self):
        self.index()
        root = self.plan.parent
        path = root / "index.json"
        doc = json.loads(path.read_bytes())
        keys = [(r["fruit_id"], r["week"], r["role"]) for r in doc["entries"]]
        support = doc["entries"][0]["support"]
        for row, payload in zip(doc["entries"], _frames(root, self.scope.config, support, keys, fold=1)):
            row.update(payload)
        pin = _write(path, release_fixture(doc, self.scope))
        windows = [("1_1", 5), ("2_1", 5), ("7_1", 10)]
        args = dict(index_sha256=pin, windows=windows, seed=29, inner_trees=[])
        with patch.object(db, "_read_verified", wraps=_read_verified) as read:
            cold = self.run_plan(**args)
            cold_calls = read.call_count
            read.reset_mock()
            warm = self.run_plan(cache_mib=1, **args)
            self.assertEqual(read.call_count, len(self.scope.permitted))
            self.assertLess(read.call_count, cold_calls)
        query = np.random.default_rng(43).normal(size=(8, 1024)).astype(np.float32)
        for key in windows:
            a, b = cold[key], warm[key]
            self.assertEqual(a.audit, b.audit)
            np.testing.assert_array_equal(a.mean, b.mean)
            np.testing.assert_array_equal(a.axes, b.axes)
            params = dict(fruit_id=key[0], week=f"week_{key[1]:02d}", fold=1, origin=key[1],
                          config=self.scope.config)
            np.testing.assert_array_equal(a.residual(query, **params), b.residual(query, **params))
        # A second call has to re-read the source, even for the same approved index.
        (root / doc["entries"][0]["path"]).write_bytes(b"bad frame")
        with self.assertRaisesRegex(ValueError, "摘要"):
            self.run_plan(cache_mib=1, **args)

    def test_bad_memory_budget_rejected_without_opening_index(self):
        with patch.object(db, "_source") as read:
            for amount in (True, -1, 0.5, "100"):
                with self.assertRaises(ValueError):
                    self.run_plan(cache_mib=amount)
            read.assert_not_called()

    def test_too_large_frames_are_read_again_not_dropped(self):
        rng = np.random.default_rng(17)
        arrays = {k:rng.normal(size=(1500, 96)).astype(np.float64) for k in self.scope.permitted}
        with patch.object(db, "_source", return_value=self.entries), patch.object(
                db, "_read_verified", side_effect=lambda _, row, scope: (arrays[row["key"]], None)) as read:
            first = self.run_plan(cache_mib=0)
            expected = read.call_count
            read.reset_mock()
            second = self.run_plan(cache_mib=1)
            self.assertEqual(read.call_count, expected)
            self.assertEqual([b.audit for b in first.values()], [b.audit for b in second.values()])

    def filtered_plan(self):
        retained = sorted(k for k in self.scope.permitted if k[0] != "4_1")
        selection = dict(withheld_fruits=["4_1"], keys_sha256=fingerprint(retained))
        labels = [r for r in self.rows if r["fruit_id"] != "4_1"]
        return dict(schema="b2-d2-banks-v2", development_filter=selection,
                    labels_sha256=_write(self.labels, labels))

    def test_whole_fruit_hold_keeps_original_release_and_held_role(self):
        args = self.filtered_plan()
        self.index()
        path = self.plan.parent / "index.json"
        source = json.loads(path.read_text())
        ledger = source["provenance"]["train"]
        ledger["excluded"] = [dict(fruit_id=f, week=w, reason="not_authorized")
                              for f, w in sorted(self.scope.permitted) if f == "4_1"]
        ledger["counts"] = {"not_authorized": 5}
        source["entries"] = [r for r in source["entries"] if r["fruit_id"] != "4_1"]
        args["index_sha256"] = _write(path, source)
        rng = np.random.default_rng(29)

        def frame(root, row, scope):
            self.assertNotIn(row["fruit_id"], {"4_1", "7_1"})
            self.assertEqual(scope, self.scope)
            return rng.normal(size=(33, 24)), None

        with patch.object(db, "_read_verified", side_effect=frame):
            banks = self.run_plan(**args)
        self.assertIn(("7_1", 10), banks)
        self.assertIn(("4_1", "week_01"), self.scope.permitted)
        self.assertTrue(all("4_1" not in b.members for b in banks.values()))
        entries = {(r["fruit_id"], r["week"]):r for r in source["entries"]}
        def verify(mapping):
            return _plan(self.scope, entries, mapping, self.windows, False, args["index_sha256"])
        self.assertEqual(verify(banks), (sorted(self.windows), 29))
        key = self.windows[-1]
        bank = banks[key]
        for altered in (replace(bank, members=bank.members | {"4_1"}),
                        replace(bank, audit={k:v for k,v in bank.audit.items() if k != "development_filter"})):
            with self.assertRaisesRegex(ValueError, "暂扣"):
                verify({**banks, key:altered})

    def test_missing_duplicate_unknown_or_forged_hold_rejected(self):
        args = self.filtered_plan()
        selection = args["development_filter"]
        with patch.object(db, "_source") as read:
            for ids in [[], "4_1", [False], ["4_1", "4_1"], ["4_1", "7_1"], ["8_2"],
                        ["1_1", "1_2", "2_1", "4_1", "5_1"]]:
                with self.subTest(ids=ids), self.assertRaises(ValueError):
                    self.run_plan(**{**args, "development_filter":dict(selection, withheld_fruits=ids)})
            for change in [dict(schema="b2-d2-banks-v1"), dict(development_filter=None),
                           dict(development_filter=dict(selection, keys_sha256="1"*64)),
                           dict(development_filter=dict(selection, extra=True)),
                           dict(windows=self.windows+[("4_1", 3)]), dict(evaluation_allowed=False)]:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    self.run_plan(**{**args, **change})
            read.assert_not_called()

    def test_filtered_labels_require_every_retained_week_and_current_approval(self):
        args = self.filtered_plan()
        keep = [r for r in self.rows if r["fruit_id"] != "4_1"]
        with patch.object(db, "_source") as read:
            for rows in [self.rows, keep[:-1], keep+[keep[0]], [dict(keep[0], reviewed=False)]+keep[1:]]:
                with self.assertRaises(ValueError):
                    self.run_plan(**{**args, "labels_sha256":_write(self.labels, rows)})
            read.assert_not_called()

    def test_filtered_release_rejects_exposure_before_array_read(self):
        args = self.filtered_plan()
        keep = {k:r for k,r in self.entries.items() if k[0] != "4_1"}
        k = next(iter(keep))
        bad_support = {**keep, k:dict(keep[k], support=[dict(fruit_id="4_1", week="week_01")])}
        for entries in (self.entries, bad_support):
            with patch.object(db, "_source", return_value=entries), patch.object(db, "_read_verified") as read:
                with self.assertRaisesRegex(ValueError, "暂扣"):
                    self.run_plan(**args)
                read.assert_not_called()

    def version_report(self, **changes):
        return db.inspect_bank_versions(
            source=self.plan.parent, scope=self.scope, plan_file=self.plan, labels_file=self.labels,
            plan_sha256=_write(self.plan, dict(self.cfg, **changes)))

    def test_bank_versions_checked_before_npz_and_fit(self):
        pin = self.index()
        with patch.object(db, "_read_verified") as read, patch.object(db, "fit_normal") as fit:
            report = self.version_report(index_sha256=pin)
            digest = report["bank_versions_sha256"]
            self.assertEqual(len(report["windows"]), len(self.windows))
            self.assertEqual(len(report["groups"]), 3)
            self.assertEqual(self.version_report(index_sha256=pin, bank_versions_sha256=digest), report)
            for bad in ("0"*64, None, True):
                with self.assertRaisesRegex(ValueError, "dependency version"):
                    self.run_plan(index_sha256=pin, bank_versions_sha256=bad)
            read.assert_not_called()
            fit.assert_not_called()

    def test_mixed_config_cannot_borrow_ready_release(self):
        self.index()
        path = self.plan.parent / "index.json"
        doc = json.loads(path.read_text())
        doc["entries"][0]["config_sha256"] = "8"*64
        with patch.object(db, "_read_verified") as read, self.assertRaisesRegex(ValueError, "configuration"):
            self.run_plan(index_sha256=_write(path, doc))
        read.assert_not_called()

    def test_bank_only_change_propagates_to_dependent_windows(self):
        # Week 1 of this normal fruit occurs in no query history.
        with patch.object(db, "_source", return_value=self.entries):
            first = self.version_report()
            self.entries["4_1", "week_01"]["mask_sha256"] = "f"*64
            second = self.version_report()
            before, after = first["windows"], second["windows"]
            self.assertTrue(all(a["history_sha256"] == b["history_sha256"] and
                                a["window_sha256"] != b["window_sha256"] for a, b in zip(before, after)))
            with self.assertRaisesRegex(ValueError, "dependency version"):
                self.run_plan(bank_versions_sha256=first["bank_versions_sha256"])

    def test_direct_and_indirect_changes_bound_to_fitted_audit(self):
        with patch.object(db, "_source", return_value=self.entries):
            first = self.version_report()
            self.entries["1_2", "week_03"]["sha256"] = "b"*64
            second = self.version_report()
            changed = [(x["fruit_id"], x["origin"]) for x, y in zip(first["windows"], second["windows"])
                       if x["window_sha256"] != y["window_sha256"]]
            # At t=3 this is query history. At t=10 it is also a fitting member.
            self.assertEqual(changed, [("1_2", 3), ("7_1", 10)])
            direct = [x["fruit_id"] for x, y in zip(first["windows"], second["windows"])
                      if x["history_sha256"] != y["history_sha256"]]
            self.assertEqual(direct, ["1_2"])
            rng = np.random.default_rng(29)
            with patch.object(db, "_read_verified", side_effect=lambda *a: (rng.normal(size=(32, 24)), None)):
                banks = self.run_plan(bank_versions_sha256=second["bank_versions_sha256"])
            for r in second["windows"]:
                audit = banks[r["fruit_id"], r["origin"]].audit
                self.assertEqual(audit["group_version_sha256"], r["bank_sha256"])
                self.assertEqual(audit["bank_versions_sha256"], second["bank_versions_sha256"])

    def test_dependency_coverage_and_causal_membership(self):
        group = {(3, 1): ({"1_1"}, [("2_1", "week_01")])}
        pins = {("1_1", f"week_{i:02d}"): "1"*64 for i in (1, 2, 3)}
        def derive(rows, values):
            return db.bank_versions(rows, values, fold=1, context_sha256="0"*64)
        with self.assertRaises(ValueError):
            derive(group, pins)
        for bad in [("1_2", "week_01"), ("2_1", "week_02")]:
            with self.assertRaises(ValueError):
                derive({(3, 1): ({"1_1"}, [bad])}, {**pins, bad: "a"*64})
        pins["2_1", "week_01"] = "a"*64
        with self.assertRaises(ValueError):
            derive(group, {**pins, ("3_1", "week_01"): "a"*64})
        with self.assertRaises(ValueError):
            derive(group, {**pins, ("2_1", "week_01"): None})

    def test_dependency_pin_ignores_window_order_but_binds_label_version(self):
        pin = self.index()
        first = self.version_report(index_sha256=pin)
        self.assertEqual(self.version_report(index_sha256=pin, windows=self.windows[::-1]), first)
        self.rows[0]["excluded_patches"] = [1]
        with patch.object(db, "_read_verified") as read, self.assertRaisesRegex(ValueError, "dependency version"):
            self.run_plan(index_sha256=pin, labels_sha256=_write(self.labels, self.rows),
                          bank_versions_sha256=first["bank_versions_sha256"])
        read.assert_not_called()
