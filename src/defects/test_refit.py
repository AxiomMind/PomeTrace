"""Synthetic protocol only. Never open project labels, images, or model weights."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.defects.refit import (APPROVALS, _check_sampling, _check_use, _normal_keys, _plan,
                               export_refit, _windows)
from src.defects.refit_fixture import make_fixture
from src.defects.subspace import Scope, fingerprint, tree
from src.defects.verify_refit import _audit_groups, _verify_supervision, verify_refit


def read(p):
    return json.loads(p.read_bytes())


def write(p, obj):
    rows = obj if p.suffix == ".jsonl" else [obj]
    raw = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    p.write_bytes(raw)
    return sha256(raw).hexdigest()


class RefitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.template = make_fixture(Path(cls.temp.name).resolve())

    def setUp(self):
        dest = TemporaryDirectory()
        self.addCleanup(dest.cleanup)
        self.root = Path(dest.name).resolve()
        self.kw = dict(self.template)
        for k in ("protocol", "source"):
            self.kw[k] = Path(shutil.copytree(self.template[k], self.root / k))
        self.out = self.kw["out"] = self.root / "synthetic"
        self.src, self.protocol = self.kw["source"], self.kw["protocol"]
        self.plan = read(self.src / "plan.json")
        self.index = read(self.src / "index.json")
        self.target = next(e for e in self.index["entries"] if e["role"] == "inference")

    def update(self):
        self.plan["index_sha256"] = write(self.src / "index.json", self.index)
        self.kw["plan_sha256"] = write(self.src / "plan.json", self.plan)

    def reject_before_loading(self):
        self.update()
        with patch("src.defects.refit._read_verified", side_effect=AssertionError("premature NPZ")):
            with self.assertRaises(ValueError):
                export_refit(**self.kw)
        self.assertFalse(self.out.exists())

    def test_refit_hold_keeps_prediction_panel_and_binds_windows(self):
        with TemporaryDirectory() as folder:
            kw = make_fixture(Path(folder).resolve(), bank_seed=29, with_hold=True)
            meta = export_refit(**kw)
            dest = kw["out"]
            self.assertEqual((meta["refit_windows"], meta["prediction_windows"]), (2, 17))
            self.assertIn("3_101", read(dest / "original.json")["allowed"])
            audit = read(dest / "refit_audit.json")
            self.assertEqual(len(audit["frames"]), 6 + 51)
            self.assertFalse(any("3_101" in key for key in audit["frames"]))
            path = dest / "manifest.json"
            self.assertEqual(verify_refit(dest, sha256(path.read_bytes()).hexdigest()), meta)
            for change in (dict(refit_windows_sha256="a"*64), dict(development_filter=None),
                           dict(development_filter=dict(meta["development_filter"], keys_sha256="0"*64))):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    verify_refit(dest, write(path, dict(meta, **change)))

    def test_post_hold_d3_fields_are_required_on_readback(self):
        with TemporaryDirectory() as folder:
            kw = make_fixture(Path(folder).resolve(), bank_seed=29, with_hold=True)
            meta = export_refit(**kw)
            dest = kw["out"]
            path = dest / "manifest.json"
            data = (dest / "train.jsonl").read_bytes()
            labels = [json.loads(line) for line in data.splitlines()]
            keys = sorted((r["fruit_id"], r["week"]) for r in labels)
            self.assertEqual(meta["training_fruits"], ["1_201", "2_201", "5_101"])
            self.assertEqual(meta["train_sha256"], sha256(data).hexdigest())
            self.assertEqual(meta["training_keys_sha256"], fingerprint(keys))
            for name, bad in (("training_fruits", meta["training_fruits"] + ["3_101"]),
                              ("training_keys_sha256", meta["refit_windows_sha256"]),
                              ("train_sha256", "f" * 64)):
                for omit in (True, False):
                    changed = dict(meta)
                    if omit:
                        del changed[name]
                    else:
                        changed[name] = bad
                    with self.subTest(field=name, missing=omit), self.assertRaises(ValueError):
                        verify_refit(dest, write(path, changed))

    def test_only_ungrouped_legacy_simulation_can_omit_all_d3_fields(self):
        _, scope, _, _ = _plan(self.protocol, self.src, self.out, self.kw["plan_sha256"])
        _verify_supervision(self.plan, scope, legacy=True)
        with self.assertRaisesRegex(ValueError, "supervision"):
            _verify_supervision(self.plan, scope, legacy=False)
        for name in ("train_sha256", "training_fruits", "training_keys_sha256"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "supervision"):
                _verify_supervision(dict(self.plan, **{name: None}), scope, legacy=True)

    def test_plan_with_conflicting_d3_fields_fails_before_arrays(self):
        for name, value in (("training_fruits", []), ("training_keys_sha256", "0" * 64),
                            ("train_sha256", "a" * 64)):
            with self.subTest(field=name):
                self.plan[name] = value
                self.reject_before_loading()
                del self.plan[name]

    def test_refit_hold_rejects_missing_or_bad_pin_before_loading(self):
        self.plan["development_filter"] = dict(withheld_fruits=["3_101"], keys_sha256="a"*64)
        self.reject_before_loading()
        self.plan.pop("development_filter")
        self.plan["refit_windows_sha256"] = "0"*64
        self.reject_before_loading()

    def test_refit_hold_rejects_old_labels_and_index(self):
        rows = [json.loads(r) for r in (self.src / "train.jsonl").read_bytes().splitlines()]
        kept = [r for r in rows if r["fruit_id"] != "3_101"]
        pin = fingerprint(sorted((r["fruit_id"], r["week"]) for r in kept))
        self.plan["development_filter"] = dict(withheld_fruits=["3_101"], keys_sha256=pin)
        self.reject_before_loading()
        self.plan["refit_windows_sha256"] = fingerprint([("5_101", 3), ("5_101", 4)])
        self.reject_before_loading()
        self.plan["labels_sha256"] = write(self.src / "train.jsonl", kept)
        self.reject_before_loading()

    def test_one_bank_seed_for_all_refit_groups(self):
        with TemporaryDirectory() as folder:
            params = make_fixture(Path(folder).resolve(), bank_seed=29)
            meta = export_refit(**params)
            dest = params["out"]
            self.assertEqual(meta["seed"], 29)
            audit = read(dest / "refit_audit.json")
            self.assertEqual({b["audit"]["seed"] for b in audit["banks"].values()}, {29})
            pin = sha256((dest / "manifest.json").read_bytes()).hexdigest()
            self.assertEqual(verify_refit(dest, pin), meta)

    def test_target_banks_exclude_the_whole_query_tree(self):
        export_refit(**self.kw)
        audit = read(self.out / "refit_audit.json")
        by_tree = {}
        for name, entry in audit["frames"].items():
            if entry["role"] != "inference":
                continue
            fid = Path(name).stem.split("__")[0]
            current = tree(fid)
            bank = entry["bank_sha256"]
            self.assertEqual(by_tree.setdefault(current, bank), bank)
            info = audit["banks"][bank]
            self.assertEqual(info["audit"]["excluded_tree"], current)
            self.assertTrue(info["members"])
            self.assertNotIn(current, {tree(f) for f, w in info["members"]})
        self.assertEqual(len(by_tree), 10)
        self.assertEqual(len(set(by_tree.values())), 10)

    def test_target_with_empty_disjoint_pool_aborts_export(self):
        # Development trees 3 and 5 both have a usable pool. Tree 1 at W10 has none.
        rows = [r if r["fruit_id"] != "2_201" else dict(r, normal_eligible=False)
                for r in self.labels()]
        self.index["entries"] = [r for r in self.index["entries"] if r["fruit_id"] != "2_201"]
        self.plan["labels_sha256"] = write(self.src / "train.jsonl", rows)
        self.update()
        with self.assertRaisesRegex(ValueError, "disjoint causal"):
            export_refit(**self.kw)
        self.assertFalse(self.out.exists())

    def test_missing_group_same_tree_and_rehashed_sampling_rejected(self):
        meta = export_refit(**self.kw)
        path = self.out / "refit_audit.json"
        original = path.read_bytes()
        for change, error in (("missing", "query-tree bank"), ("same-tree", "bank members"),
                              ("selection", "Sampling digest"), ("type", "metadata")):
            audit = json.loads(original)
            key = "fold_0/week_10/1_301__week_08.npz"
            bank = audit["frames"][key]["bank_sha256"]
            ref = audit["banks"][bank]
            if change == "missing":
                del audit["banks"][bank]
            elif change == "same-tree":
                ref["members"].insert(0, ["1_201", "week_01"])
            elif change == "selection":
                ref["audit"]["selection_sha256"] = "e"*64
            else:
                ref["audit"]["excluded_tree"] = True
            meta["refit_audit_sha256"] = write(path, audit)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                verify_refit(self.out, write(self.out / "manifest.json", meta))

    def test_legacy_shared_tree_is_simulation_only(self):
        windows = [("3_101", 3), ("1_301", 10), ("2_302", 10)]
        self.assertEqual(_audit_groups(windows, {}, False)[10, None], ["1_301", "2_302"])
        with self.assertRaisesRegex(ValueError, "grouping"):
            _audit_groups(windows, {}, True)
        with self.assertRaisesRegex(ValueError, "grouping"):
            _audit_groups(windows, {"grouping": "unknown"}, False)

    def test_production_sampling_requires_the_bank_seed(self):
        plan = dict(seed=29, per_fruit=256, rank=16)
        _check_sampling(plan, True)
        _check_sampling(dict(plan, seed=17), False)
        for change in (dict(seed=17), dict(seed=43), dict(seed=29.0), dict(rank=True), dict(per_fruit=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                _check_sampling(dict(plan, **change), True)

    def test_full_refit_and_inference_round_trip(self):
        meta = export_refit(**self.kw)
        self.assertEqual(meta, read(self.out / "manifest.json"))
        self.assertEqual((meta["refit_layout"], meta["final_variant"]), ("joint_npz", "full"))
        self.assertTrue(meta["synthetic_bank"])
        self.assertTrue(all(meta[k] is False for k in APPROVALS))
        self.assertEqual((meta["refit_windows"], meta["prediction_windows"]), (4, 17))
        base = self.out / "fold_0"
        self.assertFalse(list(base.rglob("index.json")))
        self.assertEqual(len(list(base.rglob("*.npz"))), 63)
        audit = read(self.out / "refit_audit.json")
        expected = {(e["fruit_id"], e["week"]) for e in self.index["entries"]
                    if e["role"] == "inference"}
        self.assertEqual(len(expected), 51)
        self.assertEqual({p.stem for p in (base / "week_10").glob("*.npz")},
                         {f"{f}__{w}" for f, w in expected})
        targets = {f for f, w in expected}
        self.assertEqual(len(targets), 17)
        self.assertFalse(targets.intersection(r["fruit_id"] for r in self.labels()))
        for bank, info in audit["banks"].items():
            self.assertEqual(fingerprint(info["audit"]), bank)
            self.assertTrue(info["audit"]["synthetic"])
            self.assertFalse(info["audit"]["training_allowed"])
            self.assertFalse(targets.intersection(f for f, w in info["members"]))
        banks = {}
        for name, info in audit["frames"].items():
            file = self.out / name
            self.assertEqual(sha256(file.read_bytes()).hexdigest(), info["sha256"])
            f, w = file.stem.split("__")
            origin = file.parent.name
            self.assertEqual(f in targets, info["role"] == "inference")
            self.assertEqual(f in targets, origin == "week_10")
            with np.load(file, allow_pickle=False) as z:
                for k in ("held_fold", "support_max_week", "normal_max_week"):
                    self.assertEqual(z[k].shape, ())
                    self.assertIn(z[k].dtype.kind, "iu")
                self.assertEqual(z["held_fold"].item(), 0)
                self.assertEqual(z["role"].item(), info["role"])
                self.assertIs(z["synthetic_bank"].item(), True)
                self.assertIs(z["training_allowed"].item(), False)
                self.assertEqual(z["origin"].item(), origin)
                self.assertLessEqual(z["normal_max_week"].item(), int(origin[-2:])-2)
                self.assertLessEqual(z["support_max_week"].item(), int(w[-2:]))
                self.assertTrue(z["keep"].all() and z["keep"].dtype == np.bool_)
                n = len(z["keep"])
                self.assertEqual(z["patch"].shape, (n, 1024))
                self.assertEqual(z["residual"].shape, (n, 1))
                self.assertTrue(np.isfinite(z["residual"]).all() and (z["residual"] >= 0).all())
                np.testing.assert_array_equal(z["xy"], z["residual_xy"])
                self.assertEqual(z["xy"].shape, (n, 4))
                self.assertEqual(banks.setdefault((f, origin), info["bank_sha256"]),
                                 z["bank_sha256"].item())
                if (f, w) == (self.target["fruit_id"], "week_08"):
                    with np.load(self.src / self.target["path"], allow_pickle=False) as inp:
                        v, c = np.nonzero(inp["valid"])
                        np.testing.assert_array_equal(z["patch"], inp["patches"][v, c])
                        np.testing.assert_array_equal(z["xy"], np.column_stack((v, c, inp["coords"][v, c])))
        with self.assertRaises(ValueError):
            export_refit(**self.kw)

    def labels(self):
        return [json.loads(line) for line in (self.src / "train.jsonl").read_bytes().splitlines()]

    def test_no_implicit_fold_zero_and_all_support_trees(self):
        policies = [(self.src / n, pin) for n, pin in self.plan["policies"].items()]
        with self.assertRaises(ValueError):
            Scope.from_files(self.protocol, policies, 0, 10, self.plan["config_sha256"])
        scope = Scope.for_refit(self.protocol, policies, self.plan["config_sha256"],
                                a1_plan=self.src / "a1.json", a1_plan_sha256=self.plan["a1_sha256"])
        self.assertFalse(scope.held)
        self.assertEqual(len(scope.support), 10)
        self.assertEqual(len(scope.permitted), 18)
        for f in scope.targets:
            for w in ("week_01", "week_08", "week_10"):
                with self.assertRaises(ValueError):
                    scope.check(f, w)

    def test_supervision_must_be_in_both_policies(self):
        from types import SimpleNamespace
        files = {n: (self.protocol / n).read_bytes() for n in self.plan["protocol"]}
        keys = {(r["fruit_id"], r["week"]) for r in self.labels()} - {("3_101", "week_08")}
        train, _ = _windows(files, SimpleNamespace(targets=set(), permitted=keys))
        self.assertNotIn(("3_101", 4), train)
        self.assertIn(("3_101", 3), train)

    def test_target_in_training_or_normal_labels(self):
        for normal in (False, True):
            rows = self.labels()
            rows.append(dict(rows[0], fruit_id=self.target["fruit_id"], stage=0, normal_eligible=normal))
            self.plan["labels_sha256"] = write(self.src / "train.jsonl", rows)
            self.reject_before_loading()

    def test_target_in_training_windows(self):
        p = self.protocol / "train_joint.jsonl"
        rows = [json.loads(s) for s in p.read_bytes().splitlines()]
        rows.append(dict(rows[0], fruit_id=self.target["fruit_id"]))
        self.plan["protocol"][p.name] = write(p, rows)
        self.reject_before_loading()

    def test_target_in_support_or_wrong_role(self):
        self.target["support"][0]["fruit_id"] = self.target["fruit_id"]
        self.reject_before_loading()
        self.target["support"] = self.index["entries"][0]["support"]
        self.target["role"] = "train"
        self.reject_before_loading()

    def test_target_in_one_policy(self):
        p = self.src / "candidate.json"
        doc = read(p)
        doc["allowed"][self.target["fruit_id"]] = ["week_08"]
        self.plan["policies"][p.name] = write(p, doc)
        self.reject_before_loading()

    def test_missing_or_duplicate_prediction_weeks(self):
        p = self.protocol / "targets_11_14.jsonl"
        rows = [json.loads(s) for s in p.read_bytes().splitlines()]
        for altered in (rows[:-1], rows + rows[:1], rows[4:]):
            self.plan["protocol"][p.name] = write(p, altered)
            self.reject_before_loading()

    def test_inference_history_exact_set(self):
        for w in ("week_07", "week_11", "week_10"):
            self.target["week"] = w
            self.reject_before_loading()
        self.index["entries"].remove(self.target)
        self.reject_before_loading()

    def test_reject_foreign_fold_index_and_duplicate_support(self):
        for value in (False, 0., 1, 5):
            self.index["fold"] = value
            self.reject_before_loading()
        self.index["fold"] = 0
        self.target["support"].append(self.target["support"][0])
        self.reject_before_loading()

    def test_bad_bank_and_labels(self):
        original = self.labels()
        for change in (dict(stage=1), dict(scratch=1), dict(reviewed=False),
                       dict(stage=False), dict(training_allowed=True)):
            rows = [dict(r, **change) if r["normal_eligible"] else r for r in original]
            self.plan["labels_sha256"] = write(self.src / "train.jsonl", rows)
            self.reject_before_loading()

    def test_real_grants_checked_with_metadata_only(self):
        _, scope, _, _ = _plan(**self.kw)
        rows = [dict(r, training_allowed=True, normal_bank_allowed=r["normal_eligible"],
                     excluded_patches=[]) for r in self.labels()]

        def check():
            raw = b"\n".join(json.dumps(r).encode() for r in rows)
            return _normal_keys(raw, scope, True)

        self.assertEqual(len(check()), 2)
        candidate = next(r for r in rows if r["normal_eligible"])
        for key, value in (("normal_bank_allowed", False), ("normal_bank_allowed", 1),
                           ("normal_bank_allowed", None), ("excluded_patches", None),
                           ("excluded_patches", [0, 0]), ("excluded_patches", [True]),
                           ("excluded_patches", [1.5]), ("excluded_patches", [-1])):
            with self.subTest(key=key, value=value):
                old = candidate.pop(key)
                if value is not None:
                    candidate[key] = value
                with self.assertRaises(ValueError):
                    check()
                candidate[key] = old

    def test_pending_quality_cannot_be_overridden_by_eligibility(self):
        _, scope, _, _ = _plan(**self.kw)
        rows = [dict(r, training_allowed=True, normal_bank_allowed=r["normal_eligible"],
                     excluded_patches=[], quality_status="approved") for r in self.labels()]
        candidate = next(r for r in rows if r["normal_eligible"])

        def read():
            raw = b"\n".join(json.dumps(r).encode() for r in rows)
            return _normal_keys(raw, scope, True)

        self.assertEqual(len(read()), 2)
        for state in ("pending", "rejected", None, True):
            candidate["quality_status"] = state
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, "quality"):
                read()

    def test_real_source_grants_are_per_role(self):
        index = dict(training_allowed=True, normal_bank_allowed=True, target_inference_allowed=True)
        train = dict(index, target_inference_allowed=False)
        target = dict(index, training_allowed=False, normal_bank_allowed=False)
        _check_use(index, True)
        _check_use(train, True, "train", normal=True)
        _check_use(target, True, "inference")
        for role, doc in ((None, index), ("train", train), ("inference", target)):
            for flag, approved in doc.items():
                with self.subTest(role=role, flag=flag):
                    with self.assertRaises(ValueError):
                        _check_use(dict(doc, **{flag: not approved}), True, role,
                                   normal=role == "train")
            for change in (dict(purpose="verification_only"), dict(synthetic=True),
                           dict(scoring_allowed=True), dict(evaluation_allowed=True)):
                with self.assertRaises(ValueError):
                    _check_use(dict(doc, **change), True, role)
        del target["target_inference_allowed"]
        with self.assertRaises(ValueError):
            _check_use(target, True, "inference")

    def test_mock_source_cannot_grant_real_uses(self):
        for doc in (self.index, self.target, self.index["entries"][0]):
            for flag in ("training_allowed", "normal_bank_allowed", "target_inference_allowed",
                         "scoring_allowed", "evaluation_allowed"):
                doc[flag] = True
                self.reject_before_loading()
                del doc[flag]

    def test_reject_out_of_bounds_and_empty_fitting_frame(self):
        rows = self.labels()
        for blocked in ([3], [0, 1, 2]):
            altered = [dict(r, excluded_patches=blocked) if r["fruit_id"] == "2_201" else r
                       for r in rows]
            self.plan["labels_sha256"] = write(self.src / "train.jsonl", altered)
            self.update()
            with self.assertRaisesRegex(ValueError, "quality exclusion"):
                export_refit(**self.kw)
            self.assertFalse(self.out.exists())

    def test_exclusions_bind_receipt_and_do_not_shrink_queries(self):
        rows = self.labels()
        query = next(r for r in rows if (r["fruit_id"], r["week"]) == ("3_101", "week_01"))
        query.update(stage=0, normal_eligible=True, excluded_patches=[1])
        self.plan["labels_sha256"] = write(self.src / "train.jsonl", rows)
        self.plan["seed"] = 29
        self.update()
        meta = export_refit(**self.kw)
        audit = read(self.out / "refit_audit.json")
        info = audit["frames"]["fold_0/week_10/" + self.target["fruit_id"] + "__week_08.npz"]
        bank = audit["banks"][info["bank_sha256"]]["audit"]
        self.assertEqual((bank["seed"], bank["per_fruit"]), (29, 2))
        with np.load(self.out / "fold_0/week_03/3_101__week_01.npz", allow_pickle=False) as z:
            self.assertEqual(z["patch"].shape, (3, 1024))
        verify_refit(self.out, sha256((self.out / "manifest.json").read_bytes()).hexdigest())
        query["excluded_patches"] = [0]
        meta["train_sha256"] = meta["labels_sha256"] = write(self.out / "train.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "Unbound source"):
            verify_refit(self.out, write(self.out / "manifest.json", meta))

    def test_receipt_refuses_rehashed_target_permission(self):
        meta = export_refit(**self.kw)
        audit = read(self.out / "refit_audit.json")
        row = next(r for r in audit["sources"] if r["role"] == "inference")
        row["normal_bank_allowed"] = True
        meta["refit_audit_sha256"] = write(self.out / "refit_audit.json", audit)
        with self.assertRaisesRegex(ValueError, "source permission"):
            verify_refit(self.out, write(self.out / "manifest.json", meta))

    def test_support_week_must_be_a_causal_integer_scalar_even_after_rehash(self):
        meta = export_refit(**self.kw)
        audit = read(self.out / "refit_audit.json")
        name = next(k for k in audit["frames"] if k.endswith("__week_08.npz"))
        path = self.out / name
        with np.load(path, allow_pickle=False) as z:
            arrays = dict(z)
        del arrays["support_max_week"]
        for bad in (None, True, 1.0, [1], 0, 9):
            with self.subTest(week=bad):
                frame = arrays if bad is None else dict(arrays, support_max_week=bad)
                np.savez(path, **frame)
                audit["frames"][name]["sha256"] = sha256(path.read_bytes()).hexdigest()
                meta["refit_audit_sha256"] = write(self.out / "refit_audit.json", audit)
                with self.assertRaisesRegex(ValueError, "support week"):
                    verify_refit(self.out, write(self.out / "manifest.json", meta))

    def test_reject_rehashed_inference_npz_training_flag(self):
        meta = export_refit(**self.kw)
        audit = read(self.out / "refit_audit.json")
        name = next(k for k, r in audit["frames"].items() if r["role"] == "inference")
        path = self.out / name
        with np.load(path, allow_pickle=False) as z:
            arrays = dict(z)
        arrays["training_allowed"] = True
        np.savez(path, **arrays)
        audit["frames"][name]["sha256"] = sha256(path.read_bytes()).hexdigest()
        meta["refit_audit_sha256"] = write(self.out / "refit_audit.json", audit)
        with self.assertRaisesRegex(ValueError, "frame metadata"):
            verify_refit(self.out, write(self.out / "manifest.json", meta))

    def test_approval_flags_and_stale_pins(self):
        for flag in (*APPROVALS, "normal_bank_allowed"):
            self.plan[flag] = True
            self.reject_before_loading()
            self.plan[flag] = False
        self.plan["version"] = "private_v1"
        self.kw["out"] = self.root / self.plan["version"]
        self.plan["synthetic_bank"] = False
        self.reject_before_loading()
        with self.assertRaises(ValueError):
            export_refit(**dict(self.kw, plan_sha256="0"*64))

    def test_partial_output_never_published(self):
        p = self.src / self.target["path"]
        p.write_bytes(b"truncated")
        with self.assertRaises(ValueError):
            export_refit(**self.kw)
        self.assertFalse(self.out.exists())

    def test_target_in_frozen_support_plan(self):
        p = self.src / "a1.json"
        plan = read(p)
        old = "week_01__1_501"
        new = "week_01__" + self.target["fruit_id"]
        plan["items"][new] = plan["items"].pop(old)
        for fold in plan["folds"]:
            fold["support"] = [new if k == old else k for k in fold["support"]]
        self.plan["a1_sha256"] = write(p, plan)
        self.reject_before_loading()

    def test_cannot_use_future_or_self_as_only_normal_source(self):
        rows = self.labels()
        for k in (("3_101", "week_04"), ("3_101", "week_01")):
            altered = [dict(r, normal_eligible=(r["fruit_id"], r["week"]) == k,
                            stage=0) for r in rows]
            self.plan["labels_sha256"] = write(self.src / "train.jsonl", altered)
            self.index["entries"] = [r for r in self.index["entries"]
                                     if r["fruit_id"] not in {"1_201", "2_201"}]
            self.reject_before_loading()

    def test_delivery_audit_and_locked_d2_metadata(self):
        self.plan["layout"] = "a2"
        self.plan["folds"] = {str(i): dict(index_sha256=fingerprint(i), b2_sha256=fingerprint(-i))
                              for i in range(1, 6)}
        self.update()
        export_refit(**self.kw)
        pin = sha256((self.out / "manifest.json").read_bytes()).hexdigest()
        self.assertEqual(verify_refit(self.out, pin)["folds"], self.plan["folds"])
        with self.assertRaises(ValueError):
            verify_refit(self.out, "0"*64)
        wrong = self.out / "fold_0/index.json"
        wrong.write_text("{}")
        with self.assertRaises(ValueError):
            verify_refit(self.out, pin)
        wrong.unlink()
        for p in (self.out / "train.jsonl", self.out / "refit_audit.json",
                  next((self.out / "fold_0/week_10").glob("*.npz"))):
            contents = p.read_bytes()
            p.write_bytes(contents + b"extra")
            with self.assertRaises(ValueError):
                verify_refit(self.out, pin)
            p.write_bytes(contents)

    def test_reject_bad_layout_and_config(self):
        for layout in ("legacy_npz", "a2"):
            self.plan["layout"] = layout
            self.reject_before_loading()
        self.plan["layout"] = "legacy"
        self.index["config"]["synthetic"] = False
        self.index["config_sha256"] = self.plan["config_sha256"] = fingerprint(self.index["config"])
        self.reject_before_loading()

    def test_redirected_input(self):
        p = self.src / "index.json"
        alternate = p.rename(self.src / "original-index.json")
        p.symlink_to(alternate)
        with self.assertRaises(ValueError):
            export_refit(**self.kw)
