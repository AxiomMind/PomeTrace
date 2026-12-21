"""Tiny synthetic A2 source shared across two forecast origins."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.defects.bridge import WEIGHT_SHA256, synthetic_space
from src.defects.d2_residuals import at_origin, export_residuals, _source
from src.defects.refit_fixture import _frames, _frozen, _weeks, _write
from src.defects.subspace import Scope, fingerprint, parse_json


def example(base):
    source = base / "fold_1"
    source.mkdir()
    folds = [[7, 3], [9, 4], [8, 2], [10, 1], [5, 6]]
    groups = _write(base / "folds.json", folds)
    plan = _frozen(folds)
    a1 = source / "a1.json"
    pin = _write(a1, plan)
    _write(base / "targets_11_14.jsonl", [dict(fruit_id="5_301", week="week_11")])
    allowed = {"5_101": _weeks(1, 4), "7_101": _weeks(8, 10), "1_101": ["week_01"]}
    rows = [dict(fruit_id=k.split("__")[1], week="week_01", co_review=None) for k in plan["items"]]
    rows.extend(dict(fruit_id=f, week=w, co_review=None) for f, weeks in allowed.items() for w in weeks)
    _write(base / "labels_template.jsonl", rows)
    policies = []
    for n, data in enumerate((allowed, {k:v for k,v in allowed.items() if k != "1_101"})):
        path = source / f"list{n}.json"
        policies.append((path, _write(path, dict(version="B1-holdout-v1", groups=folds, allowed=data))))
    config = dict(views=["full", "TL", "TR", "BL", "BR"], synthetic=True,
                  groups_sha256=groups, frozen_sha256=pin, local_fraction=.6, image_size=512,
                  patch_size=16, feature_dim=1024, valid_min_fraction=.5,
                  support_policy="training_tree_other_fruit_through_query_week",
                  allowlist_sha256=fingerprint([1, 10, groups, pin, sorted(h for _, h in policies)]))
    cfg = fingerprint(config)
    scope = Scope.from_files(base, policies, 1, 10, cfg, a1_plan=a1, a1_plan_sha256=pin, frozen_sha256=pin)
    support = [dict(fruit_id=f, week=w) for f, w in sorted(scope.support)]
    entries = list(_frames(source, cfg, support,
                           [(f, w, "train") for f, w in sorted(scope.permitted)], fold=1))
    idx = dict(schema=1, fold=1, cutoff=10, config=config, config_sha256=cfg, entries=entries,
               weights_sha256=WEIGHT_SHA256, groups_sha256=groups, training_allowed=False)
    windows = [("5_101", 3), ("5_101", 4)]
    banks = {(f,t):synthetic_space(at_origin(scope,t), {f}, 17) for f,t in windows}
    return dict(source=source, scope=scope, windows=windows, banks=banks, version="b2-interface-only",
                index_sha256=_write(source / "index.json", idx), out=source / "b2")


class ResidualTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.kw = example(Path(tmp.name).resolve())
        self.out = self.kw["out"]

    def reject(self, **kw):
        with self.assertRaises(ValueError):
            export_residuals(**dict(self.kw, **kw))
        self.assertFalse(self.out.exists())

    def test_overlapping_origins(self):
        note = export_residuals(**self.kw)
        raw = (self.out / "index.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), note["b2_sha256"])
        self.assertTrue(note["synthetic"])
        files = parse_json(raw)
        self.assertEqual((note["windows"], note["frames"], len(files)), (2, 6, 6))
        for name, pin in files.items():
            path = self.out / name
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), pin)
            frame = self.kw["source"] / path.name
            with np.load(path, allow_pickle=False) as side, np.load(frame, allow_pickle=False) as src:
                self.assertEqual(side["a2_sha256"].item(), sha256(frame.read_bytes()).hexdigest())
                self.assertEqual(side["origin"].item(), path.parent.name)
                self.assertNotIn("patches", side.files)
                keep = src["valid"]
                np.testing.assert_array_equal(side["xy"], src["coords"][keep])
                x = src["patches"][keep]
                bank = self.kw["banks"]["5_101", int(path.parent.name[-2:])]
                z = x.astype(np.float32)
                z = z / np.linalg.norm(z, axis=1, keepdims=True) - bank.mean
                r = np.linalg.norm(z - (z @ bank.axes.T) @ bank.axes, axis=1, keepdims=True)
                np.testing.assert_allclose(side["residual"], r, atol=1e-6)
        with self.assertRaises(ValueError):
            export_residuals(**self.kw)
        self.assertEqual(raw, (self.out / "index.json").read_bytes())

    def test_bad_source_rejected_before_export(self):
        self.reject(index_sha256="0"*64)
        self.reject(version="released")
        idx = self.kw["source"] / "index.json"
        data = parse_json(idx.read_bytes())
        for change in [dict(status="review"), dict(fruit_id="7_101", week="week_08", role="eval"),
                       dict(fruit_id="5_301"), dict(support=[]), dict(week="week_05")]:
            item = dict(data["entries"][0], **change)
            self.reject(index_sha256=_write(idx, dict(data, entries=[item]+data["entries"][1:])))
        self.reject(index_sha256=_write(idx, dict(data, entries=data["entries"][:-1])))

    def test_disjoint_window_and_bank(self):
        self.reject(windows=self.kw["windows"]*2)
        self.reject(evaluation_keys={("7_101","week_08")})
        self.reject(scope=replace(self.kw["scope"], fold=0))
        k = ("5_101",4)
        b = self.kw["banks"][k]
        for bad in [replace(b, audit=dict(b.audit, normal_max_week=3)),
                    replace(b, audit=dict(b.audit, seed=29)),
                    replace(b, members=frozenset(["5_102"])), self.kw["banks"]["5_101",3]]:
            self.reject(banks={**self.kw["banks"], k:bad})

    def test_corrupt_final_source_no_partial_output(self):
        (self.kw["source"]/"week_04__5_101.npz").write_bytes(b"invalid")
        self.reject()

    def test_scope_from_source_cannot_expand(self):
        s = self.kw["scope"]
        self.assertEqual(len(s.held_candidates),3)
        self.assertFalse(s.permitted & s.held_candidates)
        self.assertEqual(at_origin(s,10),s)
        early = at_origin(s,3)
        self.assertEqual(len(early.permitted),3)
        self.assertFalse(early.held_candidates)
        with self.assertRaises(ValueError):
            at_origin(early,4)

    def test_eval_role_needs_explicit_intersection_before_npz_read(self):
        # Metadata fixture only. No feature file or model is opened.
        path = self.kw["source"] / "index.json"
        data = parse_json(path.read_bytes())
        data["config"]["synthetic"] = False
        data["config_sha256"] = fingerprint(data["config"])
        data["training_allowed"] = True
        scope = replace(self.kw["scope"], config=data["config_sha256"])
        key = ("7_101", "week_08")
        data["entries"] = [dict(data["entries"][0], fruit_id=key[0], week=key[1],
                                role="eval", training_allowed=False, evaluation_allowed=True,
                                normal_bank_allowed=False, path="week_08__7_101.npz")]

        def validate(approved):
            return _source(path.parent, _write(path, data), scope, False, approved)

        with self.assertRaises(ValueError):
            validate(set())
        self.assertEqual(set(validate({key})), {key})
        with self.assertRaises(ValueError):
            scope.check(*key)
        for field in ("training_allowed", "normal_bank_allowed", "evaluation_allowed"):
            data["entries"][0][field] = not data["entries"][0][field]
            with self.assertRaises(ValueError):
                validate({key})
            data["entries"][0][field] = not data["entries"][0][field]
        data["entries"][0]["role"] = "train"
        with self.assertRaises(ValueError):
            validate({key})
