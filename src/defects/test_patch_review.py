"""Generated A2 frames and genuine B2 interface-only exports, never project data."""
import csv
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import numpy as np

from src.defects.d2_residuals import export_residuals
from src.defects.patch_review import VIEWS, export_patch_review
from src.defects.refit_fixture import _write
from src.defects.subspace import fingerprint, parse_json
from src.defects.test_d2_residuals import example


class PatchReview(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        kw = example(self.root)
        export_residuals(**kw)
        self.out, self.b2 = self.root / "qc", kw["out"]
        self.kw = dict(source=kw["source"], index_sha256=kw["index_sha256"], scope=kw["scope"],
                       residuals=self.b2, audit_sha256=sha256((self.b2 / "audit.json").read_bytes()).hexdigest(),
                       fruit_id="5_101", week="week_03", origin=3, out=self.out)
        self.name = "week_03/week_03__5_101.npz"
        with np.load(self.b2 / self.name, allow_pickle=False) as z:
            self.arrays = dict(z)

    def replace_frame(self, **changes):
        # Rebind all file digests, so failures test actual contents, not stale hashes.
        path = self.b2 / self.name
        np.savez(path, **dict(self.arrays, **changes))
        idx, log = self.b2 / "index.json", self.b2 / "audit.json"
        files = parse_json(idx.read_bytes())
        files[self.name] = sha256(path.read_bytes()).hexdigest()
        audit = parse_json(log.read_bytes())
        audit["b2_sha256"] = _write(idx, files)
        self.kw["audit_sha256"] = _write(log, audit)

    def reject(self, **args):
        with self.assertRaises(ValueError):
            export_patch_review(**dict(self.kw, **args))
        self.assertFalse(self.out.exists())

    def test_qc_rejects_a_held_query_even_with_rebound_audit(self):
        scope = self.kw["scope"]
        extra = {("6_701", "week_01")}
        self.kw["scope"] = replace(scope, permitted=scope.permitted | extra)
        log = self.b2 / "audit.json"
        audit = parse_json(log.read_bytes())
        audit["development_filter"] = dict(withheld_fruits=["5_101"], keys_sha256=fingerprint(sorted(extra)))
        self.kw["audit_sha256"] = _write(log, audit)
        self.reject()

    def test_five_views_rank_ties_and_no_overwrite(self):
        self.replace_frame(residual=np.array([[0], [3], [2], [3], [1]], dtype=np.float32))
        result = export_patch_review(**self.kw, top_k=3)
        self.assertEqual((result["valid"], result["selected"], result["scoring_allowed"]), (5, 3, False))
        with (self.out / "review.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual([r["视图"] for r in rows], ["TL", "BL", "TR"])
        self.assertTrue(all(r["用途"].startswith("合成") and not any(list(r.values())[-4:]) for r in rows))
        svg = ElementTree.parse(self.out / "heatmap.svg")
        self.assertEqual(len(svg.findall(".//{*}rect[@stroke]")), 3)
        self.assertEqual(len(svg.findall(".//{*}title")), 5)
        with self.assertRaises(ValueError):
            export_patch_review(**self.kw)

    def test_flat_residual_and_empty_views(self):
        self.replace_frame(residual=np.zeros((5, 1), np.float32))
        self.assertEqual(export_patch_review(**self.kw)["selected"], 5)
        dest = self.root / "sparse"
        q = dict(self.kw, week="week_01", out=dest)
        self.assertEqual(export_patch_review(**q)["valid"], 3)
        text = (dest / "heatmap.svg").read_text(encoding="utf8")
        self.assertTrue(all(f"{v}　{name}</text>" in text for v, name in enumerate(VIEWS)))

    def test_mismatched_window_source_and_shape(self):
        for field, bad in (("key", "week_01__5_101"), ("origin", "week_04"), ("fold", True),
                           ("normal_max_week", 2), ("a2_sha256", "0"*64),
                           ("residual", np.ones(5, np.float32)), ("xy", self.arrays["xy"][::-1])):
            with self.subTest(field=field):
                self.replace_frame(**{field: bad})
                self.reject()

    def test_invalid_cell_omission_view_or_bad_value(self):
        for field, bad in (("view_id", 1), ("cell", 1010), ("residual", -1),
                           ("residual", np.inf), ("residual", np.nan)):
            with self.subTest(field=field, value=bad):
                arr = self.arrays[field].copy()
                arr[0] = bad
                self.replace_frame(**{field: arr})
                self.reject()
        self.replace_frame(**{field: self.arrays[field][1:] for field in ("view_id", "cell", "xy", "residual")})
        self.reject()

    def test_bad_pins_unsafe_path_and_outside_scope(self):
        for args in (dict(audit_sha256="0"*64), dict(index_sha256="0"*64), dict(top_k=True),
                     dict(out=self.b2/"out"), dict(out=self.kw["source"]/"qc"),
                     dict(origin=6), dict(origin=10), dict(fruit_id="7_101"), dict(fruit_id="5_301")):
            with self.subTest(args=args):
                self.reject(**args)
        (self.b2 / self.name).write_bytes(b"bad")
        self.reject()
