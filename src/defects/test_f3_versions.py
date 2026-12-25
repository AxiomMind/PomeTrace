"""F3 dual-configuration checks with invented keys and disposable NumPy archives."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.defects.f3_fixture import _canonical, scale_fixture
from src.defects.f3_versions import (inspect_review, make_manifest, preview_dependencies,
                                    read_review_frame, write_manifest)
from src.defects.refit_fixture import _frames
from src.defects.subspace import fingerprint


def _repin(scope, docs):
    """Recompute outer checksums so adversarial cases exercise the content checks."""
    old, index = docs["original_index"], docs["index"]
    original_pin = fingerprint(old)
    docs["original_checks"]["index_sha256"] = index["source_index_sha256"] = original_pin
    index["config"]["job_sha256"] = fingerprint(docs["job"])
    previous = index["config_sha256"]
    config_pin = index["config_sha256"] = fingerprint(index["config"])
    for row, check in zip(index["entries"], docs["checks"]["rows"]):
        if row["revision"] and row["config_sha256"] == previous:
            row["config_sha256"] = check["config_sha256"] = config_pin
    docs["checks"]["index_sha256"] = fingerprint(index)
    files = {k: _canonical(v) for k, v in docs.items()}
    pins = {k: sha256(v).hexdigest() for k, v in files.items()}
    pins.update(config_sha256=config_pin, source_config_sha256=old["config_sha256"])
    return replace(scope, config=config_pin), files, pins


def _sample(root, docs, changed, config):
    """Write one synthetic frame in the original uncompressed A2 layout."""
    rows = docs["index"]["entries"]
    i = next(i for i, row in enumerate(rows) if row["revision"] is changed)
    row = rows[i]
    f, w = row["fruit_id"], row["week"]
    next(_frames(root, config, row["support"], [(f, w, "train")], fold=3))
    path = root / row["path"]
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    np.savez(path, **arrays)
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    valid = arrays["valid"]
    stats = dict(valid_patches=int(valid.sum()), global_valid=int(valid[0].sum()))
    row["stats"].update(stats)
    row.update(sha256=digest, valid_patches=stats["valid_patches"])
    docs["checks"]["rows"][i].update(feature_sha256=digest, bytes=len(raw), **stats)
    if not changed:
        row["source_feature_sha256"] = docs["job"]["frames"][i]["source_feature_sha256"] = digest
        docs["original_index"]["entries"][i].update(sha256=digest, valid_patches=stats["valid_patches"])
        docs["original_checks"]["rows"][i].update(feature_sha256=digest, bytes=len(raw),
                                                  boundary_mass=.25, **stats)
    return f, w


class F3VersionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scope, cls.files, cls.pins, cls.windows, cls.normal, cls.inner = scale_fixture()
        cls.manifest = make_manifest(cls.scope, cls.files, cls.pins)
        cls.pin = fingerprint(cls.manifest)

    def _docs(self):
        return {k: json.loads(v) for k, v in self.files.items()}

    def _plan(self, inner):
        return preview_dependencies(self.scope, self.manifest, self.pin, self.windows, self.normal, inner)

    def test_scale_and_normal_dependencies(self):
        rows = self.manifest["frames"]
        self.assertEqual(Counter(r["origin"] for r in rows),
                         {"original_bytes": 640, "confirmed_mask_encoding": 282})
        self.assertTrue(all(r["status"] == "review" and r["quality_sha256"]
                            and r["source_quality_sha256"] for r in rows))
        source = {(r["fruit_id"], r["week"]): r["origin"] for r in rows}
        history = {(f, f"week_{s:02d}") for f, t in self.windows for s in range(t-2, t+1)}
        self.assertEqual(Counter(source[k] for k in (history | self.normal) - self.inner.keys()),
                         {"original_bytes": 290, "confirmed_mask_encoding": 74})
        self.assertEqual(Counter(source[k] for k in self.normal - self.inner.keys()),
                         {"original_bytes": 145, "confirmed_mask_encoding": 32})
        self.assertEqual((len(self.inner), len(self.normal & self.inner.keys())), (176, 8))
        plan = self._plan(self.inner)
        self.assertEqual((plan["frames"], len(plan["groups"]), len(plan["windows"])), (540, 49, 394))
        # Replacing a bank-only key must alter both the affected banks and downstream windows.
        inner = self.inner.copy()
        inner[min(self.normal & inner.keys())] = fingerprint("updated-bank-only")
        revised = self._plan(inner)
        for field in ("groups", "windows"):
            self.assertNotEqual(plan[field], revised[field])

    def test_incomplete_or_extra_inner_never_falls_back(self):
        missing = self.inner.copy()
        del missing[min(self.normal & missing.keys())]
        extra = self.inner.copy()
        extra[min(self.normal - extra.keys())] = fingerprint("extra")
        for bad in (missing, extra):
            with self.assertRaises(ValueError):
                self._plan(bad)

    def test_external_digest_and_fold(self):
        with self.assertRaises(ValueError):
            make_manifest(replace(self.scope, fold=2), self.files, self.pins)
        for k in self.pins:
            with self.subTest(pin=k), self.assertRaises(ValueError):
                make_manifest(self.scope, self.files, dict(self.pins, **{k: fingerprint("untrusted")}))
        with self.assertRaises(ValueError):
            preview_dependencies(self.scope, self.manifest, fingerprint("stale"),
                                 self.windows, self.normal, self.inner)

    def test_rebound_incompatible_config_and_role(self):
        for field, value in (("feature_dim", 512), ("dinov3_commit", "d"*40), ("fold", 4),
                             ("inner_trees", [10]), ("component", "largest_8_connected")):
            docs = self._docs()
            docs["index"]["config"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                make_manifest(*_repin(self.scope, docs))
        docs = self._docs()
        for file, rows in (("original_index", "entries"), ("job", "frames"),
                           ("index", "entries"), ("checks", "rows")):
            docs[file][rows][0]["role"] = "evaluation"
        with self.assertRaises(ValueError):
            make_manifest(*_repin(self.scope, docs))

    def test_support_order_and_consistent_but_future_support(self):
        docs = self._docs()
        docs["index"]["entries"][0]["support"].reverse()
        with self.assertRaises(ValueError):
            make_manifest(*_repin(self.scope, docs))
        docs = self._docs()
        job = docs["job"]
        extra = next(k for k in job["support_assets"] if k.startswith("week_07__"))
        job["frames"][0]["support"].append(extra)
        for name in ("original_index", "index"):
            docs[name]["entries"][0]["support"].append(dict(week="week_07", fruit_id=extra.split("__")[1]))
        docs["original_checks"]["rows"][0]["support_max_week"] = "week_07"
        docs["index"]["entries"][0]["support_max_week"] = "week_07"
        with self.assertRaises(ValueError):
            make_manifest(*_repin(self.scope, docs))

    def test_provenance_and_false_reuse(self):
        for field in ("source_feature_sha256", "source_mask_sha256", "source_config_sha256", "sha256"):
            docs = self._docs()
            rows = docs["index"]["entries"]
            i = next(i for i, row in enumerate(rows) if row["origin"] == "original_bytes")
            rows[i][field] = fingerprint("substitution")
            if field == "sha256":
                docs["checks"]["rows"][i]["feature_sha256"] = rows[i][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                make_manifest(*_repin(self.scope, docs))

    def test_original_and_reencoded_npz(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            docs = self._docs()
            old = self.pins["source_config_sha256"]
            original = _sample(root, docs, False, old)
            # The revised configuration depends on the job, which pins the original bytes.
            scope, _, _ = _repin(self.scope, docs)
            revised = _sample(root, docs, True, scope.config)
            scope, files, pins = _repin(scope, docs)
            manifest = make_manifest(scope, files, pins)
            pin = fingerprint(manifest)
            for key in (original, revised):
                vectors, xy = read_review_frame(root, scope, manifest, pin, key)
                self.assertEqual((vectors.shape, xy.shape), ((3, 1024), (3, 4)))
                np.testing.assert_array_equal(xy[:, :2], [[0, 0], [1, 43], [2, 86]])
            # Even with matching external file and row hashes, an old config inside
            # a re-encoded NPZ must fail the per-frame configuration check.
            _sample(root, docs, True, old)
            scope, files, pins = _repin(scope, docs)
            manifest = make_manifest(scope, files, pins)
            with self.assertRaises(ValueError):
                read_review_frame(root, scope, manifest, fingerprint(manifest), revised)

    def test_no_promotion_missing_rows_duplicates_or_conflicting_qc(self):
        for name, field, value in (("index", "training_allowed", True), ("index", "ready", False),
                                   ("row", "normal_bank_allowed", True), ("row", "status", "ready"),
                                   ("row", "time_verified", True), ("row", "origin", "unknown"),
                                   ("row", "fold", 1), ("row", "config_sha256", fingerprint("unknown")),
                                   ("quality", "mask_sha256", fingerprint("replacement")),
                                   ("quality", "valid_patches", True)):
            docs = self._docs()
            refs = dict(index=docs["index"], row=docs["index"]["entries"][0],
                        quality=docs["checks"]["rows"][0])
            refs[name][field] = value
            with self.subTest(name=name, field=field), self.assertRaises(ValueError):
                make_manifest(*_repin(self.scope, docs))
        for replace_row in (True, False):
            docs = self._docs()
            rows = docs["original_checks"]["rows"]
            if replace_row:
                rows[-1] = rows[0]
            else:
                rows.pop()
            with self.assertRaises(ValueError):
                make_manifest(*_repin(self.scope, docs))

    def test_manifest_exclusive_and_no_real_release(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = root / "frames.json"
            pin = write_manifest(path, self.scope, self.files, self.pins)
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), self.pin)
            with self.assertRaises(FileExistsError):
                write_manifest(path, self.scope, self.files, self.pins)
            doc = json.loads(path.read_bytes())
            with self.assertRaises(ValueError):
                inspect_review(root, self.scope, doc, pin)
            doc["status"] = "ready"
            with self.assertRaises(ValueError):
                preview_dependencies(self.scope, doc, fingerprint(doc), self.windows, self.normal, self.inner)

    def test_no_outer_as_inner_and_no_normal_duplicates(self):
        outer = {(r["fruit_id"], r["week"]): r for r in self.manifest["frames"]}
        bad = self.inner.copy()
        key = min(bad)
        for value in (outer[key]["sha256"], outer[key]["source_feature_sha256"], fingerprint(outer[key])):
            bad[key] = value
            with self.assertRaises(ValueError):
                self._plan(bad)
        with self.assertRaises(ValueError):
            preview_dependencies(self.scope, self.manifest, self.pin, self.windows,
                                 [*self.normal, min(self.normal)], self.inner)

    def test_local_qc_change_propagates_only_to_dependent_groups(self):
        before = self._plan(self.inner)
        docs = self._docs()
        f, w = min(self.normal - self.inner.keys())
        target = next(q for q in docs["original_checks"]["rows"] if q["key"] == f"{w}__{f}")
        target["seg_seconds"] += .25
        files = dict(self.files, original_checks=_canonical(docs["original_checks"]))
        pins = dict(self.pins, original_checks=sha256(files["original_checks"]).hexdigest())
        manifest = make_manifest(self.scope, files, pins)
        after = preview_dependencies(self.scope, manifest, fingerprint(manifest),
                                     self.windows, self.normal, self.inner)
        self.assertNotEqual(before["bank_versions_sha256"], after["bank_versions_sha256"])
        for a, b in zip(before["groups"], after["groups"], strict=True):
            included = a["exclude"] != int(f.split("_")[0]) and int(w[-2:]) <= a["origin"] - 2
            self.assertEqual(a["bank_sha256"] != b["bank_sha256"], included)
        for a, b in zip(before["windows"], after["windows"], strict=True):
            used = a["fruit_id"] == f and a["origin"] - 2 <= int(w[-2:]) <= a["origin"]
            self.assertEqual(a["history_sha256"] != b["history_sha256"], used)
            self.assertEqual(a["window_sha256"] != b["window_sha256"], used or a["bank_sha256"] != b["bank_sha256"])
