"""Only synthetic metadata. No real grant, sample, GPU or training."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.vision.a2_qc11 import approval, digest, key, publish, routes


def source(tree, revised=False):
    f = f"{tree}_9000"
    row = dict(fruit_id=f, week="week_02", role="inner_val" if tree == 9 else "inner_train",
               revision=revised, image_sha256="a"*64, mask_sha256="b"*64, sha256="c"*64,
               source_feature_sha256="d"*64, revision_chain_sha256="e"*64,
               is_pilot=False, status="review", support=[dict(week="week_01", fruit_id="6_8100")])
    return dict(row, key=key(row), path=key(row)+".npz")


class QC11(unittest.TestCase):
    def setUp(self):
        a, b = source(1), source(9, True)
        self.k = key(b)
        self.holds = [("2_9000", "week_02"), ("4_9000", "week_02")]
        self.job = {key(r): dict(r, support=["week_01__6_8100"]) for r in (a, b, source(2), source(4))}
        self.delta = dict(b, keys=[self.k], approved=True, purpose="single_reviewed_mask_reencode")
        self.review = dict(entries=[a,b], override_keys=[self.k],
                           locations={key(a): "parent", self.k: "delta"})

    def test_only_the_pinned_validation_revision_can_switch_directory(self):
        args = (self.job, self.holds, self.delta)
        self.assertEqual(len(routes(self.review, *args)), 2)
        for field, value in (("sha256", "d"*64), ("mask_sha256", "f"*64), ("revision", False),
                             ("path", "../frame.npz"), ("role", "inner_train"), ("support", [])):
            review = copy.deepcopy(self.review)
            review["entries"][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                routes(review, *args)
        self.review["locations"][self.k] = "parent"
        with self.assertRaises(ValueError):
            routes(self.review, *args)

    def test_hold_substitution_rejected_even_with_same_count(self):
        with self.assertRaises(ValueError):
            routes(self.review, self.job, [self.holds[0], ("1_9000", "week_02")], self.delta)

    def test_extraction_or_review_cannot_publish(self):
        for wrong in (self.delta, self.review, dict(issued=True, approved=True, role="inner")):
            with self.assertRaises(ValueError):
                approval(dict(req={}), wrong)

    def test_row_permission_cannot_be_widened_by_global_grant(self):
        req = dict(proposed_version="release-test", allowlist_sha256="0"*64,
                   quality_precheck_sha256="1"*64, source_sha256="2"*64, config_sha256="3"*64,
                   weights_sha256="4"*64, review_index_sha256="5"*64, plan_sha256="6"*64)
        dec = dict(fruit_id="9_9000", week="week_02", include=True, quality_accepted=True,
                   time_verified=True, validation_allowed=True, training_allowed=False,
                   normal_bank_allowed=False, evaluation_allowed=False, scoring_allowed=False,
                   evidence_sha256="7"*64)
        data = dict(req=req, request_pin="8"*64, entries={self.k: dict(dec)},
                    requested={self.k: dict(requested_bank_candidate=False, bank_only_offsets_proposed=[])})
        grant = dict(req, schema="a2-fold-grant-v1", approved=True, issued=True, role="train",
                     fold=1, cutoff=10, inner_trees=[9], purpose="supervised_training",
                     release="release-test", request_sha256="8"*64, scope_sha256="0"*64,
                     quality_sha256="1"*64, synthetic=False, training_allowed=True, validation_allowed=True,
                     quality_accepted=True, time_verified=True, publication_allowed=True,
                     normal_bank_allowed=True, residual_export_allowed=True, scoring_allowed=False,
                     evaluation_allowed=False, rows=[dec])
        self.assertEqual(approval(data, grant)[self.k], dec)
        for change in (dict(training_allowed=True), dict(normal_bank_allowed=True),
                       dict(excluded_patches=[2]), dict(evidence_sha256="0"*64)):
            with self.assertRaises(ValueError):
                approval(data, dict(grant, rows=[dict(dec, **change)]))
        with self.assertRaises(ValueError):
            approval(data, dict(grant, request_sha256="9"*64))

    def test_staged_copy_picks_delta_and_keeps_parent_immutable(self):
        # Isolate file routing from the separate approval and tensor tests.
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            parent, delta = root / "parent", root / "delta"
            parent.mkdir()
            delta.mkdir()
            dest = root / "release-test" / "fold_1"
            entries = {}
            for row in self.review["entries"]:
                (parent / row["path"]).write_bytes(b"original")
                if row["revision"]:
                    (delta / row["path"]).write_bytes(b"replacement")
                row["sha256"] = digest(b"replacement" if row["revision"] else b"original")
                entries[row["key"]] = row
            (parent / "candidates.json").write_bytes(b"old")
            (delta / "review-index.json").write_bytes(b"new")
            grant = root / "grant.json"
            grant.write_bytes(b'{"release":"release-test","quality_sha256":"test"}')
            data = dict(req=dict(source_sha256=digest(b"old"), review_index_sha256=digest(b"new"),
                                 config_sha256="x"), cfg=dict(groups_sha256="g", frozen_sha256="f",
                                 allowlist_sha256="p"), ledger=dict(excluded=[], counts={}),
                        routes=self.review["locations"], entries=entries, job=b"job", refresh=b"refresh")
            decisions = {k: dict(training_allowed=k != self.k, validation_allowed=k == self.k,
                                 normal_bank_allowed=False) for k in entries}
            args = data, grant, digest(grant.read_bytes()), parent, delta, dest
            with patch("src.vision.a2_qc11.approval", return_value=decisions), \
                    patch("src.vision.a2_qc11.check_npz"):
                publish(*args)
                with self.assertRaises(ValueError):
                    publish(*args)
            path = entries[self.k]["path"]
            self.assertEqual((parent / path).read_bytes(), b"original")
            self.assertEqual((dest / path).read_bytes(), b"replacement")
            self.assertEqual((dest / "job.json").read_bytes(), b"job")
            self.assertEqual((dest / "F1-dev.grant.json").read_bytes(), b"refresh")
            result = json.loads((dest / "index.json").read_bytes())
            self.assertEqual(result["provenance"]["train"]["source_sha256"], digest(b"old"))
