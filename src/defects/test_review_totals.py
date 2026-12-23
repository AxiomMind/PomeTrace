"""Synthetic regression cases. No image or annotation files are loaded."""
import unittest
from copy import deepcopy

from src.defects.review_totals import totals


class ReviewTotals(unittest.TestCase):
    def setUp(self):
        self.records = []
        self.doc = dict(schema="pt2-consolidated-v1", batch="mock", pending=0, review_complete=True,
                        unflagged_primary_count=1, training_allowed=False, scoring_allowed=False,
                        tuning_allowed=False, prediction_allowed=False, normal_bank_allowed=False,
                        all_labels_approved_for_model_use=False, rows=[])
        for i, mode in enumerate(("unflagged_primary", "resolved_pending", "retained", "revised")):
            old = dict(fruit_id=f"mock{i}", week="week_01", source_type="ai_assisted",
                       stage="待复核" if i == 1 else "健康期", scratch="无")
            flags = ([], ["stage"], ["prior_change"], ["prior_change"])[i]
            ref = dict(task_sha256="a"*64, submission_sha256="b"*64, image_sha256=str(i)*64)
            self.records.append(dict(primary=old, flags=flags, member="B", batch="mock",
                                     prior=dict(stage="初发期", scratch="无") if i >= 2 else None, **ref))
            self.doc["rows"].append(dict(fruit_id=old["fruit_id"], week=old["week"], primary_member="B",
                primary_source=old["source_type"], stage="发病期" if i == 3 else "健康期", scratch="无",
                training_allowed=False, scoring_allowed=False, annotation_status=mode,
                joint_fields=["stage"] if flags else [], review_id=f"B-mock{i}-week_01" if flags else None,
                **ref))

    def test_summary(self):
        before = deepcopy(self.records)
        out = totals(self.records, self.doc)
        self.assertEqual(out["revised_fields"], {"stage": 1})
        self.assertEqual(out["resolved_fields"], {"stage": 1})
        self.assertEqual(out["healthy_without_scratch"], 3)
        self.assertEqual(self.records, before)
        self.assertNotIn("mock", str(out))

    def test_fields_and_provenance(self):
        for i, patch in ((0, dict(scratch="有")), (1, dict(stage="待复核")), (2, dict(scratch="有")),
                         (3, dict(review_id=None)), (3, dict(submission_sha256="x"*64)),
                         (1, dict(training_allowed=True))):
            d = deepcopy(self.doc)
            d["rows"][i].update(patch)
            with self.subTest(i=i, patch=patch), self.assertRaises(ValueError):
                totals(self.records, d)

    def test_incomplete_or_duplicate(self):
        for rows in (self.doc["rows"][:-1], self.doc["rows"] + self.doc["rows"][:1]):
            with self.assertRaises(ValueError):
                totals(self.records, dict(self.doc, rows=rows))

    def test_model_release_rejected(self):
        with self.assertRaises(ValueError):
            totals(self.records, dict(self.doc, normal_bank_allowed=True))

    def test_count_types(self):
        for name, values in (("pending", (False, 0.0, "0", None, -1)),
                             ("unflagged_primary_count", (True, 1.0, "1", None, -1))):
            for value in values:
                with self.subTest(field=name, value=value), self.assertRaises(ValueError):
                    totals(self.records, {**self.doc, name: value})

    def test_zero_primary_count(self):
        reviewed = self.records[1:]
        doc = dict(self.doc, rows=self.doc["rows"][1:], unflagged_primary_count=0)
        self.assertEqual(totals(reviewed, doc)["frames"], 3)
        with self.assertRaises(ValueError):
            totals(reviewed, dict(doc, unflagged_primary_count=False))
