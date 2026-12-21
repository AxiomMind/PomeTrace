"""Offline projection tests, synthetic inputs only."""
import unittest
from copy import deepcopy

from src.defects import freeze
from src.defects import test_review_totals


def fixture():
    obj = test_review_totals.ReviewTotals()
    obj.setUp()
    doc = dict(obj.doc, blind_replacement_approved=False)
    return obj.records, doc, {freeze.key(r) for r in doc["rows"]}


class FreezeTest(unittest.TestCase):
    def test_stable_private_projection(self):
        records, snapshot, keys = fixture()
        before = deepcopy(snapshot)
        doc, stats = freeze.project(records, snapshot, keys)
        self.assertEqual(before, snapshot)
        self.assertEqual(doc["rows"][0]["source"], "single_primary")
        self.assertFalse(doc["independent_agreement"])
        self.assertEqual(stats["stage_by_scratch"]["健康期"]["无"], 3)
        snapshot["rows"].reverse()
        raw = freeze.serialize(doc)
        self.assertEqual(raw, freeze.serialize(freeze.project(records, snapshot, keys)[0]))
        for token in (b"member", b"sha256", b"primary_source", b"note", b"participants"):
            self.assertNotIn(token, raw)
        for permission in ("training", "scoring", "tuning", "prediction", "normal_bank"):
            self.assertIs(doc[permission + "_allowed"], False)
        self.assertTrue(all(r["training_allowed"] is False for r in doc["rows"]))

    def test_different_expected_scope_or_policy(self):
        records, doc, keys = fixture()
        with self.assertRaises(ValueError):
            freeze.project(records, doc, set(sorted(keys)[1:]) | {("other", "week_01")})
        with self.assertRaises(ValueError):
            freeze.project(records, dict(doc, blind_replacement_approved=True), keys)

    def test_csv(self):
        head = b"fruit_id,week\r\n"
        row = b"mock,week_01\r\n"
        self.assertEqual(freeze.expected_keys(head + row), {("mock", "week_01")})
        for raw in (b"", row, head, head + row + row, head + row + b",week_02", head + b"a,b,c"):
            with self.assertRaises(ValueError):
                freeze.expected_keys(raw)
