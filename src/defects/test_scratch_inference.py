"""In-memory B2 to A3/B3 contract tests. No features or delivery files."""
from hashlib import sha256
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.defects import scratch_inference as export


class ScratchInferenceTests(unittest.TestCase):
    def setUp(self):
        self.keys = {("7_1", "week_14"), ("3_1", "week_01")}
        self.rows = [dict(fruit_id=f, week=w, input_max_week=int(w[-2:]), role="eval",
                          status="ready", training_allowed=False, prediction_allowed=True,
                          delivery_allowed=True, synthetic=False, time_verified=True)
                     for f, w in sorted(self.keys, reverse=True)]
        self.head = SimpleNamespace(training=False, scratch=object(), fields=self.fields)

    def fields(self, output, *, threshold):
        self.assertEqual(threshold, 0.6)
        return [dict(scratch=v, stage=2) for v in output["scratch_logits"]]

    def export(self, *, trees=(1, 2), values=(1, 0)):
        batch = (1, trees, self.head, self.rows, {"scratch_logits": values})
        with patch.object(export, "_delivery_scope", return_value=(self.keys, [[7, 3]])):
            return export.scratch_payload([batch], threshold=0.6, protocol="unused")

    def test_order_negative_and_bytes(self):
        raw, pin = self.export()
        self.assertEqual(pin, sha256(raw).hexdigest())
        rows = json.loads(raw)
        self.assertEqual([(r["week"], r["scratch"]) for r in rows], [("week_01", 0), ("week_14", 1)])
        self.assertNotIn("stage", rows[0])

    def test_reject_leak_or_missing_permission(self):
        original = self.rows[0]
        for change in (dict(role="train"), dict(status="review"), dict(synthetic=True),
                       dict(training_allowed=True), dict(delivery_allowed=False), dict(fold=2),
                       dict(prediction_allowed=False), dict(time_verified=False),
                       dict(input_max_week=15), dict(input_max_week=True), self.rows[1]):
            self.rows[0] = dict(original, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.export()
        self.rows[0] = original
        with self.assertRaises(ValueError):
            self.export(trees=[1, 7])
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.export(values=[1])

    def test_no_implicit_negative(self):
        for values in (None, [1, None], [False, 1], [1]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.export(values=values)
        self.head.scratch = None
        with self.assertRaises(ValueError):
            self.export()
