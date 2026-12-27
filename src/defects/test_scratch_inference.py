"""In-memory B2 to A3/B3 contract tests. No features or delivery files."""
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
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

    def test_no_mixed_variants_across_folds(self):
        self.head.variant = "full"
        other = SimpleNamespace(**{**vars(self.head), "variant": "no_residual"})
        batches = [(1, [1], self.head, self.rows[:1], {"scratch_logits": [1]}),
                   (2, [1], other, self.rows[1:], {"scratch_logits": [0]})]
        with self.assertRaisesRegex(ValueError, "消融"):
            export._collect(batches, 0.6, self.keys, [[7], [3]])

    @unittest.skipUnless(find_spec("torch"), "PyTorch is optional")
    def test_pinned_cpu_batch(self):
        import torch

        class Head(torch.nn.Module):
            def __init__(self, variant, sources):
                super().__init__()
                self.variant = variant
                self.scratch = torch.nn.Linear(1, 1, bias=False)

            def forward(self, patches):
                if not torch.is_inference_mode_enabled():
                    raise AssertionError("inference_mode required")
                return {"scratch_logits": self.scratch(patches).flatten()}

            def fields(self, out, *, threshold):
                return [dict(scratch=int(x >= threshold)) for x in out["scratch_logits"].sigmoid()]

        def load(weight, *, tamper=False):
            buf = BytesIO()
            torch.save({"scratch.weight": torch.tensor([[weight]])}, buf)
            common = dict(method="A2-4", model_sources={})
            doc = dict(fold=1, training_trees=[1], last_fit_week=9, variant="no_residual",
                       scratch_supervision=True, residual=False, b2_sha256=None,
                       common_config=common, common_config_sha256=export.fingerprint(common),
                       weights_sha256=sha256(buf.getvalue()).hexdigest())
            receipt = json.dumps(doc).encode()
            with patch.object(Path, "is_file", return_value=True), patch.object(
                    Path, "read_bytes", side_effect=[receipt, b"bad" if tamper else buf.getvalue()]), \
                    patch.object(export, "_head", Head):
                return export.load_scratch_head("unused", completed_sha256=sha256(receipt).hexdigest())

        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            load(1., tamper=True)
        batch = load(1.)
        x = torch.tensor([[1.], [-1.]])
        with patch.object(export, "_delivery_scope", return_value=(self.keys, [[7, 3]])):
            raw, _ = export.scratch_payload([batch(self.rows, patches=x)], threshold=0.6, protocol="unused")
            self.assertEqual([r["scratch"] for r in json.loads(raw)], [0, 1])
            mixed = [batch(self.rows[:1], patches=x[:1]), load(-1.)(self.rows[1:], patches=x[1:])]
            with self.assertRaisesRegex(ValueError, "同折模型"):
                export.scratch_payload(mixed, threshold=0.6, protocol="unused")
            self.rows[0]["status"] = "review"
            with patch.object(Head, "forward", side_effect=AssertionError), self.assertRaises(ValueError):
                export.scratch_payload([batch(self.rows, patches=x)], threshold=0.6, protocol="unused")
