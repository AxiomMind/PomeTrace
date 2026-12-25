import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from src.vision.a2_preflight import BASE, WEIGHT_SHA256, inspect_permit, reconcile, schedule


class Offline(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.req = schedule()
        self.req.update(weights_sha256=WEIGHT_SHA256, eval_granted=False)
        self.plan = dict(schema="A2-plan-only-v1", baseline=BASE,
                         weights_sha256=WEIGHT_SHA256, folds=[])
        groups = json.loads((Path(__file__).resolve().parents[1] / "protocol/folds.json").read_bytes())
        for item, held in zip(self.req["evaluation"], groups, strict=True):
            item.update(held=held, weeks=[8, 9, 10], evaluation_allowed=False,
                        training_allowed=False, normal_bank_allowed=False)
        for r in self.req["train"]:
            f = r["fold"]
            task = dict(fold=f, cutoff=10, held=groups[f-1], frames=r["frames"],
                        scope_sha256=str(f)*64, config_sha256=str(f)*64,
                        support_sha256=str(f)*64, estimated_npz_bytes=r["npz_bytes"],
                        status="review", training_allowed=False, extraction_allowed=False)
            r.update(task)
            self.plan["folds"].append(task)

    def save(self, name, data):
        path = self.folder / name
        path.write_text(json.dumps(data), encoding="utf8")
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def rows(self):
        return reconcile(*self.save("request", self.req), self.save("plan", self.plan)[0])

    def test_counts_and_digest(self):
        self.assertEqual(sum(r["frames"] for r in self.rows().values()), 3575)
        with self.assertRaises(ValueError):
            reconcile(self.folder / "request", "0"*64, self.folder / "plan")

    def test_no_eval(self):
        self.req["evaluation"][0]["normal_bank_allowed"] = True
        with self.assertRaises(ValueError):
            self.rows()

    def test_missing_fold(self):
        self.plan["folds"].pop()
        with self.assertRaises(ValueError):
            self.rows()

    def test_changed_support(self):
        self.req["train"][0]["support_sha256"] = "a"*64
        with self.assertRaises(ValueError):
            self.rows()

    def test_synthetic_permit(self):
        rows = self.rows()
        mock = dict(schema="A2-extraction-v1", extraction_allowed=True, scope_sha256="2"*64)
        path, pin = self.save("mock", mock)
        inspect_permit(rows, 2, path, pin)
        for f, digest in [(3, pin), (0, pin), (2, "0"*64)]:
            with self.assertRaises(ValueError):
                inspect_permit(rows, f, path, digest)
        for change in [dict(cutoff=11), dict(fold=3), dict(training_allowed=True),
                       dict(role="eval"), dict(extraction_allowed=False)]:
            with self.assertRaises(ValueError):
                inspect_permit(rows, 2, *self.save("mock", {**mock, **change}))
