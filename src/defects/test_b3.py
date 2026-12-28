import copy
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from io import BytesIO
from pathlib import Path

from openpyxl import Workbook, load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b3


class B3(unittest.TestCase):
    def setUp(self):
        self.groups = [[7, 3], [9, 4], [8, 2], [10, 1], [5, 6]]
        self.truth = []
        self.pred = {name: [] for name in b3.VARIANTS}
        for i, ((s, h), (p, q)) in enumerate([
                ((0, 1), (1, 1)), ((1, 1), (0, 1)), ((2, 1), (2, 0)),
                ((0, 0), (0, 1)), ((1, 0), (1, 0))]):
            k = dict(fruit_id=f"{self.groups[i][0]}_99999", week="week_03", fold=i+1)
            self.truth.append(dict(k, stage=s, scratch=h, reviewed=True, evaluation_allowed=True))
            for name in b3.VARIANTS:
                self.pred[name].append(dict(k, stage=p, scratch=None if name == "no_scratch" else q))
        self.allowed = set(b3.index(self.truth))

    def compare(self):
        return b3.compare(self.truth, self.pred, self.allowed, self.groups)

    def test_metrics(self):
        self.pred["full"].reverse()
        results = self.compare()
        m = results["full"]["pooled"]
        self.assertEqual(m["disease_fp_on_pure"]["value"], 1)
        self.assertEqual(m["early_recall"]["value"], .5)
        self.assertEqual(m["disease_miss_on_mixed"]["value"], .5)
        self.assertEqual(m["scratch"]["miss_on_mixed"]["value"], .5)
        self.assertEqual(m["scratch"]["either_missed_on_mixed"]["value"], 1)
        for k in ("precision", "recall", "f1"):
            self.assertAlmostEqual(m["scratch"][k]["value"], 2/3)
        self.assertIsNone(results["no_scratch"]["pooled"]["scratch"])
        self.assertIsNone(results["full"]["by_fold"]["1"]["early_recall"]["value"])

    def test_no_candidates(self):
        for variant in ("full", "no_residual"):
            for r in self.pred[variant]:
                r["scratch"] = 0
        m = self.compare()["full"]["pooled"]["scratch"]
        self.assertIsNone(m["precision"]["value"])
        self.assertEqual(m["f1"]["value"], 0)

    def test_pure_and_mixed_denominators_include_only_applicable_rows(self):
        # Mixed cases include both disease stages, and simultaneous misses count only once.
        self.pred["full"][1]["scratch"] = 0
        r = self.compare()["full"]
        m = r["pooled"]
        self.assertEqual(m["disease_fp_on_pure"], dict(numerator=1, denominator=1, value=1))
        self.assertEqual(m["disease_miss_on_mixed"], dict(numerator=1, denominator=2, value=.5))
        self.assertEqual(m["scratch"]["either_missed_on_mixed"],
                         dict(numerator=2, denominator=2, value=1))
        empty = dict(numerator=0, denominator=0, value=None)
        healthy = r["by_fold"]["4"]
        self.assertEqual(healthy["disease_miss_on_mixed"], empty)
        self.assertEqual(healthy["disease_fp_on_pure"], empty)
        self.assertEqual(healthy["scratch"]["either_missed_on_mixed"], empty)
        self.assertEqual(r["by_fold"]["5"]["scratch"]["f1"], empty)

    def test_explicit_scoring_denial_beats_evaluation_flag(self):
        for field, value in (("scoring_allowed", False), ("example_only", True),
                             ("status", "review"), ("status", "pending"), ("time_verified", False)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "审定授权"):
                self.truth[0][field] = value
                try:
                    self.compare()
                finally:
                    del self.truth[0][field]

    def test_bad_truth(self):
        for field, v in (("stage", True), ("scratch", -1), ("reviewed", False),
                         ("evaluation_allowed", 1), ("fold", 2), ("week", "week_15"),
                         ("fruit_id", "1_99998")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                rows = copy.deepcopy(self.truth)
                rows[0][field] = v
                b3.compare(rows, self.pred, self.allowed, self.groups)

    def test_different_key_sets(self):
        self.pred["no_residual"].pop()
        with self.assertRaises(ValueError):
            self.compare()

    def test_duplicates(self):
        self.pred["full"][-1] = self.pred["full"][0]
        with self.assertRaises(ValueError):
            self.compare()

    def test_wrong_fold(self):
        self.pred["full"][0]["fold"] = 4
        with self.assertRaises(ValueError):
            self.compare()

    def test_missing_head(self):
        self.pred["no_scratch"][0]["scratch"] = 0
        with self.assertRaises(ValueError):
            self.compare()

    def test_does_not_drop_mixed(self):
        a = Workbook()
        a.active.append((*b3.COLUMNS, "果实阶段"))
        for r in self.truth:
            a.active.append((r["week"], r["fruit_id"], b3.STAGES[r["stage"]]))
        buf = BytesIO()
        a.save(buf)
        content, info = b3.build_workbook(self.pred["full"], self.allowed, buf)
        book = load_workbook(BytesIO(content))
        self.assertEqual(book.sheetnames, ["result4"])
        records = list(book.active.values)
        self.assertEqual(records[0], ("周数", "果实编号"))
        self.assertEqual(records[1:], [("week_03", f"{i}_99999") for i in (7, 9, 10)])
        self.assertEqual(info, dict(covered=5, positive=3, mixed_with_a3=1))

    def test_no_implicit_negative(self):
        for bad in (self.pred["full"][:-1], self.pred["full"]*2, self.pred["no_scratch"]):
            with self.assertRaises(ValueError):
                b3.build_workbook(bad, self.allowed)

    def test_delivery_guards(self):
        self.delivery_case(False)

    def test_recovered_image(self):
        self.delivery_case(True)

    def test_delivery_rejects_mock_even_with_matching_digest(self):
        self.delivery_case(False, mock=True)

    def test_partial_write_never_publishes(self):
        write = Path.write_bytes

        def partial(path, payload):
            write(path, payload[:2])
            raise OSError("disk full")

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "final"
            with patch.object(Path, "write_bytes", partial), self.assertRaises(OSError):
                b3._publish(out, b"fixture")
            self.assertEqual(list(out.iterdir()), [])
            with patch.object(Path, "read_bytes", return_value=b"short"), self.assertRaises(ValueError):
                b3._publish(out, b"fixture")
            self.assertEqual(list(out.iterdir()), [])

    def delivery_case(self, recovered, *, mock=False):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            p = root / "protocol"
            p.mkdir()
            rows = [dict(fruit_id=f"1_{k+90000}", week="week_01", scratch=0)
                    for k in range(2656)]
            raw = b"\n".join(json.dumps(r).encode() for r in rows)
            (p / "labels_template.jsonl").write_bytes(raw)
            sha = lambda b: hashlib.sha256(b).hexdigest()
            a = Workbook()
            if mock:
                a.active.title = "模拟数据_禁止交付"
            a.active.append((*b3.COLUMNS, "果实阶段"))
            extra = dict(fruit_id="2_99999", week="week_02")
            issues = json.dumps(dict(extra, issue="解码失败")).encode()
            (p / "issues.jsonl").write_bytes(issues)
            if recovered:
                rows.append(dict(extra, scratch=1))
            for r in rows:
                a.active.append((r["week"], r["fruit_id"], b3.STAGES[0]))
            stage = root / "simulated.xlsx"
            a.save(stage)
            data = dict(schema="b3-v1", purpose="delivery", approved=True, synthetic=False,
                        result1_sha256=sha(stage.read_bytes()), protocol_sha256=sha(raw),
                        rows=rows, recovered=[extra] if recovered else [], issues_sha256=sha(issues))
            doc = root / "input.json"

            def execute(pin=None, **changes):
                doc.write_text(json.dumps(dict(data, **changes)))
                return b3.run(root, doc, pin or sha(doc.read_bytes()), deliver=True, stage_file=stage)

            if mock:
                with self.assertRaisesRegex(ValueError, "模拟"):
                    execute()
                self.assertFalse((root / "final").exists())
                return

            for bad in (dict(delivery_allowed=False), dict(reviewed=False),
                        dict(rows=[dict(rows[0], delivery_allowed=False), *rows[1:]]),
                        dict(rows=[dict(rows[0], reviewed=False), *rows[1:]])):
                with self.assertRaisesRegex(ValueError, "禁止交付"):
                    execute(**bad)
            for bad in (dict(approved=False), dict(synthetic=True), dict(purpose="evaluation"),
                        dict(result1_sha256="x"), dict(protocol_sha256="wrong"), dict(pin="0"*64)):
                with self.subTest(change=bad), self.assertRaises(ValueError):
                    execute(**bad)
            self.assertFalse((root / "final").exists())
            subset = raw.splitlines()[0]
            (p / "labels_template.jsonl").write_bytes(subset)
            with self.assertRaisesRegex(ValueError, "2656"):
                execute(protocol_sha256=sha(subset), rows=rows[:1])
            (p / "labels_template.jsonl").write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "非解码失败"):
                execute(recovered=[dict(extra, week="week_04")])
            for change in (dict(a3_scratch_sha256="0"*64), dict(a3_scratch_sha256=None),
                           dict(rows=[dict(rows[0], input_max_week=2), *rows[1:]]),
                           dict(rows=[dict(rows[0], synthetic=True), *rows[1:]])):
                with self.assertRaises(ValueError):
                    execute(**change)
            self.assertFalse((root / "final").exists())
            pin = sha(json.dumps(sorted([r["week"], r["fruit_id"], r["scratch"]] for r in rows),
                                 separators=(",", ":")).encode())
            result = execute(a3_scratch_sha256=pin) if recovered else execute()
            self.assertEqual(result["positive"], int(recovered))
            self.assertEqual(result["scratch_sha256"], pin)
            self.assertIs(result["a3_scratch_checked"], recovered)
            self.assertEqual(result["sha256"], sha((root / "final/result4.xlsx").read_bytes()))
            with self.assertRaises(FileExistsError):
                execute()


if __name__ == "__main__":
    unittest.main()
