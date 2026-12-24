import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from openpyxl import load_workbook
from src.vision import a3


class Delivery(unittest.TestCase):
    def setUp(self):
        self.sources, self.rows = a3.mock()

    def test_export(self):
        with TemporaryDirectory() as d:
            result = a3.export(self.sources, self.rows, Path(d))
            book = load_workbook(Path(d)/"mock-result1.xlsx")
            values = list(book.active.values)
            self.assertEqual(values[0], ("周数", "果实编号", "果实阶段"))
            self.assertEqual(len(values), 2657)
            self.assertEqual(len(set(r[:2] for r in values[1:])), 2656)
            self.assertEqual(result["excluded"], 3)
            self.assertEqual(sum(v["n"] for v in result["folds"].values()), 2656)
            self.assertEqual(len(result["trees"]), 10)
            self.assertGreater(result["overall"]["mae"], 0)
            self.assertEqual(values[1][2], "健康期")
            self.assertEqual(self.rows[0]["auto"], 1)

    def test_reject(self):
        for change in [dict(fold=0), dict(fold=2), dict(auto=True), dict(truth=-1),
                       dict(review=2, reason=" "), dict(cutoff=2), dict(scratch=1)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                a3.validate(self.sources, [dict(self.rows[0], **change)] + self.rows[1:])

    def test_coverage(self):
        for rows in [self.rows[:-1], self.rows + self.rows[:1],
                     self.rows[:-1] + [dict(self.rows[-1], key=self.sources[-1]["key"])]]:
            with self.assertRaises(ValueError):
                a3.validate(self.sources, rows)

    def test_missing(self):
        stats = a3.score([dict(truth=0, auto=1)])
        self.assertIsNone(stats["onset_recall"])
        self.assertIsNone(stats["macro_f1"])
        self.assertEqual(stats["counts"], [1, 0, 0])

    def test_scratch(self):
        rows = [dict(scratch=True, truth=i, auto=j) for i,j in [(0,1),(0,0),(1,0),(2,1)]]
        stats = a3.scratch_errors(rows)
        for v in stats.values():
            self.assertEqual(v, dict(n=2, errors=1, rate=.5))
        self.assertIsNone(a3.scratch_errors([])["mixed_fn"]["rate"])

    def test_metrics(self):
        stats = a3.score([dict(truth=i, auto=j) for i,j in [(0,0),(1,0),(1,1),(2,2)]])
        self.assertAlmostEqual(stats["macro_f1"], 7/9)
        self.assertEqual(stats["onset_recall"], .5)
        self.assertEqual(stats["mae"], .25)
