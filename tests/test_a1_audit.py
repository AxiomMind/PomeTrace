"""本地首轮分工与脱敏统计。仅用合成记录。"""
import json
import unittest

from src.vision.a1_audit import pilot_counts, mask_counts


class PilotAudit(unittest.TestCase):
    def setUp(self):
        self.plan = [
            dict(fruit_id="example", week="week_01", owner="A", co_review="B"),
            dict(fruit_id="example", week="week_02", owner="D", co_review="A"),
            dict(fruit_id="excluded", week="week_03", owner="A", co_review=None),
        ]
        self.rows = [
            dict(fruit_id="example", week="week_01", role="主标", stage="健康期",
                 scratch="有", note="PRIVATE", ai_seen=True),
            dict(fruit_id="example", week="week_02", role="复标", stage="待复核",
                 scratch="无", peer_seen=True),
        ]
        self.labels = dict(member="A", rows=self.rows, ai_viewed=["example@week_01"],
                           peer_viewed=["example@week_01", "example@week_02"])

    def test_distinct_exposures_and_unresolved(self):
        summary = pilot_counts(self.plan, self.labels)
        self.assertEqual((summary["primary"], summary["secondary"]), (1, 1))
        self.assertEqual(summary["resolved"], 1)
        self.assertEqual(summary["peer_seen_true"], 1)
        self.assertEqual(summary["peer_viewed"], 2)
        self.assertEqual(summary["first_independent_recorded"], 0)
        for private in ("example", "PRIVATE", "week_01"):
            self.assertNotIn(private, json.dumps(summary))

    def test_wrong_inputs(self):
        for rows in (self.rows[:1], self.rows * 2, [self.rows[0], self.rows[0]],
                     [self.rows[0], dict(self.rows[1], role="主标")],
                     [self.rows[0], dict(self.rows[1], stage="")]):
            with self.assertRaises(ValueError):
                pilot_counts(self.plan, dict(self.labels, rows=rows))
        with self.assertRaises(ValueError):
            pilot_counts(self.plan, dict(self.labels, member="B"))
        with self.assertRaises(ValueError):
            pilot_counts(self.plan, dict(self.labels, peer_viewed=["excluded@week_03"]))

    def test_fold_coverage(self):
        items = dict(a=dict(role="support", tree=1, tags=["远景"]),
                     b=dict(role="evaluation", tree=2, tags=["高光", "遮挡"]))
        fold = dict(support=["a"], evaluation=["b"])
        summary = mask_counts(dict(items=items, folds=[fold]))
        self.assertEqual(summary["evaluation"]["tags"]["远景"], 0)
        self.assertEqual(summary["evaluation"]["n"], 1)
        self.assertEqual(summary["folds"][0]["tags"]["高光"], 1)
        with self.assertRaises(ValueError):
            mask_counts(dict(items=items, folds=[fold, fold]))
        items["a"]["tree"] = 2
        with self.assertRaises(ValueError):
            mask_counts(dict(items=items, folds=[fold]))
