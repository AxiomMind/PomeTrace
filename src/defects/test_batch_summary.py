"""只用虚构分工测试汇总，不读取本机标注。"""
import json
import unittest
from copy import deepcopy

from src.defects.batch_summary import digest, summarize, unique


class BatchSummaryTest(unittest.TestCase):
    def setUp(self):
        self.plan, self.rows = {}, []
        self.man = dict(batch="test", members={}, task_hashes={}, training_allowed=False,
                        c_previous_export_sha256="9" * 64)
        for i, member in enumerate("ABCD"):
            fruit = "mock-" + member
            self.plan[fruit, "week_01"] = (member, None)
            old = dict(stage="初发期", scratch="有", note="1") if member == "C" else None
            item = dict(fruit_id=fruit, week="week_01", prior=old, sha256=str(i) * 64)
            h = digest([item])
            self.man["task_hashes"][member] = h
            self.man["members"][member] = dict(batch="test", member=member, task_sha256=h, items=[item])
            row = dict(fruit_id=fruit, week="week_01", note="1", stage="健康期", scratch="无",
                       role="主标", source_type="ai_assisted", prior_action="changed" if old else "new")
            self.rows.append(dict(batch="test", member=member, primary=row, task_sha256=h,
                                  image_sha256=item["sha256"], submission_sha256=str(i+4) * 64,
                                  prior=deepcopy(old), prior_sha256="9" * 64 if old else None,
                                  flags=["prior_change"] if old else [], training_allowed=False))

    def test_counts_and_privacy(self):
        self.rows[1]["primary"].update(stage="待复核", scratch="待复核")
        self.rows[1]["flags"] = ["stage", "scratch"]
        stats = summarize(self.man, self.rows, self.plan)
        self.assertEqual(stats["flagged"], 2)
        self.assertEqual(stats["pending"], {"stage+scratch": 1})
        self.assertEqual(stats["prior_changes"], {"stage+scratch": 1})
        self.assertEqual(stats["screened_by_source"], {"ai_assisted": 2})
        self.assertFalse(stats["training_allowed"])
        for token in ("mock-", "sha256", "note", "member"):
            self.assertNotIn(token, json.dumps(stats))

    def test_reject_missing_duplicates_or_wrong_assignment(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                summarize(self.man, rows, self.plan)
        self.plan["mock-A", "week_01"] = ("A", "B")
        with self.assertRaises(ValueError):
            summarize(self.man, self.rows, self.plan)

    def test_reject_tampered_receipt(self):
        for patch in (dict(member="D"), dict(training_allowed=True), dict(prior=None),
                      dict(image_sha256="f" * 64), dict(task_sha256="a" * 64), dict(flags=[]),
                      dict(submission_sha256=self.rows[0]["submission_sha256"])):
            rows = deepcopy(self.rows)
            rows[2].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                summarize(self.man, rows, self.plan)

    def test_source_and_role(self):
        for patch in (dict(role="复标"), dict(scratch=None), dict(source_type="unknown"),
                      dict(source_type="independent_manual", note="[AI辅助]")):
            rows = deepcopy(self.rows)
            rows[0]["primary"].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                summarize(self.man, rows, self.plan)
        self.rows[0]["primary"]["source_type"] = "unknown"
        self.rows[0]["flags"] = ["source_type"]
        self.assertEqual(summarize(self.man, self.rows, self.plan)["flagged"], 2)

    def test_duplicate_field(self):
        with self.assertRaises(ValueError):
            json.loads('{"member":"X","member":"Y"}', object_pairs_hook=unique)
