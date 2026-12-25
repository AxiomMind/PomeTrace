import unittest
from collections import Counter

from src.vision.a2_schedule import check_space, schedule


class Schedule(unittest.TestCase):
    def test_scope(self):
        p = schedule()
        self.assertEqual(p["train_total"]["frames"], 3575)
        self.assertEqual(p["eval_total"]["frames"], 306)
        self.assertEqual(sum(e["windows"] for e in p["evaluation"]), 102)
        self.assertEqual([e["fold"] for e in p["train"]], [2, 3, 4, 5])
        self.assertFalse(p["refit_included"] or p["extraction_allowed"])
        self.assertEqual(p["layout"], "a2")
        self.assertEqual((p["refit_fold"], p["refit_layout"]), (0, "joint_npz"))

    def test_pause_before_copy(self):
        for t in schedule()["train"]:
            for revisions in (0, t["projected_revisions"], t["frames"]):
                args = dict(fold=t["fold"], revised_frames=revisions)
                need = check_space(**args, free_bytes=100 * 2**30)
                self.assertEqual(check_space(**args, free_bytes=need), need)
                with self.assertRaises(OSError):
                    check_space(**args, free_bytes=need, extra_bytes=1)
        for fold in (0, 1, True, 2.0, 6):
            with self.assertRaises(ValueError):
                check_space(fold, 0, revised_frames=0)

    def test_matching_runs(self):
        runs = schedule()["comparisons"]
        self.assertEqual(len({(r["fold"],r["seed"],r["method"]) for r in runs}), 60)
        self.assertEqual(set(Counter(r["pair"] for r in runs).values()), {4})
        self.assertFalse(any(r["training_allowed"] or r["scoring_allowed"] for r in runs))
