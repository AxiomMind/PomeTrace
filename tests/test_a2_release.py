"""私有交接只放行明确通过的槽位，计量仍覆盖整批。"""
import unittest

from src.vision.a2_release import check_sources, review_index, sample_sequence, screen, summarize


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.entries = [dict(slot=i, path="test.npz", sha256="a"*64, role="train",
                             status="review", is_pilot=False) for i in range(1, 21)]
        self.rows = [dict(slot=i, file_bytes=100, peak_mib=i, encode_peak_mib=1, seconds=3,
                          seg_seconds=2, encode_seconds=.2, write_seconds=.1, valid_patches=1000,
                          total_patches=5120, global_valid=200, removed_fraction=.02,
                          boundary_mass=50, background_invariant=True) for i in range(1, 21)]
        self.stats = dict(readable=100, train=80, train_all_folds=400)

    def test_nonselected_cannot_be_read_and_still_count(self):
        entries = screen(self.entries, [1, 3])
        self.assertNotIn("path", entries[1])
        self.assertNotIn("sha256", entries[1])
        self.assertEqual(self.entries[0]["status"], "review")
        s = summarize(self.rows, dict(entries=entries), self.stats)
        self.assertEqual((s["released"], s["encoded"], s["queries"]), (2, 20, 20))
        self.assertEqual(s["estimated_bytes"]["train_all_folds"], 40000)
        self.assertEqual(s["valid_patches"], 20000)
        self.assertEqual(s["peak_allocated_mib"], 20)

    def test_reject_ambiguous_or_failed(self):
        for bad in ([], [True], [0], [20, 21], [1, 1]):
            with self.assertRaises(ValueError):
                screen(self.entries, bad)
        self.entries[-1]["reason"] = "empty_segmentation"
        with self.assertRaises(ValueError):
            screen(self.entries, [20])
        self.entries[0]["role"] = "eval"
        with self.assertRaises(ValueError):
            screen(self.entries, [1])

    def test_handoff_contains_only_ready_rows_in_original_order(self):
        from src.vision.a2_release import handoff_index
        for i, row in enumerate(self.entries):
            row.update(fruit_id="1_1" if i < 3 else "1_2", week=f"week_{8+i%3:02d}")
        reviewed = dict(entries=screen(self.entries, [3, 1, 4]), fold=1, cutoff=10)
        exported = handoff_index(reviewed)
        self.assertEqual([e["slot"] for e in exported["entries"]], [1, 3])
        self.assertTrue(all(e["status"] == "ready" for e in exported["entries"]))
        self.assertEqual((len(reviewed["entries"]), reviewed["entries"][1]["status"]), (20, "review"))
        self.assertEqual((exported["fold"], exported["cutoff"]), (1, 10))
        with self.assertRaises(ValueError):
            handoff_index(dict(reviewed, entries=screen(self.entries, [1, 4])))

    def test_bad_run_or_measurements_block_release(self):
        index = dict(entries=self.entries, schema=1, fold=1, cutoff=10,
                     config={}, config_sha256="x", weights_sha256="y")
        run = dict(index, status="awaiting_review")
        for overrides in (dict(status="failed"), dict(fold=2), dict(cutoff=9)):
            with self.assertRaises(ValueError):
                review_index(run | overrides, index, self.rows, [1])
        self.rows[-1]["background_invariant"] = False
        for rows in (self.rows, self.rows[:-1], self.rows[::-1]):
            with self.assertRaises(ValueError):
                summarize(rows, index, self.stats)

    def test_mixed_order_or_substituted_support_is_rejected(self):
        ref = "week_01__2_5"
        frozen = dict(folds=[dict(evaluation=[], support=[ref])],
                      items={ref: dict(tree=2, role="support")})
        plan = dict(fold=1, cutoff=10, seed=17, stats={}, frozen_sha256="x",
                    items=[dict(fruit_id=f"1_{i}", week="week_10") for i in range(1, 21)])
        run = dict(plan, config=dict(frozen_sha256="x"))
        index = dict(entries=[dict(row, support=[dict(week="week_01", fruit_id="2_5")])
                              for row in plan["items"]])
        check_sources(run, index, plan, frozen)
        with self.assertRaises(ValueError):
            check_sources(run, dict(entries=index["entries"][::-1]), plan, frozen)
        index["entries"][-1]["support"][0]["week"] = "week_02"
        with self.assertRaises(ValueError):
            check_sources(run, index, plan, frozen)

    def test_sample_does_not_mix_fruits(self):
        def row(f, w):
            return dict(fruit_id=f, week=f"week_{w:02d}")
        ready = [row("a", 10), row("b", 8), row("b", 9)]
        self.assertFalse(sample_sequence(ready, 10))
        self.assertEqual(sample_sequence(ready + [row("b", 10)], 10),
                         [row("b", w) for w in range(8, 11)])
