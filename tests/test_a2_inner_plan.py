import hashlib
import json
import unittest

from src.vision.a2_inner_plan import INNER, inspect_frame, reconcile


class TestInnerPlan(unittest.TestCase):
    def setUp(self):
        keys = ["week_01__9_3", "week_01__4_7", "week_03__2_1"]
        self.frozen = dict(folds=[dict(evaluation=[], support=keys)],
                           items={k: dict(tree=t, role="support") for k, t in zip(keys, (9, 4, 2))})
        self.frame = dict(fold=1, fruit_id="1_1", week="week_01", role="inner_train")
        self.candidates = {(1, "1_1", "week_01"): self.inspect("1_1")}

    def inspect(self, fid):
        return inspect_frame(self.frozen, 1, fid, "week_01", [7, 3])

    def test_isolate_both_roles_and_skip_future(self):
        for fid, role in [("1_1", "inner_train"), ("9_2", "inner_val")]:
            self.assertEqual(self.inspect(fid), dict(role=role, affected=True,
                                                     support=["week_01__4_7"]))

    def test_invalid_or_empty(self):
        for fid in ["7_1", "3_1", "4_7", "0_2"]:
            with self.assertRaises(ValueError):
                self.inspect(fid)
        with self.assertRaises(ValueError):
            inspect_frame(self.frozen, 1, "1_1", "week_11", [7, 3])

    def check(self, rows, target=1, pin=None):
        raw = json.dumps(dict(schema="a2-inner-w10-v1", cutoff=10, trees=INNER, rows=rows)).encode()
        return reconcile(raw, pin or hashlib.sha256(raw).hexdigest(), self.candidates, target)

    def test_manifest(self):
        self.assertEqual(self.check([self.frame]), self.candidates)
        for kw in [dict(role="inner_val"), dict(fold=True), dict(week="week_02"),
                   dict(fruit_id="7_1")]:
            with self.assertRaises(ValueError):
                self.check([dict(self.frame, **kw)])
        with self.assertRaises(ValueError):
            self.check([self.frame, self.frame], target=2)
        with self.assertRaises(ValueError):
            self.check([self.frame], pin="0"*64)
        with self.assertRaises(ValueError):
            self.check([])
        self.candidates[1, "1_1", "week_01"]["affected"] = False
        with self.assertRaises(ValueError):
            self.check([self.frame])

class TestFullScope(unittest.TestCase):
    def test_empty_fold_required(self):
        from src.vision.a2_inner_plan import verify_sets
        splits = {i: {} for i in range(1, 6)}
        verify_sets({}, {}, splits)
        del splits[4]
        with self.assertRaises(ValueError):
            verify_sets({}, {}, splits)

    def test_unchanged_and_wrong_key(self):
        from src.vision.a2_inner_plan import verify_sets
        k = (1, "1_1", "week_01")
        other = (1, "1_2", "week_01")
        full = {k: dict(affected=True), other: dict(affected=False)}
        selected = {k: full[k]}
        splits = {i: {} for i in range(1, 6)}
        splits[1] = selected
        verify_sets(full, selected, splits)
        with self.assertRaises(ValueError):
            verify_sets(full, {other: full[k]}, splits)
        splits[1], splits[2] = splits[2], splits[1]
        with self.assertRaises(ValueError):
            verify_sets(full, selected, splits)
