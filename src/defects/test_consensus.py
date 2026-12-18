"""python -m unittest -v src.defects.test_consensus"""
from copy import deepcopy
from itertools import product
from unittest import TestCase

from src.defects.consensus import LABELS, assignments, combine


def sample(stage="健康期", scratch="无"):
    row = dict(fruit_id="sample", week="week_01", role="主标", stage=stage, scratch=scratch, note="原始备注")
    return dict(member="B", rows=[row])


class ConsensusTest(TestCase):
    roles = {("sample", "week_01"): "主标", ("review", "week_02"): "复标"}

    def test_all_votes(self):
        for field, labels in LABELS.items():
            for h, a, b in product((*labels, "待复核"), repeat=3):
                inputs = [sample(**{field: value}) for value in (h, a, b)]
                before = deepcopy(inputs)
                out, audit, stats = combine(*inputs, self.roles)
                expected = a if a == b else h
                self.assertEqual(out["rows"][0][field], expected)
                self.assertEqual(audit[0]["changed"], [field] if h != expected else [])
                self.assertEqual(stats[field]["changed"], int(h != expected))
                self.assertEqual(stats[field]["ai_equal"], int(a == b))
                self.assertEqual(inputs, before)

    def test_independent_fields_and_missing_human(self):
        a, b = sample("初发期", "有"), sample("初发期", "待复核")
        extra = dict(sample()["rows"][0], fruit_id="review", week="week_02", role="复标")
        a["rows"].insert(0, extra)
        b["rows"].append(extra)
        out, audit, stats = combine(sample(), a, b, self.roles)
        self.assertEqual((out["rows"][0]["stage"], out["rows"][0]["scratch"]), ("初发期", "无"))
        self.assertEqual(stats["without_human"], 1)
        self.assertEqual(stats["secondary"], 0)
        self.assertEqual(audit[0]["changed"], ["stage"])
        self.assertNotIn("原始备注", str(stats))

    def test_change_both_once(self):
        out, _, stats = combine(sample(), sample("待复核", "有"), sample("待复核", "有"), self.roles)
        self.assertEqual((out["rows"][0]["stage"], out["rows"][0]["scratch"]), ("待复核", "有"))
        self.assertEqual(stats["changed_images"], 1)
        self.assertEqual(stats["changed_both"], 1)

    def test_protection_survives_repackaging(self):
        out, audit, _ = combine(sample(), sample(), sample(), self.roles)
        self.assertEqual(out["source_type"], "ai_consensus")
        self.assertEqual(out["rows"][0]["source_type"], "ai_consensus")
        self.assertEqual(audit[0]["human"], sample()["rows"][0])
        for data in (out, dict(member="B", rows=out["rows"]), dict(sample(), source="AI-2")):
            with self.assertRaises(ValueError):
                combine(data, sample(), sample(), self.roles)

    def test_invalid_input(self):
        for field, value in (("fruit_id", "unknown"), ("role", "复标"), ("scratch", None), ("stage", "未知")):
            bad = sample()
            bad["rows"][0][field] = value
            with self.assertRaises(ValueError):
                combine(sample(), bad, sample(), self.roles)
        duplicate = sample()
        duplicate["rows"] *= 2
        missing = dict(member="B", rows=[dict(sample()["rows"][0], fruit_id="review", week="week_02", role="复标")])
        for bad in (duplicate, missing, dict(sample(), member="C"), dict(member="B", rows=[])):
            with self.assertRaises(ValueError):
                combine(sample(), sample(), bad, self.roles)

    def test_first_batch_only(self):
        plan = [dict(fruit_id=str(i), week="week_01", owner="B" if i < 70 else "A",
                     co_review="C" if i < 70 else "B") for i in range(140)]
        plan.append(dict(fruit_id="later", week="week_01", owner="B", co_review=None))
        self.assertEqual(len(assignments(plan)), 140)
        with self.assertRaises(ValueError):
            assignments(plan[1:])
