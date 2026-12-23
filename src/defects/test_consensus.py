"""python -m unittest -v src.defects.test_consensus"""
from copy import deepcopy
from itertools import product
from unittest import TestCase

from src.defects.consensus import LABELS, assignments, combine


def sample(stage="健康期", scratch="无"):
    row = dict(fruit_id="sample", week="week_01", role="主标", stage=stage, scratch=scratch, note="原始备注")
    return dict(member="B", rows=[row])


def ai(number, **labels):
    data = sample(**labels)
    data["source"] = f"AI-{number}"
    data["rows"][0]["note"] = f"来自合成来源 {number} 的独立观察"
    return data


class ConsensusTest(TestCase):
    roles = {("sample", "week_01"): "主标", ("review", "week_02"): "复标"}

    def test_all_votes(self):
        for field, labels in LABELS.items():
            for h, a, b in product((*labels, "待复核"), repeat=3):
                inputs = [sample(**{field: h}), ai(1, **{field: a}), ai(2, **{field: b})]
                before = deepcopy(inputs)
                out, audit, stats = combine(*inputs, self.roles)
                expected = a if a == b else h
                self.assertEqual(out["rows"][0][field], expected)
                self.assertEqual(audit[0]["changed"], [field] if h != expected else [])
                self.assertEqual(stats[field]["changed"], int(h != expected))
                self.assertEqual(stats[field]["ai_equal"], int(a == b))
                self.assertEqual(inputs, before)

    def test_independent_fields_and_missing_human(self):
        a, b = ai(1, stage="初发期", scratch="有"), ai(2, stage="初发期", scratch="待复核")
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
        out, _, stats = combine(sample(), ai(1, stage="待复核", scratch="有"),
                                ai(2, stage="待复核", scratch="有"), self.roles)
        self.assertEqual((out["rows"][0]["stage"], out["rows"][0]["scratch"]), ("待复核", "有"))
        self.assertEqual(stats["changed_images"], 1)
        self.assertEqual(stats["changed_both"], 1)

    def test_protection_survives_repackaging(self):
        out, audit, _ = combine(sample(), ai(1), ai(2), self.roles)
        self.assertEqual(out["source_type"], "ai_consensus")
        self.assertEqual(out["rows"][0]["source_type"], "ai_consensus")
        self.assertEqual(audit[0]["human"], sample()["rows"][0])
        for data in (out, dict(member="B", rows=out["rows"]), dict(sample(), source="AI-2")):
            with self.assertRaises(ValueError):
                combine(data, ai(1), ai(2), self.roles)

    def test_reject_duplicate_or_derived_predictions(self):
        first = ai(1, stage="发病期")
        second = ai(2, stage="发病期")
        output, _, _ = combine(sample(), first, second, self.roles)
        derived = dict(second, rows=output["rows"])
        for bad in (first, deepcopy(first), dict(first, source="AI-2"), dict(second, source="AI_1"),
                    output, derived, dict(second, kind="AI共识"), sample(),
                    dict(second, record_type="final_adjudication")):
            with self.subTest(source=bad.get("source")), self.assertRaises(ValueError):
                combine(sample(), first, bad, self.roles)

    def test_explicit_and_legacy_ai_sources(self):
        first = dict(ai(1), source="Codex AI初判，未经人工审定")
        second = dict(ai(2), source="ai_prediction", ai_id="model-other")
        _, _, stats = combine(sample(), first, second, self.roles)
        self.assertEqual(stats["images"], 1)
        with self.assertRaises(ValueError):
            combine(sample(), first, dict(second, ai_id=""), self.roles)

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
