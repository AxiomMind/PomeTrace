"""python -m unittest src.defects.test_pilot"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.defects.pilot import agreement, render, summarize


def fixture():
    rows = []
    for i in range(20):
        for week in range(1, 15):
            key = dict(fruit_id=f"mock{i}", week=f"week_{week:02d}")
            labels = dict(**key, stage="健康期", scratch="无", note="私有备注")
            rows.append(dict(**key, owner="ABCD"[i % 4], co_review="BCDA"[i % 4],
                             primary=dict(**labels, role="主标"),
                             secondary=dict(**labels, role="复标")))
    return rows


def plan_for(rows):
    return [{k: r[k] for k in ("fruit_id", "week", "owner", "co_review")} for r in rows]


class PilotTest(unittest.TestCase):
    def setUp(self):
        self.plan = plan_for(fixture())

    def test_kappa_and_marginals(self):
        rows = fixture()[:10]
        for row, a, b in zip(rows, "0000111111", "0001001111"):
            row["primary"]["scratch"] = "无有"[int(a)]
            row["secondary"]["scratch"] = "无有"[int(b)]
        scores = agreement(rows, "scratch")
        self.assertEqual(scores["matrix"], {"无": {"无": 3, "有": 1}, "有": {"无": 2, "有": 4}})
        self.assertEqual(scores["expected"], .5)
        self.assertEqual(scores["rate"], .7)
        self.assertAlmostEqual(scores["kappa"], .4)
        self.assertEqual(agreement(rows[3:5], "scratch")["kappa"], -1)

    def test_independent_axes(self):
        rows = fixture()
        rows[0]["secondary"].update(stage="初发期", scratch="有")
        rows[1]["primary"].update(stage="待复核", scratch="有")
        rows[2]["secondary"].update(scratch=None)
        rows[3]["primary"] = {}
        rows[3]["secondary"]["stage"] = "待复核"
        stats = summarize(rows, self.plan)
        stage, scratch = stats["stage"], stats["scratch"]
        self.assertEqual((stage["valid"], stage["pending"], stage["missing"]), (278, 1, 1))
        self.assertEqual(stage["matrix"]["健康期"]["初发期"], 1)
        self.assertEqual(stage["rate"], 277 / 278)
        self.assertEqual(scratch["rate"], 276 / 278)
        self.assertEqual(stats["joint"], dict(complete=277, agree_both=276, stage_only=0,
                         scratch_only=0, disagree_both=1, any_disagreement=2, pending=1, missing=2,
                         disagree_pending=1, review=2))
        self.assertEqual(stats["by_pair"]["AB"]["stage"]["valid"], 68)
        self.assertEqual(stats["by_pair"]["BC"]["stage"]["valid"], 70)
        self.assertEqual(stats["progress"]["A"]["primary"], 69)
        self.assertEqual(stats["progress"]["B"]["secondary"], 69)

    def test_no_pairs(self):
        rows = fixture()
        for r in rows:
            r["secondary"]["scratch"] = "待复核"
        stats = summarize(rows, self.plan)
        self.assertEqual(stats["stage"]["rate"], 1)
        self.assertIsNone(stats["scratch"]["rate"])
        self.assertIsNone(stats["stage"]["kappa"])
        self.assertIsNone(stats["scratch"]["kappa"])
        self.assertIsNone(stats["scratch"]["expected"])
        self.assertEqual(stats["joint"]["review"], 280)
        self.assertEqual(stats["joint"]["any_disagreement"], 0)
        self.assertIn("NA", render(stats))

    def test_reject_wrong_input(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            summarize(rows + rows[:1], self.plan)
        with self.assertRaises(ValueError):
            summarize(rows[1:], self.plan)
        rows[0]["secondary"]["stage"] = "疑似"
        with self.assertRaises(ValueError):
            summarize(rows, self.plan)
        rows[0]["secondary"] = rows[1]["secondary"]
        with self.assertRaises(ValueError):
            summarize(rows, self.plan)

    def test_merge_and_report(self):
        rows = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "protocol").mkdir()
            (root / "tools").mkdir()
            src = Path(__file__).resolve()
            merge = root / "tools/merge.py"
            shutil.copyfile(src.parents[2] / "tools/merge.py", merge)
            module = root / "src/defects"
            module.mkdir(parents=True)
            for name in ("provenance.py", "pilot.py"):
                shutil.copyfile(src.with_name(name), module / name)
            plans = plan_for(rows)
            plans.append(dict(fruit_id="excluded", week="week_01", owner="A", co_review=None))
            (root / "protocol/labels_template.jsonl").write_text(
                "".join(json.dumps(p) + "\n" for p in plans), encoding="utf8")
            exports = []
            for m in "ABCD":
                records = [r["primary"] for r in rows if r["owner"] == m]
                records.extend(r["secondary"] for r in rows if r["co_review"] == m)
                file = root / f"{m}.json"
                file.write_text(json.dumps(dict(member=m, rows=records)), encoding="utf8")
                exports.append(file)
            out = root / "review"
            subprocess.run([sys.executable, merge, *exports, "--out", out],
                           stdout=subprocess.PIPE, check=True)
            subprocess.run([sys.executable, module / "pilot.py", out / "pilot.jsonl"],
                           stdout=subprocess.PIPE, check=True)
            actual = json.loads((out / "b1/summary.json").read_text(encoding="utf8"))
            self.assertEqual(actual, summarize(rows, self.plan))
            for path in (out / "b1").iterdir():
                for private in ("私有备注", "mock", "week_", "excluded"):
                    self.assertNotIn(private, path.read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
