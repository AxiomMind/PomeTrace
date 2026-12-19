"""Synthetic-only unit tests. No private files or sampler needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from .data import FIELDS, consecutive, describe, design, panel_for, pilot_weather, simulate


def fixture():
    rng = np.random.default_rng(43)
    return pd.DataFrame([(f"{i}_{j}", i, week, *rng.normal(size=4))
                         for i in range(1, 11) for j in (1, 2) for week in range(1, 15)],
                        columns=["fruit", "tree", "week", *FIELDS])


class TestPilot(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"protocol").mkdir()
        (self.root/"local").mkdir()
        self.plan, self.weather = [], []
        for r in fixture().to_dict("records"):
            k = dict(fruit_id=r["fruit"], week=f"week_{r['week']:02d}")
            self.plan.append(dict(**k, co_review="B", stage="should not be read"))
            self.weather.append(dict(**k, **{f: r[f] for f in FIELDS}))

    def load(self, targets=()):
        for path, group in (("protocol/labels_template.jsonl", self.plan),
                            ("protocol/targets_11_14.jsonl", targets),
                            ("local/weather_all.jsonl", self.weather)):
            (self.root/path).write_text("".join(json.dumps(r)+"\n" for r in group), encoding="utf8")
        return pilot_weather(self.root)

    def test_only_pilot_weather(self):
        self.weather.append(dict(fruit_id="9_999", week="week_01"))
        frame = self.load()
        self.assertEqual(len(frame), 280)
        self.assertNotIn("stage", frame)
        self.assertNotIn("9_999", frame.fruit.values)

    def test_no_external_overlap(self):
        with self.assertRaisesRegex(ValueError, "重叠"):
            self.load([self.plan[0]])

    def test_plan_integrity(self):
        self.plan[-1] = self.plan[0]
        with self.assertRaisesRegex(ValueError, "试标范围"):
            self.load()

    def test_duplicate_and_missing(self):
        row = self.weather.pop()
        with self.assertRaisesRegex(ValueError, "缺周"):
            self.load()
        self.weather.extend([row, row])
        with self.assertRaisesRegex(ValueError, "重复"):
            self.load()

    def test_missing_cell(self):
        self.weather[0]["rh"] = None
        self.assertEqual(self.load().rh.isna().sum(), 1)


class TestPanel(unittest.TestCase):
    def setUp(self):
        self.frame = simulate(fixture(), 17)
        self.pairs = consecutive(self.frame)

    def test_simulation_ignores_weather(self):
        other = simulate(fixture().assign(rh=0, temp=0, solar_rad=0, precip_rate=0), 17)
        pd.testing.assert_series_equal(self.frame.stage, other.stage)
        self.assertEqual(other.stage.isna().sum(), 4)

    def test_no_gap_or_cross_fruit(self):
        self.assertEqual(len(self.pairs), 252)
        idx = self.frame.set_index(["fruit", "week"])
        for r in self.pairs.itertuples():
            prev = idx.loc[(r.fruit, r.week-1)]
            self.assertEqual(r.stage_lag, prev.stage)
            self.assertEqual(r.temp_lag, prev.temp)
        shortened = self.frame[self.frame.week != 6]
        self.assertFalse(consecutive(shortened).week.isin([6, 7]).any())

    def test_duplicate_or_invalid_stage(self):
        with self.assertRaises(ValueError):
            consecutive(pd.concat([self.frame, self.frame]))
        with self.assertRaises(ValueError):
            consecutive(self.frame.assign(stage=3))

    def test_decomposition(self):
        p = panel_for(self.pairs, "temp")
        np.testing.assert_allclose(p.between + p.within, p.temp)
        np.testing.assert_allclose(p.groupby("week").within.median(), 0, atol=1e-10)
        self.assertTrue((p.groupby("week").between.nunique() == 1).all())

    def test_omit_week_removes_both_ends(self):
        for week in range(1, 15):
            p = panel_for(self.pairs, "temp", omit=week)
            self.assertFalse(p.week.isin([week, week+1]).any())
            self.assertGreater(len(p), 0)

    def test_full_sequences(self):
        complete = panel_for(self.pairs, "temp", complete=True)
        self.assertEqual(len(complete), 16*13)
        self.assertTrue((complete.groupby("fruit").size() == 13).all())

    def test_matched_designs(self):
        self.pairs.loc[0, "rh_lag"] = np.nan
        self.pairs.loc[1, "rh"] = np.nan
        p = panel_for(self.pairs, "rh")
        for spec, n in enumerate([1, 2, 3, 3, 4], 1):
            x, cols, check = design(p, spec, "rh")
            self.assertEqual(x.shape, (250, n))
            np.testing.assert_allclose(x.mean(0), 0, atol=1e-10)
            np.testing.assert_allclose(x.std(0), 1)
            self.assertGreaterEqual(check["condition"], 1)
            if spec == 4:
                self.assertEqual(cols[-1], "rh_lag")

    def test_no_variation_or_rank_loss(self):
        p = panel_for(self.pairs, "temp")
        for y in (p.week, 0):
            with self.assertRaises(ValueError):
                design(p.assign(temp=y), 3, "temp")

    def test_denominators_and_empty_rows(self):
        d = describe(self.frame, self.pairs)
        self.assertEqual(sum(row["n"] for row in d["weekly"]), 276)
        self.assertEqual(sum(row["paired"] for row in d["weekly"]), 252)
        self.assertIsNone(d["weekly"][0]["rate"])
        self.assertEqual(np.triu(d["transitions"], 1).sum(), sum(r["worse"] for r in d["weekly"]))
        np.testing.assert_allclose(np.sum(d["transition_prob"], axis=1), 1)
        empty = describe(self.frame, self.pairs.iloc[:0])
        self.assertEqual(empty["transition_prob"][0], [None]*3)
        self.assertIsNone(empty["weekly"][1]["rate"])
