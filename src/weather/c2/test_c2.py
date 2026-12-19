"""Synthetic-only tests. No private files or MCMC runs needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from .data import (FIELDS, Unidentifiable, consecutive, describe, design, panel_for,
                   pilot_weather, simulate)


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

    def load(self, targets=None):
        if targets is None:
            targets = [dict(fruit_id=f"1_{i}", week=f"week_{t:02d}")
                       for i in range(50, 67) for t in range(11, 15)]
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

    def test_incomplete_external_targets(self):
        for targets in ([], [dict(fruit_id="1_99", week="week_11")]*68):
            with self.assertRaisesRegex(ValueError, "待预测果清单"):
                self.load(targets)

    def test_same_size_pilot_swap(self):
        # Add a third candidate on tree 1, then select the wrong pair with 280 rows.
        import random
        candidates = ["1_1", "1_2", "1_3"]
        excluded = random.Random(21).sample(candidates, 2)[0]
        for r in self.plan[:14]:
            self.plan.append(dict(r, fruit_id="1_3"))
            self.weather.append(dict(self.weather[0], fruit_id="1_3", week=r["week"]))
        for r in self.plan:
            if r["fruit_id"] == excluded:
                r["co_review"] = None
        with self.assertRaisesRegex(ValueError, "冻结抽样"):
            self.load()

    def test_malformed_weather_not_treated_as_null(self):
        for value in (True, "NaN", float("nan"), float("inf")):
            self.weather[0]["temp"] = value
            with self.assertRaisesRegex(ValueError, "气象字段"):
                self.load()
        del self.weather[0]["temp"]
        with self.assertRaisesRegex(ValueError, "气象字段"):
            self.load()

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
        np.testing.assert_allclose(p.between, p.week.map(self.frame.groupby("week").temp.median()))
        self.assertTrue((p.groupby("week").between.nunique() == 1).all())

    def test_weather_medians_do_not_depend_on_label_availability(self):
        ref = self.frame.groupby("week").temp.median()
        for changed in (self.frame, self.frame.assign(stage=0),
                        self.frame.assign(stage=self.frame.stage.mask(self.frame.tree == 2))):
            for kwargs in ({}, {"complete": True}, {"omit": 8}):
                p = panel_for(consecutive(changed), "temp", **kwargs)
                np.testing.assert_allclose(p.between, p.week.map(ref))

    def test_missing_lag_does_not_change_current_exposure(self):
        frame = self.frame.assign(stage=0)
        frame.loc[(frame.tree == 3) & (frame.week == 7), "temp"] = np.nan
        p = panel_for(consecutive(frame), "temp")
        self.assertEqual(len(p[p.week == 8]), 18)
        np.testing.assert_allclose(p.loc[p.week == 8, "between"],
                                   frame.loc[frame.week == 8, "temp"].median())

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


class TestSampling(unittest.TestCase):
    def setUp(self):
        self.pairs = consecutive(simulate(fixture(), 17))

    def test_all_sensitivity_panels(self):
        from .__main__ import jobs
        panels = {name: p for name, p, _, _, _ in jobs(self.pairs)}
        for f in FIELDS:
            self.assertEqual(len(panels[f+"_complete"]), 208)
            for t in range(1, 15):
                w = panels[f"{f}_omit_{t:02}"].week
                self.assertFalse(w.isin([t,t+1]).any())

    def test_rain_term_unidentified_when_only_event_dropped(self):
        f = simulate(fixture(), 17)
        f.loc[f.week != 9, "precip_rate"] = 0
        pairs = consecutive(f)
        for t in (8, 9):
            p = panel_for(pairs, "precip_rate", omit=t)
            with self.assertRaisesRegex(Unidentifiable, "between"):
                design(p, 5, "precip_rate")

    def test_baselines_match_keys_even_when_counts_equal(self):
        from .__main__ import jobs
        self.pairs.loc[0, "rh"] = np.nan
        self.pairs.loc[3, "solar_rad_lag"] = np.nan
        groups = {k: (ref, set(zip(p.fruit, p.week))) for k,p,_,_,ref in jobs(self.pairs)}
        self.assertNotEqual(groups["rh_3"][0], groups["solar_rad_4"][0])
        for key, (ref, keys) in groups.items():
            if ref is not None:
                self.assertEqual(keys, groups[ref+"_1"][1], key)
                self.assertEqual(keys, groups[ref+"_2"][1], key)

    def test_graph_inputs_and_nesting(self):
        from .model import inputs
        x, _, _ = design(self.pairs, 2, "temp")
        data = inputs(self.pairs, x)
        np.testing.assert_array_equal(data["X"][:, 2:], 0)
        for field, col in [("fi", "fruit"), ("ti", "tree")]:
            values = self.pairs[col].to_numpy()
            np.testing.assert_array_equal(np.unique(values)[data[field]], values)
        bad = self.pairs.copy()
        bad.loc[0, "tree"] = 2
        with self.assertRaisesRegex(ValueError, "嵌套"):
            inputs(bad, x)
        with self.assertRaisesRegex(ValueError, "整数"):
            inputs(self.pairs.assign(stage=.5), x)

    def test_diagnostics_reject_divergence(self):
        from .model import diagnostics
        z = {"beta": np.random.default_rng(5).normal(size=(4, 1000, 2))}
        self.assertTrue(diagnostics(z, 0)["passed"])
        self.assertFalse(diagnostics(z, 1)["passed"])

    def test_single_retry_preserves_initial_failure(self):
        from . import __main__ as runner
        outcomes = [({"diagnostic":{"passed":False}}, {}), ({"diagnostic":{"passed":True}}, {})]
        with patch.object(runner, "fit", side_effect=outcomes) as mocked:
            result, _ = runner.estimate(None, self.pairs, "temp", 3, 11, 50, 100)
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(mocked.call_args.kwargs, dict(seed=1011, tune=100, draws=300))
        self.assertFalse(result["initial"]["diagnostic"]["passed"])
        self.assertTrue(result["diagnostic"]["passed"])

    def test_persistent_failure_blocks_reporting(self):
        from . import __main__ as runner
        from .plots import render
        with TemporaryDirectory() as tmp, patch.object(runner, "pilot_weather", return_value=fixture()), \
                patch.object(runner, "jobs", return_value=[("temp_1", self.pairs, "temp", 1, "temp")]), \
                patch.object(runner, "compile_model", return_value=None), \
                patch.object(runner, "fit", side_effect=lambda *a, **kw: ({"diagnostic":{"passed":False}}, {})):
            out = Path(tmp)/"test"
            with patch("builtins.print"), self.assertRaisesRegex(RuntimeError, "temp_1"):
                runner.run(out, 17, 50, 50)
            with self.assertRaisesRegex(ValueError, "未通过"):
                render(out)
            self.assertEqual(json.loads((out/"summary.json").read_text(encoding="utf8"))["failed"],
                             ["temp_1"])
            self.assertFalse(list(out.glob("*.svg")))
