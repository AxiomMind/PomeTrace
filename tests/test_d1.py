"""Public D1 tests. No project data or weights required."""
import json
import unittest

import numpy as np

from src.forecast.d1 import evaluate_controls
from src.forecast.evaluation import fit_week_only, persistence, score_horizons, week_only
from src.forecast.protocol import (history_keys, split_fold, target_matrix, weather_batches,
                                   weather_index, week)


def row(tree, t):
    return dict(fruit_id=f"{tree}_1", tree=tree, origin=week(t),
                history=[week(i) for i in range(t-2, t+1)],
                target_weeks=[week(t+h) if t == 10 or t+h <= 10 else None
                              for h in range(1, 5)])


class TestProtocol(unittest.TestCase):
    def test_disjoint_trees(self):
        train = [dict(row(i, 6), fold=(i+1)//2) for i in range(1, 11)]
        test = [dict(row(i, 10), fold=(i+1)//2) for i in range(1, 11)]
        fit, held = split_fold(train, test, 2)
        self.assertEqual({r["tree"] for r in held}, {3, 4})
        self.assertEqual(len(fit), 8)
        test[2]["tree"] = 1
        with self.assertRaises(ValueError):
            split_fold(train, test, 2)

    def test_bad_history_and_weather_duplicates(self):
        r = row(1, 10)
        r["history"][-1] = week(11)
        with self.assertRaises(ValueError):
            history_keys(r)
        wx = dict(fruit_id="1_1", week=week(1), temp=3, rh=None, precip_rate=0, solar_rad=2)
        with self.assertRaises(ValueError):
            weather_index([wx, wx])

    def test_weather_fit_unique_training_history_only(self):
        fit, held = [row(1, 3), row(1, 4)], [row(2, 10)]
        wx = {(f"{tree}_1", week(i)): [i, i, 0, i] for tree in (1, 2) for i in range(1, 15)}
        wx["2_1", week(8)][1] = None
        train, test = weather_batches(fit, held, wx)
        self.assertEqual(test.shape, (1, 3, 4))
        self.assertTrue(np.isnan(test[0, 0, 1]))
        self.assertAlmostEqual(test[0, -1, 0], (10-2.5)/np.std([1,2,3,4]), places=5)
        self.assertEqual(test[0, -1, 2], 0)
        wx["2_1", week(10)][0] += 100
        wx["1_1", week(12)] = [1e7]*4
        again, modified = weather_batches(fit, held, wx)
        np.testing.assert_array_equal(again, train)
        self.assertNotEqual(modified[0, -1, 0], test[0, -1, 0])

    def test_unknown_target_not_imputed(self):
        labels = {("1_1", week(10)): 2, ("1_1", week(11)): 1}
        np.testing.assert_array_equal(target_matrix([row(1, 9)], labels), [[2, -1, -1, -1]])


class TestBaselines(unittest.TestCase):
    def test_persistence(self):
        p = np.array([[0.1, 0.3, 0.6], [1.0, 0.0, 0.0]])
        out = persistence(p)
        self.assertEqual(out.shape, (2, 4, 3))
        for h in range(4):
            np.testing.assert_array_equal(out[:, h], p)
        for bad in ([[0, 0, 0]], [[-1, 1, 1]], [[0, np.nan, 0]], [0, 1]):
            with self.assertRaises(ValueError):
                persistence(bad)

    def test_week_only_dedup_and_future_guard(self):
        labels = {("1_1", week(i)): int(i >= 9) for i in range(7, 11)}
        fit = [row(1, 6)]
        w = fit_week_only(fit, labels)
        labels["1_1", week(11)] = 2
        np.testing.assert_array_equal(w, fit_week_only(fit + [row(1, 9)], labels))
        p = week_only(w, [10, 10])
        np.testing.assert_allclose(p.sum(-1), 1)
        np.testing.assert_array_equal(p[0], p[1])
        self.assertGreater(p[0, 3, 1], p[0, 0, 1])
        with self.assertRaises(ValueError):
            fit_week_only([row(1, 10)], labels)
        bad = row(1, 9)
        bad["target_weeks"][1] = week(11)
        with self.assertRaises(ValueError):
            fit_week_only([bad], labels)
        with self.assertRaises(ValueError):
            fit_week_only(fit, {})

    def test_metric_denominators_and_missing_classes(self):
        y = np.array([[0, 0, -1, -1], [1, -1, -1, 1], [2, 0, -1, -1], [1, -1, -1, -1]])
        p = persistence(np.eye(3)[[0, 1, 0, 2]])
        scores = score_horizons(y, p)
        a, b, c, d = scores
        self.assertEqual(a["support"], [1, 2, 1])
        self.assertEqual(a["onset_recall"], 0.5)
        self.assertAlmostEqual(a["macro_f1"], 4/9)
        self.assertAlmostEqual(a["stage_mae"], 0.75)
        self.assertIsNone(b["macro_f1"])
        self.assertIsNone(b["onset_recall"])
        self.assertEqual(c["n"], 0)
        self.assertIsNone(c["stage_mae"])
        self.assertEqual(d["onset_recall"], 1)
        json.dumps(scores, allow_nan=False)
        with self.assertRaises(ValueError):
            score_horizons(y + 2, p)

    def test_paired_estimates_are_keyed(self):
        fit, held = [row(1, 6)], [row(3, 10), row(2, 10)]
        train = {("1_1", week(7)): 0}
        estimates = {("2_1", week(10)): [0, 1, 0], ("3_1", week(10)): [1, 0, 0]}
        truth = {("3_1", week(11)): 0, ("2_1", week(11)): 1}
        scores = evaluate_controls(fit, held, train, estimates, truth)
        self.assertEqual(scores["persistence"][0]["stage_mae"], 0)
        self.assertEqual(scores["week_only"][0]["n"], 2)
        with self.assertRaises(ValueError):
            evaluate_controls(fit, [row(1, 10)], train, estimates, truth)
