"""Known effects, missing support, and direct cluster resampling without the D scorer."""
import unittest

import numpy as np

from .ablation import ablations, EFFECTS
from .gain import SEEDS, VARIANTS


class AblationTest(unittest.TestCase):
    def setUp(self):
        self.y = np.tile(np.arange(3)[:,None], (4,4))
        self.t = np.repeat([1, 3, 5, 7], 3)
        self.ok = np.eye(3)[self.y]
        self.bad = np.roll(self.ok, 1, axis=-1)
        self.p = {s:{k:self.ok.copy() for k in VARIANTS} for s in SEEDS}

    def run_table(self, y=None, draws=100):
        return ablations(self.y if y is None else y, self.p, self.t, draws=draws)

    def test_fixed_arms_and_null(self):
        rows = self.run_table()
        self.assertEqual(len(rows), 48)
        self.assertEqual(len({(r["week"],r["effect"]) for r in rows}), 48)
        self.assertEqual({v for _,a in EFFECTS for v in a}, set(VARIANTS))
        for r in rows:
            self.assertEqual((r["n"],r["trees"],r["valid"],r["active_valid"]), (12,4,100,100))
            self.assertEqual((r["delta_macro_f1"],r["lo95"],r["hi95"]), (0,0,0))
            self.assertEqual(r["state"], "report_interval")

    def test_interaction_direction_and_seeds(self):
        for s in SEEDS:
            self.p[s]["defects"] = self.bad
            self.p[s]["weather"] = self.bad
        rows = [r for r in self.run_table() if r["effect"] == "weather_by_defects"]
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertEqual((r["delta_macro_f1"],r["lo95"],r["hi95"]), (2,2,2))
            self.assertTrue(all(r[f"delta_seed{s}"] == 2 for s in SEEDS))

    def test_average_probabilities_not_scores(self):
        for s in SEEDS[:2]:
            self.p[s]["full"] = .49*self.ok + .51*self.bad
        r = next(r for r in self.run_table() if r["effect"] == "weather_by_defects")
        self.assertEqual((r["delta_seed17"],r["delta_seed29"],r["delta_seed43"]), (-1,-1,0))
        self.assertEqual(r["delta_macro_f1"], 0)

    def test_missing_and_single_tree(self):
        y = self.y.copy()
        y[3:,0] = -1
        y[:,1] = -1
        y[y[:,2] == 2,2] = -1
        y[:3,3] = -1
        for r in self.run_table(y):
            h = r["horizon"]-1
            self.assertEqual(r["n"], (3,0,8,9)[h])
            self.assertEqual(r["n"]+r["missing"], 12)
            self.assertEqual(r["state"], ("one_tree","missing_class","missing_class","report_interval")[h])
            if h < 3:
                self.assertEqual((r["lo95"],r["active_hi95"],r["valid"]), (None,None,0))
            if h in (1,2):
                self.assertIsNone(r["delta_macro_f1"])

    def test_low_support(self):
        y = self.y.copy()
        y[3:,0] = np.where(y[3:,0] == 2, -1, y[3:,0])
        r = self.run_table(y)[0]
        self.assertEqual(r["state"],"low_valid_fraction")
        self.assertTrue(0 < r["valid"] < 90)

    def test_shared_draws_against_literal_repeats(self):
        # Models share an outcome mask. One tree lacks a class. Compute each
        # replicate from raw repeated rows, independently of confusion tensors.
        rng = np.random.default_rng(597)
        arms = ("full","defects","weather","calendar")
        for v in arms:
            p = rng.dirichlet(np.ones(3), size=self.y.shape)
            for s in SEEDS:
                self.p[s][v] = p
        y = self.y.copy()
        y[2,0] = -1
        n = 191
        r = next(r for r in self.run_table(y,n) if r["effect"] == "weather_by_defects")
        values = []
        for weights in np.random.default_rng(17).multinomial(4,[.25]*4,n):
            ids = np.repeat(np.arange(len(y)), np.repeat(weights,3))
            ids = ids[y[ids,0] >= 0]
            truth = y[ids,0]
            if len(set(truth)) < 3:
                continue
            scores = []
            for name in arms:
                pred = self.p[17][name][ids,0].argmax(1)
                scores.append(np.mean([2*np.sum((truth == c) & (pred == c)) /
                                       (np.sum(truth == c) + np.sum(pred == c)) for c in range(3)]))
            a,b,c,d = scores
            values.append((a-b)-(c-d))
        self.assertEqual(len(values), r["valid"])
        np.testing.assert_allclose(np.quantile(values,[.025,.975]), [r["lo95"],r["hi95"]])

    def test_table5_never_mixes_simulated_and_formal(self):
        from .gain_figure import select
        rows = self.run_table(draws=5000)
        a = dict(mode="smoke",simulation=True,ablations=rows,n=12,trees=4)
        self.assertEqual(set(select(a)),{11,12,13,14})
        for changes in (dict(mode="real"),dict(simulation=False),dict(n=11),dict(trees=5),
                        dict(ablations=rows[:-1]),dict(ablations=rows[1:]+[rows[-1]])):
            with self.assertRaises(ValueError):
                select(dict(a,**changes))
        with self.assertRaises(ValueError):
            select(dict(a,mode="real",simulation=False))
        rows[6]["delta_macro_f1"] = .5
        with self.assertRaises(ValueError):
            select(a)

    def test_table5_sparse_data(self):
        from .gain_figure import select
        y = self.y.copy()
        y[:,0] = -1
        y[3:,2] = -1
        a = dict(mode="smoke",simulation=True,ablations=self.run_table(y,5000),n=12,trees=4)
        r = select(a)
        self.assertEqual([r[w][0]["state"] for w in range(11,15)],
                         ["missing_class","report_interval","one_tree","report_interval"])

    def test_reject_bad_input(self):
        with self.assertRaises(ValueError):
            self.run_table(draws=False)
        self.p[17]["weather"][0] = np.nan
        with self.assertRaises(ValueError):
            self.run_table()
        del self.p[17]["weather"]
        with self.assertRaises(ValueError):
            self.run_table()
        self.p[17]["weather"] = self.ok
        self.t[:] = 1
        with self.assertRaises(ValueError):
            self.run_table()
