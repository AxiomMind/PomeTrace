"""Generated two-tree trajectories with a calendar gap and unequal follow-up."""
import json
import numpy as np
import pandas as pd
import unittest

from .data import FIELDS
from .transition_risk import transition_risks


def panel():
    records = []
    for tree, stages in [(2,[(1,0),(2,2),(3,1),(5,2)]),(6,[(1,1),(2,2),(3,2),(4,0)])]:
        for week,stage in stages:
            records.append((str(tree)+"_3",tree,week,0.,1.,0.,0.,stage))
    return pd.DataFrame(records,columns=["fruit","tree","week",*FIELDS,"stage"])


class TransitionRisks(unittest.TestCase):
    def test_at_risk_and_gaps(self):
        r = transition_risks(panel())
        self.assertEqual(r["matrix"],[[0,0,1],[0,0,1],[1,1,1]])
        self.assertEqual((r["nonadjacent"],r["all"]["n"],r["at_risk"]["n"]),(1,5,2))
        self.assertEqual((r["all"]["pct"],r["at_risk"]["pct"]),(40,100))
        self.assertEqual(r["at_risk"]["ci_pct"],[100.,100.])
        self.assertEqual(r["healthy"]["reason"],"one contributing tree")
        self.assertIsNone(r["early"]["ci_pct"])
        json.dumps(r,allow_nan=False)

    def test_independent_tree_draws(self):
        f = panel()
        f.loc[(f.tree==6)&(f.week==2),"stage"] = 0
        r = transition_risks(f,seed=812,draws=501)
        # A draw of tree 2 contributes one event in two pairs, tree 6 one in three.
        w = np.random.default_rng(812).multinomial(2,[.5,.5],501)
        expected = np.quantile(200/(2*w[:,0]+3*w[:,1]),[.025,.975])
        np.testing.assert_allclose(r["all"]["ci_pct"],expected)
        self.assertEqual(r,transition_risks(f.iloc[::-1],seed=812,draws=501))

    def test_no_pairs_or_no_risk(self):
        f = panel()
        r = transition_risks(f[f.week==1])
        self.assertIsNone(r["all"]["pct"])
        self.assertEqual(r["all"]["valid"],0)
        f["stage"] = 2
        r = transition_risks(f)
        self.assertIsNone(r["at_risk"]["pct"])
        self.assertEqual(r["all"]["pct"],0)
        self.assertEqual(r["at_risk"]["reason"],"no eligible pair")

    def test_bad_panel(self):
        f = panel()
        for other in [pd.concat([f,f]),f.assign(week=0),f.assign(tree=True),f.assign(stage=3),
                      f.assign(stage=np.nan),f.assign(fruit="same")]:
            with self.assertRaises(ValueError):
                transition_risks(other)
        for opts in [dict(draws=True),dict(seed=-1),dict(draws=0)]:
            with self.assertRaises(ValueError):
                transition_risks(f,**opts)
