"""Synthetic fixtures only. Confirm group support, scaling and deletion definitions."""
import itertools
import json
import unittest

import numpy as np
import pandas as pd

from .data import FIELDS, consecutive
from .rehearsal import artificial
from .stratified import stratified


def alternating():
    # Two independent transitions per fruit, separated by an unobserved week.
    return pd.DataFrame([(f"{tree}_1",tree,week,x,x,x,x,int(week in (2,5) and x))
        for tree,x in ((2,0.),(9,1.)) for week in (1,2,4,5)],
        columns=["fruit","tree","week",*FIELDS,"stage"])


def direct(p, col, scale):
    """Reference from centered observations, with repeated rows for resampled trees."""
    if p.empty:
        return None
    x = p[col]
    y = (p.stage>p.stage_lag).astype(float)
    group = [p.week, p.stage_lag]
    dx = x-x.groupby(group).transform("mean")
    dy = y-y.groupby(group).transform("mean")
    return float(100*scale*(dx@dy)/(dx@dx)) if dx@dx>1e-12 else None


class Stratified(unittest.TestCase):
    def test_group_and_continuous_known_answers(self):
        r = stratified(alternating())
        self.assertEqual(r["calendar"],[1,2,4,5])
        for row in r["terms"].values():
            a,b = row["grouped"],row["continuous"]
            self.assertEqual((row["cut"],a["n"],a["estimate_pp"]),(.5,4,100.))
            self.assertEqual((b["scale"],b["estimate_pp"]),(.5,50.))
            self.assertEqual((a["weeks"],a["events"],a["supported"]),(2,2,2))
            self.assertEqual(a["valid_probability"],.5)
            self.assertLess(a["valid"],4500)
            self.assertEqual(a["interval_reason"],"low valid fraction")
            self.assertIsNone(a["ci95_pp"])
            self.assertIsNone(a["omit_tree"]["bounds"])
            self.assertEqual(a["omit_week"],dict(attempted=4,valid=4,bounds=[100.,100.]))

    def test_same_tree_still_has_within_tree_contrasts(self):
        frame = alternating()
        frame["tree"] = 9
        frame["fruit"] = np.where(frame.temp==0,"9_2","9_1")
        a = stratified(frame,draws=100)["terms"]["temp/lag"]["grouped"]
        self.assertEqual((a["sampled_trees"],a["valid_probability"]),(1,1.))
        self.assertEqual((a["interval_reason"],a["ci95_pp"]),("one contributing tree",None))

    def test_single_week_no_confidence_interval(self):
        a = stratified(alternating().query("week<=2"),draws=30)["terms"]["rh/now"]["continuous"]
        self.assertEqual(a["n"],2)
        self.assertIsNone(a["ci95_pp"])
        self.assertEqual(a["interval_reason"],"one contributing week")
        self.assertEqual(a["omit_week"]["valid"],0)

    def test_no_support_and_no_false_zero(self):
        frame = alternating()
        frame["temp"] = frame.week
        frame["rh"] = np.nan
        d = stratified(frame,draws=30)["terms"]
        for mode in ("now","lag"):
            a = d["temp/"+mode]["continuous"]
            self.assertEqual((a["eligible"],a["supported"]),(4,0))
            self.assertNotIn("estimate_pp",a)
            self.assertEqual(d["rh/"+mode]["grouped"]["eligible"],0)
        json.dumps(d,allow_nan=False)

    def test_no_risk_and_no_bridging(self):
        a = alternating()
        a.loc[a.week==1,"stage"] = 2
        a.loc[a.week==5,"rh"] = np.nan
        d = stratified(a,draws=30)["terms"]
        for mode in ("now","lag"):
            self.assertEqual(d["temp/"+mode]["continuous"]["eligible"],2)
            self.assertEqual(d["rh/"+mode]["continuous"]["eligible"],0)
        gap = stratified(a.query("week in (1,4)"),draws=30)
        self.assertTrue(all(x["grouped"]["eligible"]==0 for x in gap["terms"].values()))

    def test_exact_probability_on_noncontiguous_trees(self):
        a = alternating()
        extra = a[a.tree==9].assign(tree=6,fruit="6_1")
        v = stratified(pd.concat([a,extra],ignore_index=True),draws=500)["terms"]["temp/now"]
        ok = [len({int(t!=2) for t in r})>1 for r in itertools.product([2,6,9],repeat=3)]
        self.assertAlmostEqual(v["continuous"]["valid_probability"],float(np.mean(ok)))

    def test_bootstrap_and_deletions_against_literal_repeats(self):
        f = artificial(fruits=18,rows=147)
        f = f.loc[~f.tree.isin([3,7])]
        a = stratified(f,draws=81,seed=35)["terms"]["rh/lag"]["continuous"]
        q = consecutive(f).dropna(subset=["rh","rh_lag"]).query("stage_lag<2")
        ts = sorted(q.tree.unique())
        size = len(ts)
        self.assertEqual(size,7)
        samples = np.random.default_rng(35).multinomial(size,np.full(size,1/size),81)
        def calc(p):
            return direct(p,"rh_lag",a["scale"])
        self.assertAlmostEqual(a["estimate_pp"],calc(q))
        boot = [calc(pd.concat([q[q.tree==t] for t in np.repeat(ts,w)],ignore_index=True))
                for w in samples]
        np.testing.assert_allclose(a["ci95_pp"],np.quantile(boot,[.025,.975]),atol=1e-10)
        omit_tree = [calc(q[q.tree!=t]) for t in ts]
        omit_week = [calc(q[~q.week.isin([t,t+1])]) for t in range(1,11)]
        for key,expected in (("omit_tree",omit_tree),("omit_week",omit_week)):
            np.testing.assert_allclose(a[key]["bounds"],[min(expected),max(expected)],atol=1e-10)

    def test_different_previous_stages_must_not_be_pooled(self):
        f = alternating()
        f.loc[(f.tree==9)&f.week.isin([1,4]),"stage"] = 1
        t = stratified(f,draws=30)["terms"]["temp/now"]["grouped"]
        self.assertEqual((t["eligible"],t["supported"]),(4,0))

    def test_matching_humidity_and_preservation(self):
        frame = artificial(fruits=24,rows=219)
        frame.loc[frame.week==4,"rh"] = np.nan
        original = frame.copy(deep=True)
        out = stratified(frame,draws=151)
        v = out["terms"]
        self.assertEqual(v["rh/now"]["continuous"]["eligible"],v["rh/lag"]["continuous"]["eligible"])
        self.assertLess(v["rh/now"]["continuous"]["eligible"],v["temp/now"]["continuous"]["eligible"])
        pd.testing.assert_frame_equal(frame,original)
        text = json.dumps(out,allow_nan=False)
        self.assertTrue(all(fid not in text for fid in frame.fruit.unique()))

    def test_refuse_bad_rows(self):
        a = alternating()
        bad = a.copy()
        bad.loc[0,"tree"] = 9
        for f in (pd.concat([a,a]),a.assign(temp=np.inf),a.assign(week=0),
                  a.assign(stage=4),a.assign(stage=np.nan),bad):
            with self.assertRaises(ValueError):
                stratified(f,draws=20)
        for n in [True,0,-1,1.5]:
            with self.assertRaises(ValueError):
                stratified(a,draws=n)
