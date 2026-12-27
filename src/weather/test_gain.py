"""Known-answer and failure-path tests. No team data is used."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .gain import SEEDS, paired, scores, sensitivity
from .verify_gain import D_PAIRS, check_run, compare_paired, same, truth_matrix, unique


class Paired(unittest.TestCase):
    def setUp(self):
        self.trees = np.repeat([1,2,4,5,6,7,8,9,10],3)
        self.y = np.tile(np.arange(3)[:,None],(9,4))
        self.perfect = np.eye(3)[self.y]
        self.wrong = np.roll(self.perfect,1,axis=2)
        self.prob = {s:{"weather":self.perfect,"calendar":self.wrong,
                        "weather_shuffle":self.perfect} for s in SEEDS}

    def calc(self):
        return paired(self.y,self.prob,self.trees,draws=500,
                      contrasts=[("weather","calendar"),("weather","weather_shuffle")])

    def test_perfect_vs_cycle(self):
        p,rows = self.calc()
        self.assertEqual(p["weather"][0]["macro_f1"],1)
        self.assertEqual(p["calendar"][0]["macro_f1"],0)
        for r in rows:
            self.assertEqual(r["all_trees"],9)
            self.assertEqual((r["valid"],r["n"]),(500,27))
            v = float(r["reference"]=="calendar")
            self.assertEqual((r["delta_macro_f1"],r["lo95"],r["hi95"]),(v,v,v))
            self.assertEqual(r["seed_delta"],[v]*3)

    def test_average_probabilities_before_classification(self):
        for s in SEEDS[:2]:
            self.prob[s]["weather"] = .499*self.perfect+.501*self.wrong
        _,rows = self.calc()
        self.assertEqual(rows[0]["seed_delta"],[0,0,1])
        self.assertEqual(rows[0]["delta_macro_f1"],1)

    def test_missing_class(self):
        self.y[self.y[:,2]==1,2]=-1
        p,r = self.calc()
        self.assertIsNone(p["weather"][2]["macro_f1"])
        self.assertIsNone(p["weather"][2]["onset_recall"])
        self.assertEqual((r[4]["n"],r[4]["missing"],r[4]["valid"]),(18,9,0))
        self.assertIsNone(r[4]["delta_macro_f1"])
        self.assertIsNone(r[4]["lo95"])
        self.assertFalse(r[4]["stable_interval"])

    def test_different_horizon_clusters(self):
        self.y[:6,0]=-1
        self.y[3:,1]=-1
        self.y[:,3]=-1
        _,r = self.calc()
        self.assertEqual((r[0]["trees"],r[0]["n"]),(7,21))
        self.assertEqual((r[2]["trees"],r[2]["active"]["valid"]),(1,0))
        self.assertFalse(r[2]["stable_interval"])
        self.assertEqual((r[6]["trees"],r[6]["n"],r[6]["valid"]),(0,0,0))

    def test_rare_outcome(self):
        self.y[1:,0] = np.where(self.y[1:,0]==0,-1,self.y[1:,0])
        _,r = self.calc()
        self.assertTrue(0<r[0]["valid"]<450)
        self.assertFalse(r[0]["stable_interval"])

    def test_single_active_tree_keeps_only_raw_audit_for_d(self):
        self.y[3:,0] = -1
        audit = []
        _,rows = paired(self.y,self.prob,self.trees,draws=500,
                        contrasts=[("weather","calendar")],audit_pooled=audit)
        self.assertEqual(rows[0]["delta_macro_f1"],1.)
        self.assertEqual((rows[0]["lo95"],rows[0]["hi95"],rows[0]["valid"]),(None,None,0))
        self.assertEqual(rows[0]["active"],dict(lo95=None,hi95=None,valid=0))
        self.assertFalse(rows[0]["stable_interval"])
        self.assertTrue(0<audit[0]["valid"]<500)
        self.assertEqual((audit[0]["lo95"],audit[0]["hi95"]),(1.,1.))
        self.assertEqual((rows[1]["valid"],audit[1]["valid"]),(500,500))

    def test_both_draw_sets_must_have_enough_valid_repeats(self):
        # Four active trees. Only the first two contain stage 2.
        self.y[12:,0] = -1
        self.y[[8,11],0] = -1
        _,rows = paired(self.y,self.prob,self.trees,draws=5000,
                        contrasts=[("weather","calendar")])
        self.assertLess(rows[0]["valid"],4500)
        self.assertGreaterEqual(rows[0]["active"]["valid"],4500)
        self.assertFalse(rows[0]["stable_interval"])

    def test_equal_tree_preserves_perfect_rare_class_f1(self):
        y = np.repeat(np.array([0]*9+[1]+[0]*9+[2])[:,None],4,axis=1)
        t = np.repeat([1,2],10)
        p = np.eye(3)[y]
        probs = {s:{"a":p,"b":np.roll(p,1,axis=2)} for s in SEEDS}
        rows = sensitivity(y,probs,t,draws=100,contrasts=[("a","b")])
        for row in rows:
            self.assertAlmostEqual(row["equal_tree_delta"],1.)
            self.assertAlmostEqual(row["delta_macro_f1"],1.)

    def test_equal_tree_matches_replicated_uneven_clusters(self):
        # Replicate each tree's observations to the least common multiple
        # of the two tree sizes for an independent integer-count oracle.
        t = np.repeat([1,2],[4,10])
        y = np.repeat(np.array([0,0,0,1]+[0]*8+[1,2])[:,None],4,axis=1)
        p = np.eye(3)[y]
        q = p.copy()
        q[[0,12]] = np.roll(q[[0,12]],1,axis=2)
        probs = {s:{"a":p,"b":q} for s in SEEDS}
        rows = sensitivity(y,probs,t,draws=100,contrasts=[("a","b")])
        j = np.repeat(np.arange(len(y)),np.where(t==1,5,2))
        for r,score in zip(rows,scores(y[j],q[j])):
            self.assertAlmostEqual(r["equal_tree_delta"],1-score["macro_f1"])
            self.assertNotAlmostEqual(r["equal_tree_delta"],r["delta_macro_f1"])

    def test_unbalanced_tree_counts(self):
        ids = np.r_[np.arange(27),[0]*63]
        y,t = self.y[ids],self.trees[ids]
        a = self.perfect[ids]
        a[t==1] = self.wrong[ids][t==1]
        models = {s:{"a":a,"b":self.perfect[ids]} for s in SEEDS}
        _,r = paired(y,models,t,draws=500,contrasts=[("a","b")])
        self.assertLess(r[0]["delta_macro_f1"],0)
        self.assertLess(r[0]["lo95"],0)
        self.assertEqual(r[0]["hi95"],0)

    def test_bad_probs(self):
        for bad in (self.perfect*2,self.perfect[:3],self.perfect*np.nan,-self.perfect):
            with self.assertRaises(ValueError):
                scores(self.y,bad)
        with self.assertRaises(ValueError):
            scores(self.y.astype(float),self.perfect)
        self.prob[29].pop("calendar")
        with self.assertRaises(ValueError):
            self.calc()

    def test_mismatched_seed(self):
        self.prob.pop(17)
        with self.assertRaises(ValueError):
            self.calc()


class Locks(unittest.TestCase):
    def test_missing_pins(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"config.json").write_text("{}")
            (root/"predictions.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"independent"):
                check_run(root,root,"real",None)
            (root/"outer.jsonl").write_text("must never parse")
            with self.assertRaisesRegex(ValueError,"independent"):
                truth_matrix([],"real",root,None)

    def test_missing_pin_before_file_access(self):
        with TemporaryDirectory() as tmp:
            for bad in ("","X"*64,None,0):
                with self.assertRaisesRegex(ValueError,"independent"):
                    truth_matrix([],"real",Path(tmp),bad)
            with self.assertRaises(ValueError):
                truth_matrix([],"unspecified",Path(tmp),None)

    def test_corrupted_tables(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"paired.csv"
            cols = "mode model reference horizon delta_macro_f1 lo95 hi95 valid draws".split()
            expected = [dict(zip(cols,["smoke",a,b,h,.01,-.01,.02,4930,5000]))
                        for a,b in D_PAIRS for h in range(1,5)]
            def check(rows):
                with path.open("w",newline="") as f:
                    writer = csv.DictWriter(f,fieldnames=cols)
                    writer.writeheader()
                    writer.writerows(rows)
                compare_paired(path,"smoke",expected)
            check(expected)
            for records in [expected[:-1],expected+expected[:1],
                            [dict(expected[0],lo95=.01)]+expected[1:],
                            [dict(expected[0],mode="real")]+expected[1:]]:
                with self.assertRaises(ValueError):
                    check(records)

    def test_invalid_json(self):
        with self.assertRaises(ValueError):
            unique([("f",1),("f",2)])
        for a,b in [([1],[1,1]),(1.,float("nan")),({"n":1},{"n":True})]:
            with self.assertRaises(ValueError):
                same(a,b)
