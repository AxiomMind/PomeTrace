"""C-side checks using only generated protocol fragments and class probabilities."""
from copy import deepcopy
import unittest

import numpy as np

from tools.c_weather_plan import check_a1_support, check_replay_config, reconstruct, validate_coverage
from .gain import SEEDS, scores, sensitivity


def fixture():
    groups = [[1,2],[3,4],[5,6],[7,8],[9,10]]
    train,test = [],[]
    for tree in range(1,11):
        meta = dict(fruit_id=f"{tree}_1",tree=tree,fold=(tree+1)//2)
        train.append(dict(meta,origin="week_07",history=["week_05","week_06","week_07"],
                          target_weeks=["week_08","week_09","week_10",None]))
        test.append(dict(meta,origin="week_10",history=["week_08","week_09","week_10"],
                         target_weeks=["week_11",None,"week_13","week_14"]))
    keys = {(r["fruit_id"],w) for r in train+test if r["tree"]!=1 for w in r["history"]}
    return groups,train,test,keys


class Support(unittest.TestCase):
    def setUp(self):
        self.frozen=[("2_2","week_01"),("3_2","week_08")]
        self.refs=[dict(fruit_id=f,week=w) for f,w in self.frozen]
        self.rows=[dict(fruit_id="1_1",week="week_07",role="train",support=self.refs[:1]),
                   dict(fruit_id="1_1",week="week_08",role="train",support=self.refs),
                   dict(fruit_id="3_1",week="week_09",role="train",support=self.refs),
                   dict(fruit_id="4_1",week="week_08",role="eval",support=self.refs)]

    def test_separate_frozen_pool_and_inner_exposure(self):
        s=check_a1_support(self.rows,[4,5],self.frozen,inner=3)
        self.assertEqual(s,dict(queries=4,support_keys=2,references=7,
                               inner_support_queries=2,other_train_tree_queries=1))
        self.assertIsNone(check_a1_support(self.rows,[4,5],self.frozen)["inner_support_queries"])

    def test_missing_duplicate_future_substitution_and_query_role(self):
        for change in (dict(support=[]),dict(support=self.refs),dict(support=self.refs[:1]*2),
                       dict(support=[dict(fruit_id="6_1",week="week_01")]),
                       dict(fruit_id="2_2"),dict(role="eval"),dict(week="week_11")):
            with self.subTest(change=change),self.assertRaises(ValueError):
                check_a1_support([dict(self.rows[0],**change)],[4,5],self.frozen)
        with self.assertRaises(ValueError):
            check_a1_support(self.rows*2,[4,5],self.frozen)

    def test_held_or_duplicate_support_and_invalid_inner(self):
        for bad in [[],self.frozen*2,self.frozen+[("4_3","week_01")]]:
            with self.assertRaises(ValueError):
                check_a1_support(self.rows,[4,5],bad)
        for inner in [True,4,5,11]:
            with self.assertRaises(ValueError):
                check_a1_support(self.rows,[4,5],self.frozen,inner=inner)


class Windows(unittest.TestCase):
    def test_mock_refit_requires_synthetic_cpu_config(self):
        cfg = dict(mode="smoke",version="synthetic",device="cpu",epochs=3,batch=32,
                   seeds=[17,29,43],limit=0,folds=list(range(1,6)))
        check_replay_config(cfg)
        for change in (dict(mode="real"),dict(version="review"),dict(device="cuda"),
                       dict(limit=False),dict(limit=1),dict(batch=0),dict(epochs=True),
                       dict(seeds=[17]),dict(seeds=[17,29.,43]),dict(folds=[1,2,3,4]),
                       dict(folds=[True,2,3,4,5]),dict(folds=[1.,2,3,4,5])):
            with self.subTest(change=change),self.assertRaises(ValueError):
                check_replay_config(dict(cfg,**change))

    def test_zero_role_and_counts(self):
        parts,coverage,summary = reconstruct(*fixture())
        self.assertEqual(coverage["1"]["1"],dict(role="test",n=0))
        self.assertEqual(coverage["2"]["1"],dict(role="train",n=0))
        self.assertEqual(summary["training_fold_memberships"],36)
        self.assertEqual(summary["training_windows"],9)
        self.assertEqual(summary["eval_history_keys"],27)
        self.assertEqual([(len(a),len(b)) for a,b in parts.values()],[(8,1)]+4*[(7,2)])
        validate_coverage(deepcopy(coverage),coverage)
        for edit in ("absent","role","boolean","count","fold"):
            bad = deepcopy(coverage)
            if edit=="absent":
                del bad["1"]["1"]
            elif edit=="role":
                bad["2"]["1"]["role"]="test"
            elif edit=="boolean":
                bad["1"]["2"]["n"]=True
            elif edit=="count":
                bad["1"]["2"]["n"]+=1
            else:
                del bad["5"]
            with self.assertRaises(ValueError):
                validate_coverage(bad,coverage)

    def test_no_holdout_targets_required(self):
        g,a,b,k=fixture()
        k.remove(("3_1","week_05"))
        _,cov,info = reconstruct(g,a,b,k)
        self.assertEqual(info["training_windows"],8)
        self.assertEqual(info["held_windows"],9)
        self.assertEqual(cov["1"]["3"]["n"],0)
        self.assertEqual(cov["2"]["3"]["n"],1)

    def test_missing_training_target(self):
        g,a,b,k=fixture()
        k.remove(("4_1","week_10"))
        _,cov,info = reconstruct(g,a,b,k)
        self.assertEqual((info["training_windows"],info["held_windows"]),(8,8))
        self.assertEqual(cov["1"]["4"]["n"],0)
        self.assertEqual(cov["2"]["4"]["n"],0)

    def test_bad_protocol_even_on_omitted_tree(self):
        for key,val in [("tree",True),("fold",True),("tree",6),("origin","week_10"),
                        ("history",["week_05","week_06","week_08"]),
                        ("target_weeks",["week_08","week_09","week_10","week_11"])]:
            g,a,b,k=fixture()
            a[0][key]=val
            with self.assertRaises(ValueError):
                reconstruct(g,a,b,k)

    def test_empty_and_duplicates(self):
        g,a,b,k=fixture()
        with self.assertRaises(ValueError):
            reconstruct(g,a,b,{p for p in k if p[0]!="2_1"})
        with self.assertRaises(ValueError):
            reconstruct(g,a,b+b[:1],k)


class Sensitivity(unittest.TestCase):
    def setUp(self):
        self.y = np.tile(np.arange(3)[:,None],(9,4))
        self.trees = np.repeat(np.arange(1,10),3)
        self.a = np.eye(3)[self.y]
        self.b = np.roll(self.a,1,axis=-1)

    def run_check(self):
        return sensitivity(self.y,{s:{"a":self.a,"b":self.b} for s in SEEDS},
                           self.trees,draws=500,contrasts=[("a","b")])

    def test_signed_secondary_scores(self):
        rows = self.run_check()
        for r in rows:
            self.assertEqual((r["drop_min"],r["drop_max"],r["drop_positive"]),(1,1,9))
            self.assertEqual((r["common_delta"],r["equal_tree_delta"]),(1,1))
            self.assertAlmostEqual(r["mae_delta"],-4/3)
            self.assertAlmostEqual(r["mae_lo95"],-4/3)
            self.assertEqual(r["onset_recall_delta"],1)
            self.assertEqual(r["onset_recall_valid"],500)

    def test_missing_rows_and_undefined_scores(self):
        self.y[:,2]=-1
        self.y[3:,3]=-1
        self.y[1,0]=-1
        r = self.run_check()
        self.assertEqual((r[0]["common_n"],r[0]["common_trees"]),(0,0))
        self.assertIsNone(r[0]["common_delta"])
        self.assertEqual((r[2]["trees"],r[2]["drop_valid"],r[2]["mae_valid"]),(0,0,0))
        self.assertIsNone(r[2]["equal_tree_delta"])
        self.assertIsNone(r[2]["onset_recall_delta"])
        self.assertEqual((r[3]["trees"],r[3]["mae_valid"]),(1,0))
        self.assertIsNone(r[3]["mae_lo95"])

    def test_one_tree_supports_class(self):
        self.y[4::3,1]=-1
        r = self.run_check()[1]
        self.assertEqual(r["drop_valid"],8)
        self.assertEqual(r["onset_recall_trees"],1)
        self.assertEqual(r["onset_recall_valid"],0)
        self.assertIsNone(r["onset_recall_hi95"])

    def test_equal_weight_and_direct_delete(self):
        self.a[:3] = self.b[:3]
        self.b = np.eye(3)[self.y]
        balanced = self.run_check()[0]["delta_macro_f1"]
        repeat = np.r_[np.arange(27),np.tile([0,1,2],20)]
        self.a,self.b,self.trees,self.y = (v[repeat] for v in (self.a,self.b,self.trees,self.y))
        row = self.run_check()[0]
        self.assertAlmostEqual(row["equal_tree_delta"],balanced)
        self.assertLess(row["delta_macro_f1"],balanced)
        vals = []
        for t in np.unique(self.trees):
            keep = self.trees!=t
            vals.append(scores(self.y[keep],self.a[keep])[0]["macro_f1"]-
                        scores(self.y[keep],self.b[keep])[0]["macro_f1"])
        self.assertAlmostEqual(row["drop_min"],min(vals))
        self.assertAlmostEqual(row["drop_max"],max(vals))
        self.assertEqual(row["drop_zero"],1)
