"""Fabricated panels, grants and workbooks only."""
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from openpyxl import Workbook

from .data import FIELDS
from .extension import compare, load_extension
from .model import inputs
from .overlap import reconcile, STAGES, table2
from .stability import analyze, pairs_for, risk_stats, select, validate_entry
from .test_c2 import fixture


def put(p,obj):
    raw = json.dumps(obj).encode()
    p.write_bytes(raw)
    return sha256(raw).hexdigest()


class Scope(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dir = self.root/"local/c2-extension"
        self.dir.mkdir(parents=True)
        (self.root/"protocol").mkdir()
        self.keys = [dict(fruit_id=f"{i}_{j}",week=f"week_{t:02}")
                     for i in range(1,10) for j in (4,5,6) for t in range(1,11)]
        self.stages = [dict(k,stage=i%3) for i,k in enumerate(self.keys)]
        self.labels = [dict(k,co_review=None) for k in self.keys]
        self.meta = dict(version="fiction",recipient="C",purpose="retrospective_weather_only",
                         reviewed=True)
        self.met = [dict(r,**{f:i for f in FIELDS}) for i,r in enumerate(self.keys)]
        self.targets = []

    def load(self):
        for name,items in [("protocol/labels_template",self.labels),("local/weather_all",self.met),
                           ("protocol/targets_11_14",self.targets)]:
            (self.root/(name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in items))
        self.meta["files"] = {name:put(self.dir/name,obj) for name,obj in
                              (("scope.json",self.keys),("stages.json",self.stages))}
        self.pin = put(self.dir/"manifest.json",self.meta)
        return load_extension("fiction",self.pin,self.root)

    def test_expand_and_nesting(self):
        frame = self.load()
        p = pairs_for(frame)
        self.assertEqual((len(p),p.tree.nunique(),p.fruit.nunique()),(243,9,27))
        self.assertEqual(inputs(p,np.zeros((len(p),4)))["fi"].max(),26)
        with self.assertRaises(ValueError):
            inputs(p,np.ones((1,4)))
        with self.assertRaises(ValueError):
            inputs(p.assign(tree=11),np.ones((len(p),4)))

    def test_wrong_or_changed(self):
        self.load()
        for name,digest in [("other",self.pin),("fiction","0"*64)]:
            with self.assertRaises(ValueError):
                load_extension(name,digest,self.root)
        put(self.dir/"stages.json",[])
        with self.assertRaises(ValueError):
            load_extension("fiction",self.pin,self.root)

    def test_forbidden(self):
        for field,bad in [("recipient","D"),("purpose","verification"),("training_allowed",True),
                          ("reviewed",1)]:
            old = self.meta.copy()
            self.meta[field]=bad
            with self.assertRaises(ValueError):
                self.load()
            self.meta = old

    def test_bad_keys(self):
        for change in ("pilot","target","duplicate","late","missing","weather","boolean","extra"):
            with self.subTest(change=change):
                self.setUp()
                if change=="pilot":
                    self.labels[0]["co_review"]="D"
                elif change=="target":
                    self.targets.append(self.keys[0])
                elif change=="duplicate":
                    self.keys.append(self.keys[0])
                elif change=="late":
                    self.keys[0]["week"]="week_11"
                elif change=="missing":
                    self.stages.pop()
                elif change=="weather":
                    self.met.pop()
                elif change=="boolean":
                    self.stages[1]["stage"]=True
                elif change=="extra":
                    self.stages.append(self.stages[0])
                with self.assertRaises(ValueError):
                    self.load()


class Designs(unittest.TestCase):
    def setUp(self):
        self.frame = fixture()
        self.frame["stage"] = np.arange(len(self.frame))%3
        self.pairs = pairs_for(self.frame)

    def test_lag_median_before_pairing(self):
        gapped = self.frame.drop(index=[1])
        pairs = pairs_for(gapped)
        self.assertFalse(((pairs.fruit=="1_1") & pairs.week.isin([2,3])).any())
        s = select(pairs,"temp","lagparts",5)
        self.assertFalse(s.week.isin([5,6]).any())
        medians = gapped.groupby("week").temp.median()
        np.testing.assert_allclose(s.between,(s.week-1).map(medians))
        np.testing.assert_allclose(s.within+s.between,s.temp_lag)

    def test_risk(self):
        p = self.pairs.copy()
        p["stage_lag"] = 0
        p["stage"] = (p.week%3==0).astype(int)
        p["x"] = p.stage.astype(float)
        p.loc[p.week==12,"stage_lag"]=2
        result = risk_stats(p,"x")
        self.assertEqual(result["n"],int((p.stage_lag<2).sum()))
        self.assertEqual(result["valid"],5000)
        self.assertTrue(result["ci"][0]>0)
        self.assertIn("reason",risk_stats(p.assign(x=1),"x"))
        self.assertEqual(risk_stats(p.assign(stage_lag=2),"x")["n"],0)

    def test_changed_denominator(self):
        p = select(self.pairs,"rh","lagparts")
        data = dict(pairs=len(p),weeks=13,fruits=20,trees=10)
        with self.assertRaises(ValueError):
            validate_entry(dict(data,pairs=1),p,"rh",5,data)

    def test_resuming_different_input(self):
        with TemporaryDirectory() as t:
            put(Path(t)/"models.json",dict(config={}))
            with self.assertRaisesRegex(ValueError,"identical"):
                analyze(self.frame,Path(t),{})

    def test_matched_comparison(self):
        def result(sd):
            return dict(complete=True,config=dict(weeks=list(range(1,11))),
                        fits={f"{f}/{m}/0":dict(weeks=9,pairs=100,fruits=21,trees=7,
                              intervals={v:[-.5,.5,1.] for v in (f,f+"_lag","between","within")},
                              design=dict(sd={v:sd for v in (f,f+"_lag","between","within")}))
                              for f in FIELDS for m in ("now","lag","parts","lagparts")})
        a,b = result(2),result(1)
        rows = compare(a,b)
        self.assertEqual(len(rows),24)
        self.assertEqual(rows[0]["extension_on_pilot_sd"],[-1,1,2])
        b["fits"]["temp/now/0"]["weeks"]=8
        self.assertIn("reason",compare(a,b)[0])
        b["config"]["weeks"].pop()
        with self.assertRaises(ValueError):
            compare(a,b)


class Agreement(unittest.TestCase):
    def setUp(self):
        self.frame = fixture().iloc[:3].copy()
        self.frame["stage"] = [0,1,2]
        self.rows = [[f"week_{i+1:02}","1_1",s] for i,s in enumerate(STAGES)]

    def check(self,rows,title="Sheet"):
        out = BytesIO()
        wb = Workbook()
        wb.active.title=title
        wb.active.append(["周数","果实编号","果实阶段"])
        for r in rows:
            wb.active.append(r)
        wb.save(out)
        raw = out.getvalue()
        return reconcile(self.frame,raw,sha256(raw).hexdigest())

    def test_confirm_and_restrict(self):
        info,_ = self.check(self.rows+[["week_04","1_1","健康期"]])
        self.assertEqual((info["linear_kappa"],info["exact"],info["excluded"]),(1,3,1))
        self.assertTrue(info["all_confirmed"])

    def test_missing_and_disagree(self):
        self.rows[0][-1]="发病期"
        info,diff = self.check(self.rows[:2])
        self.assertEqual((info["matched"],info["different"],info["missing"]),(2,1,1))
        self.assertFalse(info["all_confirmed"])
        self.assertEqual(diff["differences"][0]["final"],2)

    def test_bad_workbook(self):
        for rows in (self.rows+self.rows[:1],[["week_01","1_1","=1"]],[["week_01","1_1","1"]]):
            with self.assertRaises(ValueError):
                self.check(rows)
        with self.assertRaisesRegex(ValueError,"digest"):
            reconcile(self.frame,b"invalid","0"*64)

    def test_reject_A_simulation_titles_even_if_pinned(self):
        for title in ("模拟数据","模拟数据_禁止交付","禁止提交","ＭＯＣＫ","Simulated","S m o k e"):
            with self.subTest(title=title),self.assertRaisesRegex(ValueError,"simulated"):
                self.check(self.rows,title=title)

    def test_match_by_period_and_use_matched_denominator(self):
        self.frame["week"] = [9,10,11]
        status,_=self.check([["week_09","1_1",STAGES[0]],["week_11","1_1",STAGES[1]]])
        early=status["through_week_10"]
        self.assertEqual((status["approved"],status["matched"],status["pairs"]),(3,2,2))
        self.assertEqual(status["agreement"],.5)
        self.assertEqual((early["approved"],early["matched"],early["pairs"]),(2,1,1))
        self.assertEqual(early["agreement"],1)
        self.assertIsNone(early["linear_kappa"])
        self.assertFalse(early["all_confirmed"])
        self.assertAlmostEqual(status["linear_kappa"],.5)

    def test_no_early_match_or_adjacent_pair(self):
        self.frame["week"] = [1,3,12]
        status,_=self.check([["week_12","1_1",STAGES[2]]])
        early=status["through_week_10"]
        self.assertEqual((early["matched"],early["missing"],early["pairs"]),(0,2,0))
        self.assertIsNone(early["agreement"])
        self.assertIsNone(early["linear_kappa"])
        self.assertFalse(early["all_confirmed"])

    def test_table2_has_no_individual_keys(self):
        status,_=self.check(self.rows)
        with TemporaryDirectory() as td:
            path=Path(td)/"review.csv"
            for flag,expected in ((False,["首轮全期","首轮前十周"]),(True,["扩展前十周"])):
                table2(path,status,extension=flag)
                with path.open(encoding="utf-8-sig",newline="") as fp:
                    rows=list(csv.DictReader(fp))
                self.assertEqual([r["period"] for r in rows],expected)
                self.assertEqual(rows[0]["linear_kappa"],"1.0")
                self.assertEqual(rows[0]["mode"],"DRAFT")
                self.assertNotIn("fruit_id",rows[0])
                self.assertNotIn("week",rows[0])

    def test_reject_full_period_in_expansion_table(self):
        self.frame["week"]=[1,2,14]
        status,_=self.check(self.rows)
        with TemporaryDirectory() as td:
            out=Path(td)/"review.csv"
            with self.assertRaisesRegex(ValueError,"first ten"):
                table2(out,status,extension=True)
            self.assertFalse(out.exists())
