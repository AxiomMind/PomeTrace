"""Synthetic acceptance and denominator checks, with no team inputs."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np

from .data import FIELDS
from .extension import compare, comparison_csv, process, pinned
from .paper_tables import assemble, direction, export
from .readiness import coverage, converted, deletion_stability
from .rehearsal import artificial
from .test_stability import put


def model_summary(omit=False):
    fits = {}
    for f in FIELDS:
        for mode in ("now","lag","parts","lagparts"):
            for t in range(11 if omit else 1):
                terms = (f, f+"_lag", "between","within")
                fits[f"{f}/{mode}/{t}"] = dict(pairs=100,trees=9,fruits=40,weeks=9,
                    design=dict(sd={term:2.0 if not t else 4.0 for term in terms}),
                    intervals={term:[1.,2.,4.] if t!=2 else [-3.,-1.,-.5] for term in terms})
    return dict(config=dict(omit=omit,weeks=list(range(1,11)),rows=200,fruits=20,
                            source=dict(version="test-reference")),complete=True,fits=fits)


def matched_result(detail, source):
    r = model_summary(True)
    r["config"].update(rows=detail["panel"]["n"],fruits=detail["panel"]["fruits"],source=source)
    for f in FIELDS:
        size = detail["factors"][f]["eligible"]
        for mode in ("now","lag","parts","lagparts"):
            r["fits"][f"{f}/{mode}/0"].update(pairs=size["n"],fruits=size["fruits"],
                                              trees=size["trees"],weeks=size["weeks"])
    return r


class Readiness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = artificial()

    def test_large_irregular_panel(self):
        r = coverage(self.frame,expected_rows=1087,expected_fruits=125)
        self.assertEqual(r["panel"],dict(n=1087,trees=9,fruits=125,weeks=10))
        self.assertEqual(r["pairs"]["n"],838)
        self.assertEqual(r["nonconsecutive_gaps"],124)
        self.assertEqual(r["common"]["n"],809)
        self.assertEqual(len(r["weekly"]),10)
        self.assertEqual(sum(w["adjacent"] for w in r["weekly"]),838)
        self.assertNotIn("fruit_id",json.dumps(r))
        self.assertNotIn("stage",json.dumps(r))

    def test_lag_matching_and_missingness(self):
        f = artificial(fruits=9,rows=90)
        f.loc[(f.tree==2)&(f.week==3), "temp"] = np.nan
        f.loc[(f.tree==3)&f.week.isin([2,3]), "temp"] = np.nan
        r = coverage(f)["factors"]["temp"]
        self.assertEqual((r["current_only"],r["previous_only"],r["neither"]),(2,2,1))
        self.assertEqual(r["eligible"]["n"],76)
        self.assertEqual(sum(r["by_response_week"]),76)
        for s in r["drop_week"]:
            t = s["omitted"]
            self.assertEqual(s["removed"],sum(r["by_response_week"][i-2]
                             for i in (t,t+1) if 2<=i<=10))
            self.assertEqual(s["n"]+s["removed"],76)

    def test_missing_entire_exposure(self):
        out = coverage(self.frame.assign(rh=np.nan))
        self.assertEqual(out["common"]["n"],0)
        self.assertEqual(out["factors"]["rh"]["neither"],838)
        self.assertEqual(out["factors"]["rh"]["eligible"]["n"],0)

    def test_counts_and_scope(self):
        for kw in (dict(expected_rows=1086),dict(expected_fruits=124),dict(expected_fruits=True)):
            with self.assertRaisesRegex(ValueError,"delivery note"):
                coverage(self.frame,**kw)
        for bad in (self.frame[self.frame.week!=8],self.frame.assign(tree=0),
                    self.frame.assign(stage=None),self.frame.iloc[[0,0,1,2]]):
            with self.assertRaises(ValueError):
                coverage(bad)

    def test_preflight_has_no_estimation_or_disk_writes(self):
        with TemporaryDirectory() as td, patch("src.weather.c2.extension.analyze") as fit:
            r = process(self.frame,{},Path(td),check_only=True)
            self.assertTrue(r["pairs_sufficient"])
            self.assertFalse(list(Path(td).iterdir()))
            fit.assert_not_called()

    def test_omit_on_common_scale(self):
        report=model_summary(True)
        report["fits"]["rh/lag/3"]={"reason":"diagnostic failure"}
        r=deletion_stability(report,"rh","lag","rh_lag",2.0)
        self.assertEqual((r["attempted"],r["valid"],r["positive"],r["negative"]),(10,9,8,1))
        self.assertEqual(r["median_range"],[-.5,1.])
        self.assertEqual(r["omitted_unavailable"],[3])
        self.assertEqual(r["failures"],{"diagnostic failure":1})

    def test_invalid_intervals_and_scales(self):
        fit=model_summary()["fits"]["rh/lag/0"]
        for invalid in (np.nan,0.,-1.,np.inf):
            with self.assertRaises(ValueError):
                converted(fit,"rh_lag",invalid)
        for invalid in ([.2,.5,.1],[0.,np.nan,1.],[1.,2.]):
            fit["intervals"]["rh_lag"]=invalid
            with self.assertRaises(ValueError):
                converted(fit,"rh_lag",1.)

    def test_empty_week_sensitivity(self):
        report=model_summary(True)
        for t in range(1,11):
            report["fits"][f"temp/now/{t}"]={"reason":"no variation"}
        report["fits"]["temp/lag/0"]["reason"]="diagnostic failure"
        rows=compare(model_summary(),report)
        self.assertIsNone(rows[0]["extension_omit"]["median_range"])
        self.assertEqual(rows[1]["reason"],"diagnostic failure")
        with TemporaryDirectory() as td:
            path=Path(td)/"comparison.csv"
            comparison_csv(path,rows)
            with path.open(encoding="utf-8-sig",newline="") as fp:
                x=list(csv.DictReader(fp))
            self.assertEqual(len(x),24)
            self.assertEqual((x[0]["omit_valid"],x[1]["extension_median"]),("0",""))
            self.assertTrue(all(None not in r for r in x))

    def test_postfit_exports_and_separate_versions(self):
        def fitted(frame,out,source,seed):
            return matched_result(coverage(frame),source)
        with TemporaryDirectory() as td, patch("src.weather.c2.extension.analyze",side_effect=fitted):
            root = Path(td)
            (root/"pilot10").mkdir()
            stamp = put(root/"pilot10/models.json",model_summary())
            put(root/"index.json",dict(pilot10=stamp))
            src = dict(version="different",panel_sha256="a"*64,manifest_sha256="b"*64)
            d = process(self.frame,src,root)
            self.assertEqual(d["comparison_terms"],24)
            risks = json.loads((root/d["directory"]/"DRAFT-stratified.json").read_bytes())
            self.assertEqual((risks["mode"],risks["source"],risks["reference"]),("DRAFT",src,stamp))
            self.assertEqual((len(risks["terms"]),risks["draws"]),(8,5000))
            for n,count in [(3,8),(4,4)]:
                with (root/d["directory"]/f"DRAFT-table{n}.csv").open(encoding="utf-8-sig") as fp:
                    data=list(csv.DictReader(fp))
                self.assertEqual(len(data),count)
                self.assertTrue(all(r["mode"]=="DRAFT" and None not in r for r in data))
            saved = json.loads((root/d["directory"]/"comparison.json").read_bytes())
            self.assertEqual(len(saved["description"]["weekly"]),10)
            self.assertNotEqual(process(self.frame,dict(src,manifest_sha256="c"*64),root)["directory"],
                                d["directory"])
            self.assertEqual(pinned(root/"pilot10/models.json",stamp),model_summary())
            with self.assertRaisesRegex(ValueError,"distinct grant"):
                process(self.frame,dict(src,version="test-reference"),root)
            put(root/"pilot10/models.json",{})
            with self.assertRaisesRegex(ValueError,"pin"):
                process(self.frame,src,root)

    def test_figure_requires_complete_coefficient_index(self):
        from .contrast_plot import index,plot
        terms=compare(model_summary(),model_summary(True))
        self.assertEqual(len(index(terms)),24)
        for bad in (terms[:-1],terms+[terms[0]],
                    [dict(terms[0],pilot=[1.,0.,2.])]+terms[1:]):
            with self.assertRaises(ValueError):
                index(bad)
        with TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                plot(terms,Path(td),simulated=1)

    def test_mock_exclusion(self):
        with TemporaryDirectory() as td, patch("src.weather.c2.extension.analyze") as fit:
            with self.assertRaisesRegex(ValueError,"simulation"):
                process(self.frame,dict(simulated=True),Path(td))
            fit.assert_not_called()

    def test_incomplete_or_non_boolean(self):
        ref = model_summary()
        for flag in (False,1,None):
            r=deepcopy(ref)
            r["complete"]=flag
            with self.assertRaises(ValueError):
                compare(ref,r)


class PaperTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detail=coverage(artificial())

    def setUp(self):
        self.pilot=model_summary()
        self.exp=matched_result(self.detail,dict(simulated=True))

    def build(self):
        return assemble(compare(self.pilot,self.exp),self.exp,self.detail,simulated=True)

    def test_corresponding_scales_and_support(self):
        self.exp["fits"]["temp/now/0"]["design"]["sd"]["temp"]=4.
        self.exp["fits"]["temp/parts/0"]["design"]["sd"]["within"]=4.
        main,split=self.build()
        self.assertEqual((len(main),len(split)),(8,4))
        self.assertEqual(main[0]["extension_on_pilot_sd_median"],1.)
        self.assertEqual(split[0]["parts_within_median"],2.)
        self.assertEqual((main[2]["extension_pairs"],split[1]["pairs"]),(809,809))
        self.assertEqual((main[0]["same_direction"],main[0]["valid_deletions"]),(9,10))
        self.assertEqual(main[0]["mode"],"SIMULATED")

    def test_failed_reference_does_not_hide_extension_decomposition(self):
        self.pilot["fits"]["temp/parts/0"]["reason"]="no variation"
        self.exp["fits"]["temp/lagparts/0"]["reason"]="diagnostic failure"
        self.exp["fits"]["temp/now/0"]["reason"]="insufficient effective data"
        main,split=self.build()
        self.assertEqual(split[0]["parts_between_median"],2.)
        self.assertIsNone(split[0]["lagparts_between_median"])
        self.assertEqual(split[0]["lagparts_reason"],"diagnostic failure")
        self.assertIsNone(main[0]["extension_on_pilot_sd_median"])
        self.assertIsNone(main[0]["same_direction"])
        self.assertTrue(main[0]["reason"])

    def test_sign_zero_empty_and_inconsistent_deletions(self):
        row=compare(self.pilot,self.exp)[0]
        row["extension_on_pilot_sd"]=[-4.,-2.,-1.]
        self.assertEqual(direction(row),(1,10,10,None))
        row["extension_on_pilot_sd"]=[-1.,0.,1.]
        self.assertIsNone(direction(row)[0])
        row["extension_omit"]["positive"]=8
        with self.assertRaisesRegex(ValueError,"counts"):
            direction(row)
        for t in range(1,11):
            self.exp["fits"][f"temp/now/{t}"]={"reason":"no variation"}
        main,_=self.build()
        self.assertEqual(main[0]["valid_deletions"],0)
        self.assertIsNone(main[0]["same_direction"])
        self.assertEqual(main[0]["reason"],"no valid deletions")

    def test_wrong_coverage_or_mode_writes_nothing(self):
        terms=compare(self.pilot,self.exp)
        with TemporaryDirectory() as td:
            for flag in (False,1,None):
                with self.assertRaises(ValueError):
                    export(Path(td),terms,self.exp,self.detail,simulated=flag)
            terms[1]["effective"][1]["pairs"]-=1
            with self.assertRaisesRegex(ValueError,"Cohort"):
                export(Path(td),terms,self.exp,self.detail,simulated=True)
            self.assertEqual(list(Path(td).iterdir()),[])

    def test_malformed_decomposition_interval(self):
        self.exp["fits"]["temp/parts/0"]["intervals"]["within"]=[4.,2.,1.]
        with self.assertRaises(ValueError):
            self.build()
