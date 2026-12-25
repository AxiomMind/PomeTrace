"""Private data are never required to exercise the report checks."""
import copy
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .supplement import FACTORS, MODES, effects, estimates, load, scaled, validate


def fixture(end):
    source = {"panel_sha256":"test-panel"}
    base = dict(source=source,description={"weekly":[{"worse":1}]*14},models={})
    config = dict(weeks=list(range(1,end+1)),omit=end==14,reuse=end==14,trees=10,fruits=20,
                  rows=end*20,pairs=(end-1)*20,tune=800,draws=1200,source=source,worse=end)
    fits,risks = {},{}
    for f in FACTORS:
        for mode,spec in MODES.items():
            for gap in range(15 if end==14 else 1):
                w = set(range(2,end+1))-{gap,gap+1}
                data = dict(factor=f,spec=spec,pairs=len(w)*20-2*(f=="rh" and 14 in w),
                            trees=10,fruits=20,weeks=len(w))
                terms = [t for m,t,_ in effects(f) if m==mode]
                if f=="precip_rate" and mode=="parts" and gap in (8,9):
                    data["reason"]="between"
                else:
                    data.update(intervals={t:[-.5,0.,.5] for t in terms},
                                design=dict(sd={t:2 for t in terms}),
                                diagnostic=dict(passed=True,rhat_max=1.001,divergences=0,
                                                ess_bulk_min=500,ess_tail_min=600))
                fits[f"{f}/{mode}/{gap}"]=data
                if gap==0 and mode!="lagparts":
                    base["models"][f"{f}_{spec}"]=copy.deepcopy(data)
        for mode in ("now","lag"):
            risks[f+"/"+mode] = dict(n=70,counts=[[35,4],[35,3]],difference=-1/35,valid=5000,
                                      draws=5000,trees=10,fruits=19,weeks=end-1,ci=[-.2,.1])
    return base,dict(config=config,fits=fits,risks=risks,complete=True)


class Details(unittest.TestCase):
    def test_valid_and_excluded(self):
        r,a = fixture(14)
        _,b = fixture(10)
        validate(a,r,14)
        validate(b,r,10)
        rows = list(csv.reader(StringIO(estimates(a,b).decode("utf-8-sig"))))
        self.assertEqual(len(rows),385)
        self.assertTrue(all(len(row)==len(rows[0]) for row in rows))
        self.assertEqual(sum(row[-1]=="between" for row in rows),4)

    def test_common_units(self):
        _,a=fixture(14)
        ref = a["fits"]["temp/lag/0"]
        b = copy.deepcopy(ref)
        b["design"]["sd"]["temp_lag"]=1
        self.assertEqual(scaled(b,ref,"temp_lag"),[-1,0,1])

    def test_mixed_results(self):
        for bad in ("panel","weeks","gap","interval","risk","diagnostic"):
            r,a = fixture(14)
            if bad=="panel":
                a["config"]["source"]={"panel_sha256":"other"}
            elif bad=="weeks":
                a["config"]["weeks"].pop()
            elif bad=="gap":
                a["fits"]["rh/lagparts/1"]["pairs"]+=1
            elif bad=="interval":
                a["fits"]["temp/now/0"]["intervals"]["temp"][1]=.1
            elif bad=="risk":
                a["risks"]["temp/lag"]["difference"]+=.0001
            elif bad=="diagnostic":
                a["fits"]["rh/lagparts/4"]["diagnostic"]["rhat_max"]=1.1
            with self.assertRaises(ValueError):
                validate(a,r,14)

    def test_digest_changed(self):
        with TemporaryDirectory() as t:
            p = Path(t)
            (p/"index.json").write_text('{"summary.json":"wrong"}')
            (p/"summary.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"摘要"):
                load(p,p,{})
