"""Generated examples for the role-aware D2 handoff. No project observations."""
from copy import deepcopy
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from tools.c_weather_plan import (digest as keys_digest, filter_mock, reconstruct,
                                  window_digests)
from tools.check_d_scope import read_supervision
from .test_window_plan import fixture
from .verify_gain import digest, permitted, truth_matrix


class Separation(unittest.TestCase):
    def setUp(self):
        self.groups, self.train, self.test, self.history = fixture()
        self.supervised = {k for k in self.history if k[0]!="3_1"}

    def test_supervision_removes_training_only(self):
        for tree in range(2,11):
            with self.subTest(tree=tree):
                supervised = {k for k in self.history if k[0]!=f"{tree}_1"}
                parts,cov,summary = reconstruct(self.groups,self.train,self.test,
                                                self.history,supervision=supervised)
                self.assertEqual((summary["training_windows"],summary["held_windows"]),(8,9))
                for f,(fit,held) in parts.items():
                    role = "test" if tree in self.groups[f-1] else "train"
                    self.assertEqual(cov[str(f)][str(tree)],dict(role=role,n=int(role=="test")))
                    self.assertNotIn(tree,[r["tree"] for r in fit])
                    self.assertEqual(tree in [r["tree"] for r in held],role=="test")
                    self.assertEqual(summary["folds"][f-1]["weather_scale_keys"],3*len(fit))

    def test_partial_or_extra_supervision_rejected(self):
        for invalid in (set(), self.supervised-{("2_1","week_06")},
                        self.supervised|{("1_1","week_03")}):
            with self.assertRaises(ValueError):
                reconstruct(self.groups,self.train,self.test,self.history,supervision=invalid)

    def test_equal_counts_do_not_imply_equal_identities(self):
        parts,_,_ = reconstruct(self.groups,self.train,self.test,self.history,
                                supervision=self.supervised)
        locked = window_digests(parts)
        for pos,role in enumerate(("fit","held")):
            other = deepcopy(parts)
            other[1][pos][0]["fruit_id"] = "2_88"
            self.assertNotEqual(window_digests(other)["1"][role],locked["1"][role])
        parts[1][0].reverse()
        self.assertEqual(window_digests(parts),locked)

    def test_legacy_filter_cannot_discard_hold(self):
        legacy = SimpleNamespace(_filter_partitions=lambda a,b: (a,b))
        new = SimpleNamespace(supervision_subset=True,_filter_partitions=lambda a,b,c:(b,c))
        self.assertEqual(filter_mock(legacy,{},self.history),({},self.history))
        with self.assertRaises(ValueError):
            filter_mock(legacy,{},self.history,supervision=self.supervised)
        self.assertEqual(filter_mock(new,{},self.history,supervision=self.supervised),
                         (self.history,self.supervised))


class LocalApproval(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)/"generated"
        self.data.mkdir()
        self.groups = fixture()[0]
        self.labels = [dict(fruit_id=f,week=w,co_review=None)
                       for f in ("2_1","3_1","4_1") for w in ("week_08","week_09","week_10")]
        self.keys = {(r["fruit_id"],r["week"]) for r in self.labels if r["fruit_id"]=="2_1"}
        policies = {}
        for fn,n in (("original.json",3),("candidate.json",2)):
            allowed = {f:["week_08","week_09","week_10"] for f in ("2_1","3_1","4_1")[:n]}
            policies[fn] = self.save(fn,dict(groups=self.groups,version="B1-holdout-v1",allowed=allowed))
        self.train = [dict(fruit_id=f,week=w,reviewed=True,training_allowed=True,stage=0)
                      for f,w in sorted(self.keys)]
        self.meta = dict(version=self.data.name,synthetic_bank=False,training_allowed=True,
                         policies_confirmed=True,reviewed=True,fold_isolation_checked=True,
                         policies=policies,training_fruits=["2_1"],training_keys_sha256=keys_digest(sorted(self.keys)),
                         train_sha256=self.save("train.jsonl",self.train))
        self.save("manifest.json",self.meta)
        self.held = [dict(fruit_id=f,target_weeks=["week_11",None,"week_13","week_14"])
                     for f in ("2_1","3_1")]
        self.truth = [dict(fruit_id="2_1",week="week_13",stage=0,reviewed=True,scoring_allowed=True)]
        self.pred = "1"*64

    def save(self,name,obj):
        p = self.data/name
        if name.endswith("jsonl"):
            txt = "".join(json.dumps(r)+"\n" for r in obj)
        else:
            txt = json.dumps(obj)
        p.write_bytes(txt.encode())
        return digest(p)

    def check(self):
        return permitted(self.data,self.groups,self.labels)

    def score(self,truth=None,change=None,wrong_pin=False):
        truth = self.truth if truth is None else truth
        pin = self.save("outer.jsonl",truth)
        keys = sorted((r["fruit_id"],r["week"]) for r in truth)
        permit = dict(scoring_allowed=True,version=self.data.name,outer_sha256=pin,
                      predictions_sha256=self.pred,scoring_keys_sha256=keys_digest(keys))
        permit.update(change or {})
        approved = self.save("scoring.json",permit)
        return truth_matrix(self.held,"real",self.data,pin,pred_pin=self.pred,approved_fruits={"2_1"},
                            scoring_pin="a"*64 if wrong_pin else approved)[0]

    def test_held_history_without_supervision_stays_masked(self):
        history,supervision = self.check()
        self.assertEqual((len(history),len(supervision)),(6,3))
        self.assertEqual(supervision,self.keys)
        self.assertEqual(self.score().tolist(),[[-1,-1,0,-1],[-1,-1,-1,-1]])

    def test_approval_bound_to_version_predictions_labels_and_keys(self):
        for change in (dict(scoring_allowed=1),dict(version="unrelated"),dict(outer_sha256="a"*64),
                       dict(predictions_sha256="d"*64),dict(scoring_keys_sha256="4"*64)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.score(change=change)
        with self.assertRaises(ValueError):
            self.score(wrong_pin=True)

    def test_no_hold_pseudolabel_or_wrong_target(self):
        for change in (dict(fruit_id="3_1"),dict(fruit_id="4_1"),dict(week="week_12"),dict(stage=-1),
                       dict(stage=True),dict(reviewed=False),dict(scoring_allowed=1),dict(scratch=True)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.score([dict(self.truth[0],**change)])
        for bad in ([],self.truth*2):
            with self.assertRaises(ValueError):
                self.score(bad)

    def test_whole_fruit_and_training_file_pins(self):
        for change in (dict(training_fruits=[]),dict(training_fruits=["2_1","2_1"]),
                       dict(training_fruits=["4_1"]),dict(training_keys_sha256="b"*64),
                       dict(train_sha256="a"*64)):
            self.save("manifest.json",dict(self.meta,**change))
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.check()
        for rows in (self.train[1:],self.train+self.train[:1],
                     [dict(r,training_allowed=1) for r in self.train],
                     [dict(r,stage=True) for r in self.train],
                     [dict(r,scratch=3) for r in self.train]):
            pin = self.save("train.jsonl",rows)
            self.save("manifest.json",dict(self.meta,train_sha256=pin))
            with self.assertRaises(ValueError):
                self.check()

    def test_metadata_preview_does_not_need_training_file(self):
        path = self.data/"manifest.json"
        pins = [(self.data/k,v) for k,v in self.meta["policies"].items()]
        history,_ = self.check()
        (self.data/"train.jsonl").unlink()
        self.assertEqual(read_supervision(path,digest(path),pins,history),self.keys)
        with self.assertRaises(ValueError):
            read_supervision(path,"0"*64,pins,history)
        with self.assertRaises(ValueError):
            read_supervision(path,digest(path),pins[::-1],history)
        self.save("manifest.json",dict(self.meta,training_allowed=False))
        with self.assertRaises(ValueError):
            read_supervision(path,digest(path),pins,history)

    def test_permission_before_truth_access(self):
        self.save("scoring.json",dict(scoring_allowed=False))
        with self.assertRaisesRegex(ValueError,"scoring approval"):
            truth_matrix(self.held,"real",self.data,"0"*64,pred_pin=self.pred,approved_fruits={"2_1"})


if __name__=="__main__":
    unittest.main()
