import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.forecast.d2_scope import approved_rows, development_keys
from src.forecast.protocol import ROOT, load_protocol, read_rows
from tools.d2_analysis import paired


class FinalChecks(unittest.TestCase):
    def test_refit_rejects_ambiguous_plan(self):
        from src.forecast.d3 import validate_plan, ALL, SEEDS
        plan = dict(mode="real",version="approved",limit=0,folds=[1,2,3,4,5],
                    seeds=list(SEEDS),variants=list(ALL))
        validate_plan(plan)
        for patch in (dict(version="synthetic"),dict(version="b2-interface-only"),
                      dict(mode="unknown"),dict(limit=1),dict(folds=[1]),
                      dict(seeds=[17]),dict(variants=list(ALL)+["full"])):
            with self.assertRaises(ValueError):
                validate_plan({**plan,**patch})

    def test_policy_scope(self):
        groups, train, _, _ = load_protocol()
        valid = {r["fruit_id"] for r in read_rows(ROOT/"protocol/labels_template.jsonl")
                 if r["co_review"] is None}
        rows = [r for r in train if r["fruit_id"] in valid and r["origin"]=="week_03"][:2]
        allowed = {r["fruit_id"]:r["history"]+r["target_weeks"] for r in rows}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = {}
            for name in ("original.json","candidate.json"):
                raw = json.dumps(dict(groups=groups,allowed=allowed,version="B1-holdout-v1")).encode()
                (root/name).write_bytes(raw)
                pins[name] = hashlib.sha256(raw).hexdigest()
                allowed[rows[-1]["fruit_id"]].pop()
            meta = dict(version=root.name,policies=pins,reviewed=True,fold_isolation_checked=True,
                        policies_confirmed=True,synthetic_bank=False,training_allowed=True)
            manifest = root/"manifest.json"
            manifest.write_text(json.dumps(meta))
            self.assertEqual(approved_rows(root,rows,training=True),rows[:1])
            self.assertEqual(approved_rows(root,rows,training=False),rows)
            policy = (root/"original.json",pins["original.json"])
            for items in ([policy],[policy,policy]):
                with self.assertRaises(ValueError):
                    development_keys(items,1,10)
            manifest.write_text(json.dumps(dict(meta,synthetic_bank=True)))
            with self.assertRaises(ValueError):
                approved_rows(root,rows,training=True)
            manifest.write_text(json.dumps(meta))
            (root/"original.json").write_text("{}")
            with self.assertRaises(ValueError):
                approved_rows(root,rows,training=True)

    def test_paired_null(self):
        y = np.tile(np.arange(3),3)[:,None].repeat(4,axis=1)
        variants = "weather calendar weather_shuffle full defects history last".split()
        rows = paired(y,{v:np.eye(3)[y] for v in variants},np.arange(9)//3,100)
        self.assertEqual(len(rows),20)
        for row in rows:
            self.assertEqual(row[3:],[0,0,0,100,100])
