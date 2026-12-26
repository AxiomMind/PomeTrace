import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.forecast.d2_scope import approved_rows, development_keys, key_digest
from src.forecast.protocol import ROOT, load_protocol, read_rows
from tools.d2_analysis import paired


class FinalChecks(unittest.TestCase):
    def test_core_requires_explicit_suite_and_complete_folds(self):
        from src.forecast.d2 import CORE
        from src.forecast.d3 import validate_plan
        cfg = dict(mode="real", version="approved", limit=0, suite="core",
                   folds=[1,2,3,4,5], seeds=[17], variants=list(CORE))
        validate_plan(cfg)
        validate_plan(dict(cfg, seeds=[17,29,43]))
        for change in (dict(suite="standard"), dict(seeds=[29]), dict(folds=[1]),
                       dict(limit=1), dict(variants=list(CORE[:-1]))):
            with self.assertRaises(ValueError):
                validate_plan({**cfg, **change})
        y = np.tile(np.arange(3),3)[:,None].repeat(4,axis=1)
        rows = paired(y, {v:np.eye(3)[y] for v in CORE}, np.arange(9)//3, 20)
        self.assertEqual(len(rows),12)
        self.assertEqual({(a,b) for a,b,*_ in rows}, {
            ("full","defects"), ("defects","history"), ("history","persistence")})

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
            meta["training_fruits"] = list(allowed)
            meta["training_keys_sha256"] = key_digest(development_keys(
                [(root/n, pin) for n, pin in pins.items()], None, 10))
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

    def test_refit_requires_explicit_joint_layout(self):
        from src.forecast.d3 import check_refit_cache
        from src.forecast.d2_a2 import A2Fold
        from src.forecast.d2_data import load_frame
        from src.forecast.protocol import history_keys
        groups, rows, _, keys = load_protocol()
        # Tree from the last fold must remain usable in full refits.
        tr = [next(r for r in rows if r["tree"] in groups[-1])]
        target = [dict(fruit_id=keys[0]["fruit_id"],origin="week_10",
                       history=["week_08","week_09","week_10"])]
        meta = dict(refit_approved=True,final_variant="full",layout="a2",refit_layout="joint_npz")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fold in (-1,0,False,6):
                with self.assertRaises(ValueError):
                    A2Fold(root, fold, "")
            with self.assertRaisesRegex(ValueError,"Missing or redirected"):
                check_refit_cache(root,meta,tr,target)
            for row in tr+target:
                folder = root/"fold_0"/row["origin"]
                folder.mkdir(parents=True,exist_ok=True)
                for fid,w in history_keys(row):
                    path = folder/f"{fid}__{w}.npz"
                    xy = np.array([[0,0,5,6]])
                    frame = dict(held_fold=0,origin=row["origin"],fruit_id=fid,week=w,version="test",
                                 support_max_week=1,normal_max_week=1,patch=np.ones((1,1024)),
                                 xy=xy,residual_xy=xy,keep=[True],residual=[[0.5]])
                    np.savez(path,**frame)
                    loaded = load_frame(root,0,row["origin"],fid,w,True,"test")
                    self.assertEqual(loaded[0,1024],0.5)
            with self.assertRaisesRegex(ValueError,"refit audit"):
                check_refit_cache(root,meta,tr,target)
            frames = {p.relative_to(root).as_posix():dict(
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                role="inference" if p.parent.name=="week_10" else "train")
                for p in root.glob("fold_0/*/*.npz")}
            audit = root/"refit_audit.json"
            def write_audit(records):
                audit.write_bytes(json.dumps(dict(frames=records)).encode())
                meta["refit_audit_sha256"] = hashlib.sha256(audit.read_bytes()).hexdigest()
            name = path.relative_to(root).as_posix()
            write_audit({k:v for k,v in frames.items() if k != name})
            with self.assertRaisesRegex(ValueError,"coverage"):
                check_refit_cache(root,meta,tr,target)
            write_audit({**frames,name:dict(frames[name],role="train")})
            with self.assertRaisesRegex(ValueError,"role"):
                check_refit_cache(root,meta,tr,target)
            write_audit(frames)
            pins = check_refit_cache(root,meta,tr,target)
            load_frame(root,0,row["origin"],fid,w,True,"test",frame_pins=pins)
            with self.assertRaisesRegex(ValueError, "identity"):
                load_frame(root,0,row["origin"],fid,w,True,"wrong",frame_pins=pins)
            audit.write_bytes(audit.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError,"Digest"):
                check_refit_cache(root,meta,tr,target)
            write_audit(frames)
            # Same identifiers and shapes, different contents after preflight.
            np.savez(path,**dict(frame,patch=np.zeros((1,1024))))
            with self.assertRaisesRegex(ValueError,"Digest"):
                check_refit_cache(root,meta,tr,target)
            with self.assertRaisesRegex(ValueError,"Digest"):
                load_frame(root,0,row["origin"],fid,w,True,"test",frame_pins=pins)
            for layout in (None,"a2","legacy"):
                with self.assertRaises(ValueError):
                    check_refit_cache(root,dict(meta,refit_layout=layout),tr,target)
            with self.assertRaises(ValueError):
                check_refit_cache(root,meta,tr,tr)
            for bad in (False,5):
                np.savez(path,**dict(frame,held_fold=bad))
                with self.assertRaises(ValueError):
                    load_frame(root,0,row["origin"],fid,w,True,"test")
            (root/"fold_0/index.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"A2 indices"):
                check_refit_cache(root,meta,tr,target)

    def test_refit_integer_metadata(self):
        from src.forecast.d2_data import load_frame

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"fold_0/week_10/1_1__week_08.npz"
            path.parent.mkdir(parents=True)
            xy = np.array([[0, 0, 10, 20]])
            frame = dict(origin="week_10", fruit_id="1_1", week="week_08", version="test",
                         held_fold=np.uint8(0), support_max_week=np.int32(1),
                         normal_max_week=np.uint64(8), patch=np.ones((1, 1024)), keep=[True],
                         xy=xy, residual_xy=xy, residual=[[0.5]])

            def load(values):
                np.savez(path, **values)
                return load_frame(root, 0, "week_10", "1_1", "week_08", True, "test")

            self.assertEqual(load(frame).shape, (1, 1025))
            for key in ("held_fold", "support_max_week", "normal_max_week"):
                n = int(frame[key])
                for bad in (key != "held_fold", float(n), 1.5, [n], [[n]], str(n), None):
                    with self.subTest(key=key, bad=bad):
                        changed = frame.copy()
                        if bad is None:
                            del changed[key]
                        else:
                            changed[key] = bad
                        with self.assertRaisesRegex(ValueError, key):
                            load(changed)
            for key in ("support_max_week", "normal_max_week"):
                for bad in (0, 9):
                    with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                        load({**frame, key: bad})
