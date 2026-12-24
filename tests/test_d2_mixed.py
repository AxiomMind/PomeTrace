"""Offline F3 A2/B2 contract tests. Every asset is generated in a temporary directory."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.forecast.d2_a2 import A2Fold, ROOT
from src.forecast.d2_mixed import read_index


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


class MixedF3(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"masks").mkdir()
        (self.root/"b2/week_09").mkdir(parents=True)
        groups = sha((ROOT/"protocol/folds.json").read_bytes().replace(b"\r\n", b"\n"))
        weights = sha(b"synthetic weights")
        old = dict(groups_sha256=groups, support_policy="training_tree_other_fruit_through_query_week",
                   component="largest_8_connected", commit="a"*40, frozen_sha256=sha(b"frozen"),
                   allowlist_sha256=sha(b"policy"), dinov3_commit="d"*40, insid3_commit="e"*40,
                   views=["full","TL","TR","BL","BR"], coords="original_xy_patch_centres",
                   valid_min_fraction=.5, feature_dim=1024, image_size=512, patch_size=16,
                   cache_dtype="float16", encoder_autocast="bfloat16", segmentation_size=1024,
                   background_rgb=[124,116,104], local_fraction=.6, synthetic=True)
        new = dict(old, fold=3, cutoff=10, held=[8,2], inner_trees=[], weights_sha256=weights,
                   purpose="outer282_mask_delta", component="confirmed_png_only", commit="b"*40)
        self.old, self.new = sha(encode(old)), sha(encode(new))
        self.pins = dict(approved=False, configs=dict(original_bytes=self.old,
                         confirmed_mask_encoding=self.new))
        self.review = dict(schema=1, fold=3, cutoff=10, weights_sha256=weights, groups_sha256=groups,
                           source_config=old, source_config_sha256=self.old, source_index_sha256=sha(b"index"),
                           config=new, config_sha256=self.new, entries=[], inner_trees=[], status="review",
                           time_verified=False, ready=0, training_allowed=False, synthetic=True)
        self.residuals = {}
        for fid, changed in [("1_3", False), ("8_4", True)]:
            key = "week_08__" + fid
            mask = key.encode()
            (self.root/"masks"/(key+".png")).write_bytes(mask)
            origin = "confirmed_mask_encoding" if changed else "original_bytes"
            cfg = self.pins["configs"][origin]
            feature = self.write_feature(key, cfg)
            e = dict(key=key, path=key+".npz", sha256=feature, fold=3, cutoff=10,
                     fruit_id=fid, week="week_08", role="eval" if changed else "train",
                     image_sha256=sha(b"image"), mask_sha256=sha(mask), revision=changed,
                     source_feature_sha256=sha(b"prior") if changed else feature,
                     source_mask_sha256=sha(b"old mask") if changed else sha(mask),
                     config_sha256=cfg, source_config_sha256=self.old, weights_sha256=weights,
                     support=[dict(fruit_id="4_2",week="week_03")], latest_input_week="week_08",
                     support_max_week="week_03", origin=origin, status="review",
                     time_verified=False, is_pilot=False)
            self.review["entries"].append(e)
            name = "week_09/"+key+".npz"
            path = self.root/"b2"/name
            np.savez(path, fold=3, origin="week_09", key=key, a2_sha256=feature,
                     normal_max_week=7, view_id=[0], cell=[0], xy=[[2,3]], residual=[[.75]])
            self.residuals[name] = sha(path.read_bytes())
        self.index = copy.deepcopy(self.review)
        self.parent = dict(fold=3, cutoff=10, groups_sha256=groups, weights_sha256=weights,
                           config=copy.deepcopy(old), config_sha256=self.old,
                           entries=[dict(copy.deepcopy(e), sha256=e["source_feature_sha256"])
                                    for e in self.review["entries"]])
        self.index.update(status="ready", purpose="mixed_release_v1", quality_accepted=True,
                          time_verified=True, publication_allowed=True, ready=2)
        for row in self.index["entries"]:
            row.update(status="ready", quality_accepted=True, time_verified=True)

    def write_feature(self, key, cfg):
        path = self.root/(key+".npz")
        valid = np.zeros((5,1024), bool)
        valid[0,0] = True
        np.savez_compressed(path, key=key, fold=3, cutoff=10, weights_sha256=self.review["weights_sha256"],
                            config_sha256=cfg, valid=valid, coverage=valid.astype(float),
                            patches=np.ones((5,1024,1024), np.float16),
                            coords=np.broadcast_to([2,3],(5,1024,2)))
        return sha(path.read_bytes())

    def load(self, *, train=False, stale=False, registry=True):
        def write(name, obj):
            raw = encode(obj)
            (self.root/name).write_bytes(raw)
            return sha(raw)
        parent_pin = write("source.json", self.parent)
        self.review["source_index_sha256"] = self.index["source_index_sha256"] = parent_pin
        pin = write("index.json", self.index)
        self.pins["review_sha256"] = write("review.json",self.review)
        bp = write("b2/index.json",self.residuals)
        self.pins["b2_audit_sha256"] = write("b2/audit.json",dict(
            fold=3, synthetic=True, index_sha256=sha(b"other") if stale else pin, b2_sha256=bp))
        return A2Fold(self.root, 3, pin, b2_sha=bp, for_training=train,
                      mixed=self.pins if registry else None)

    def test_both_origins_join_residuals(self):
        source = self.load()
        for fid in ("1_3","8_4"):
            x = source.frame("week_09",fid,"week_08",True)
            self.assertEqual(x.shape, (1,1025))
            self.assertEqual(x[0,-1], .75)
        with self.assertRaises(ValueError):
            self.load(train=True)
        with self.assertRaises(ValueError):
            self.load(stale=True)
        with self.assertRaises(ValueError):
            self.load(registry=False)

    def test_bad_provenance_even_with_recomputed_index_pins(self):
        for change in [dict(origin="unknown"), dict(config_sha256=self.new), dict(fold=2),
                       dict(source_mask_sha256=sha(b"other")), dict(revision=True),
                       dict(role="eval"), dict(support=[dict(fruit_id="8_1",week="week_03")]),
                       dict(support=[dict(fruit_id="4_2",week="week_09")],support_max_week="week_09")]:
            with self.subTest(change=change):
                originals = [obj["entries"][0] for obj in (self.review,self.index)]
                for obj,row in zip((self.review,self.index),originals):
                    obj["entries"][0] = dict(row,**change)
                with self.assertRaises(ValueError):
                    self.load()
                for obj,row in zip((self.review,self.index),originals):
                    obj["entries"][0] = row

    def test_incompatible_preprocessing(self):
        cfg = self.review["source_config"]
        cfg["image_size"] = 256
        digest = sha(encode(cfg))
        self.index["source_config_sha256"] = self.review["source_config_sha256"] = digest
        self.parent.update(config=cfg,config_sha256=digest)
        self.pins["configs"]["original_bytes"] = digest
        with self.assertRaisesRegex(ValueError,"Incompatible encoder"):
            self.load()

    def test_original_index_and_support_isolation(self):
        self.parent["entries"][0]["sha256"] = sha(b"stale")
        with self.assertRaisesRegex(ValueError, "Original feature"):
            self.load()
        self.parent["entries"][0]["sha256"] = self.index["entries"][0]["sha256"]
        for fruit, week in (("1_3","week_03"), ("8_1","week_03"), ("4_2","week_09")):
            for obj in (self.parent, self.review, self.index):
                obj["entries"][0].update(support=[dict(fruit_id=fruit,week=week)],support_max_week=week)
            with self.assertRaisesRegex(ValueError, "support leaks"):
                self.load()

    def test_review_cannot_be_relabelled_by_changing_only_status(self):
        self.index = copy.deepcopy(self.review)
        self.index.update(status="ready", ready=2)
        for row in self.index["entries"]:
            row["status"] = "ready"
        with self.assertRaises(ValueError):
            self.load()

    def test_npz_internal_identity(self):
        digest = self.write_feature("week_08__1_3", self.new)
        for obj in (self.review,self.index):
            obj["entries"][0].update(sha256=digest,source_feature_sha256=digest)
        self.parent["entries"][0]["sha256"] = digest
        with self.assertRaisesRegex(ValueError,"identity"):
            self.load().frame("week_09","1_3","week_08",False)

    def test_mask_review_and_duplicate_keys(self):
        with self.assertRaises(ValueError):
            read_index(b'{"fold":3,"fold":3}')
        self.index["entries"][0]["time_verified"] = False
        with self.assertRaises(ValueError):
            self.load()
        self.index["entries"][0]["time_verified"] = True
        (self.root/"masks/week_08__1_3.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"Digest"):
            self.load()
