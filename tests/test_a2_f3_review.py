"""Synthetic, CPU-only checks for mixed F3 review evidence."""
from copy import deepcopy
from unittest import TestCase

from src.vision import a2_f3_review as gate


class ReviewTests(TestCase):
    def setUp(self):
        context = dict(groups_sha256="a"*64, frozen_sha256="b"*64, allowlist_sha256="c"*64)
        cfg = gate.config(context, "a"*40)
        updated = dict(cfg, commit="b"*40, component="confirmed_png_only", purpose="outer282_mask_delta",
                       seed=17, fold=3, cutoff=10, held=[8, 2], inner_trees=[], weights_sha256=gate.WEIGHT_SHA256,
                       dependencies_sha256="d"*64, job_sha256="e"*64, reuse_sha256="f"*64)
        self.versions = {gate.OLD: gate.config_digest(cfg), gate.NEW: gate.config_digest(updated)}
        self.source = dict(context, schema=1, fold=3, cutoff=10, training_allowed=False,
                           weights_sha256=gate.WEIGHT_SHA256, config=cfg, config_sha256=self.versions[gate.OLD])
        self.review = dict(self.source, status="review", publication_allowed=False, time_verified=False,
                           ready=0, inner_trees=[], source_config=deepcopy(cfg), config=updated,
                           source_config_sha256=self.versions[gate.OLD], config_sha256=self.versions[gate.NEW])

    def test_registry(self):
        self.assertEqual(gate.configurations(self.source, self.review, self.versions), self.versions)
        for diff in (dict(status="ready"), dict(time_verified=True), dict(ready=False),
                     dict(training_allowed=True), dict(inner_trees=[10])):
            with self.assertRaises(ValueError):
                gate.configurations(self.source, dict(self.review, **diff), self.versions)
        with self.assertRaises(ValueError):
            gate.configurations(self.source, self.review, {gate.OLD: self.versions[gate.OLD]})

    def test_semantic_drift_even_with_new_digest(self):
        for patch in (dict(views=["full"]), dict(background_rgb=[0, 0, 0]), dict(valid_min_fraction=.25),
                      dict(component="largest_8_connected"), dict(unknown_normalization=True)):
            cfg = dict(self.review["config"], **patch)
            pin = gate.config_digest(cfg)
            with self.assertRaises(ValueError):
                gate.configurations(self.source, dict(self.review, config=cfg, config_sha256=pin),
                                    {**self.versions, gate.NEW: pin})

    def fixture(self, changed):
        name = gate.NEW if changed else gate.OLD
        refs = [dict(fruit_id="4_3", week="week_01")]
        k = "week_02__1_2"
        original = dict(fruit_id="1_2", week="week_02", path=k+".npz", status="review", image_sha256="a"*64,
                        role="train", is_pilot=False, support=refs, sha256="b"*64, valid_patches=80)
        row = dict(original, key=k, fold=3, cutoff=10, weights_sha256=gate.WEIGHT_SHA256,
                   revision=changed, origin=name, time_verified=False, latest_input_week="week_02",
                   support_max_week="week_01", source_mask_sha256="c"*64, source_feature_sha256="b"*64,
                   sha256=("d" if changed else "b")*64, mask_sha256=("e" if changed else "c")*64,
                   source_config_sha256=self.versions[gate.OLD], config_sha256=self.versions[name])
        before = dict(key=k, valid_patches=80, feature_sha256=original["sha256"], mask_sha256="c"*64,
                      background_invariant=True)
        after = dict(before, feature_sha256=row["sha256"], mask_sha256=row["mask_sha256"], origin=name,
                     config_sha256=self.versions[name])
        return row, original, before, after, self.versions, refs

    def test_origins_and_support(self):
        for changed in (False, True):
            row, *rest = self.fixture(changed)
            self.assertEqual(gate.frame(row, *rest), row["origin"])
            for patch in (dict(support=[dict(fruit_id="4_3", week="week_03")]),
                          dict(config_sha256="e"*64), dict(revision=not changed), dict(role="eval"),
                          dict(source_mask_sha256="1"*64), dict(source_feature_sha256="2"*64)):
                with self.assertRaises(ValueError):
                    gate.frame(dict(row, **patch), *rest)

    def test_reencoding_must_change_both_even_with_matching_qc(self):
        for field, prior, qc in (("mask_sha256", "source_mask_sha256", "mask_sha256"),
                                 ("sha256", "source_feature_sha256", "feature_sha256")):
            row, original, before, after, versions, refs = self.fixture(True)
            after[qc] = row[field] = row[prior]
            with self.assertRaises(ValueError):
                gate.frame(row, original, before, after, versions, refs)
