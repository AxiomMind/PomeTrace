"""在独立、无真实图像的缓存中核验 A2 到 B、D 的接口。"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.vision.a2_cache import FeatureStore, _FOLDS, config_digest
from src.vision.insid3_backend import WEIGHT_SHA256


class Cache(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = {"view": "全果", "size": 512}
        self.digest = hashlib.sha256('{"size":512,"view":"全果"}'.encode()).hexdigest()
        self.index = dict(schema=1, fold=1, cutoff=3, config=self.config,
                          groups_sha256=hashlib.sha256(_FOLDS.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                          weights_sha256=WEIGHT_SHA256, config_sha256=self.digest, entries=[])

    def test_training_permission_and_protocol(self):
        self.assertFalse(self.store().training_allowed)
        for flag in (False, 1, "true", True):
            self.index["training_allowed"] = flag
            pin = hashlib.sha256(json.dumps(self.index).encode()).hexdigest()
            store = self.store(index_sha256=pin)
            self.assertIs(store.training_allowed, flag is True)
            self.assertTrue(store.index_verified)
            self.assertEqual(store.groups, tuple(map(tuple, json.loads(_FOLDS.read_bytes()))))
        self.assertFalse(self.store().index_verified)

    def store(self, **kwargs):
        (self.root / "index.json").write_text(json.dumps(self.index), encoding="utf-8")
        settings = dict(fold=1, cutoff=3, config_sha256=self.digest)
        return FeatureStore(self.root, **(settings | kwargs))

    def add(self, fruit="1_2", week="week_03", *, role="train", cells=((0, 1),),
            **overrides):
        key = f"{week}__{fruit}"
        path = self.root / (key + ".npz")
        # 原图高宽、五个裁剪框的宽高均不相等，便于发现 x/y 翻转。
        boxes = np.array([[4, 2, 164, 322], [4, 2, 100, 194], [68, 2, 164, 194],
                          [4, 130, 100, 322], [68, 130, 164, 322]], np.int32)
        coords = np.empty((5, 1024, 2), np.float32)
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            coords[i, :, 0] = x0 + (np.arange(1024) % 32 + .5) * (x1 - x0) / 32
            coords[i, :, 1] = y0 + (np.arange(1024) // 32 + .5) * (y1 - y0) / 32
        coverage = np.full((5, 1024), .4999, np.float32)
        patches = np.zeros((5, 1024, 1024), np.float16)
        for view, patch in cells:
            coverage[view, patch] = .5
            patches[view, patch, 0] = view * 100 + patch
        data = dict(key=key, fold=1, cutoff=3, weights_sha256=WEIGHT_SHA256,
                    config_sha256=self.digest, image_hw=np.array([330, 180], np.int32),
                    patches=patches, valid=coverage >= .5, boxes=boxes, coords=coords,
                    coverage=coverage, global_cls=np.ones(1024, np.float16))
        data.update(overrides)
        np.savez_compressed(path, **data)
        row = dict(fruit_id=fruit, week=week, role=role, is_pilot=False, status="ready",
                   support=[dict(fruit_id="2_5", week="week_01")], path=path.name,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        self.index["entries"].append(row)
        return row

    def test_b_loads_all_locations_and_checks_file_on_every_read(self):
        self.assertEqual(config_digest(self.config), self.digest)
        row = self.add("7_8", role="eval", cells=((0, 1), (4, 33)))
        store = self.store()
        self.assertEqual(list(store.entries), [row])
        item = store.load("7_8", "week_03", role="eval")
        self.assertEqual(item["patches"].shape, (5, 1024, 1024))
        self.assertEqual(item["valid"].sum(), 2)
        np.testing.assert_array_equal(item["coords"][4, 33], [72.5, 139])
        with self.assertRaises(ValueError):
            store.load("7_8", "week_03", role="train")
        with (self.root / row["path"]).open("ab") as f:
            f.write(b"tampered")
        with self.assertRaises(ValueError):
            store.load("7_8", "week_03", role="eval")

    def scope(self):
        from src.vision.a2_allowlist import DevelopmentScope
        self.config["frozen_sha256"] = "1"*64
        self.config["groups_sha256"] = self.index["groups_sha256"]
        self.digest = self.index["config_sha256"] = config_digest(self.config)
        return DevelopmentScope(fold=1, cutoff=3, groups_sha256=self.index["groups_sha256"],
                                frozen_sha256="1"*64, digest="2"*64,
                                permitted=frozenset({("1_2", "week_03")}),
                                support=frozenset({("2_5", "week_01")}))

    def test_scope_filters_before_io_and_preserves_missing_weeks(self):
        scope = self.scope()
        self.add()
        for row in [self.add("1_2", "week_02"), self.add("2_6")]:
            (self.root / row["path"]).unlink()
        store = self.store(scope=scope)
        self.assertEqual(len(store.entries), 1)
        for fid, week in [("2_6", 3), ("1_2", 2)]:
            with self.assertRaises(ValueError):
                store.load(fid, week, role="train")
        with self.assertRaises(ValueError):
            store.history(["2_6"], 3, role="train")
        history = store.history(["1_2"], 3, role="train")
        self.assertEqual(history["history_valid"].tolist(), [[False, False, True]])

    def test_scope_rejects_support_or_approval_drift(self):
        from dataclasses import replace
        scope = self.scope()
        self.add()
        for changes in [dict(fold=2), dict(cutoff=4), dict(support=frozenset()),
                        dict(frozen_sha256="0"*64), dict(groups_sha256="0"*64),
                        dict(permitted=frozenset())]:
            with self.subTest(fields=list(changes)), self.assertRaises(ValueError):
                self.store(scope=replace(scope, **changes))
        self.config["allowlist_sha256"] = "3"*64
        self.digest = self.index["config_sha256"] = config_digest(self.config)
        with self.assertRaises(ValueError):
            self.store()
        with self.assertRaises(ValueError):
            self.store(scope=scope)

    def test_no_future_holdout_or_self_support(self):
        row = self.add(week="week_02")
        for fruit, week in [("3_4", "week_01"), ("1_2", "week_01"),
                            ("2_5", "week_03"), ("2_5", "week_00"),
                            ("1_0", "week_01"), ("1_02", "week_01")]:
            row["support"] = [dict(fruit_id=fruit, week=week)]
            with self.subTest(support=row["support"]), self.assertRaises(ValueError):
                self.store()
        for support in ([], [dict(fruit_id="2_5", week="week_01")] * 2):
            row["support"] = support
            with self.assertRaises(ValueError):
                self.store()

    def test_changed_tree_protocol_is_rejected(self):
        self.index["groups_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.store()

    def test_reject_noncanonical_ids_even_for_absent_frames(self):
        store = self.store()
        for fruit in ["1_0", "1_00", "1_01", "01_1", "0_1", "11_1", "1_-1", "1_1/.."]:
            with self.subTest(fruit=fruit), self.assertRaises(ValueError):
                store.history([fruit], 3, role="train")

    def test_ready_requires_global_foreground_for_a2_2(self):
        self.add(cells=((4, 33),))
        with self.assertRaises(ValueError):
            self.store().load("1_2", 3, role="train")

    def test_index_and_caller_must_match_protocol(self):
        row = self.add()
        for override in [dict(fold=2), dict(fold=True), dict(cutoff=2),
                         dict(config_sha256="0"*64)]:
            with self.subTest(settings=override), self.assertRaises(ValueError):
                self.store(**override)
        original = self.index.copy()
        for field, value in [("schema", 2), ("weights_sha256", "0"*64), ("config", {}),
                             ("entries", [row, row])]:
            self.index = original | {field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.store()
        for field, value in [("fruit_id", "11_1"), ("week", "week_04"), ("is_pilot", 1),
                             ("role", "eval"), ("path", "../" + row["path"]),
                             ("status", "unknown"), ("sha256", "")]:
            self.index = original | {"entries": [row | {field: value}]}
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.store()

    def test_matching_file_digest_does_not_hide_content_errors(self):
        for field, value in [
                ("key", "week_03__9_5"), ("fold", 2), ("cutoff", np.array([3])),
                ("weights_sha256", "0"*64), ("config_sha256", "1"*64),
                ("image_hw", np.array([330, 150], np.int32)),
                ("patches", np.zeros((4, 1024, 1024), np.float16)),
                ("coords", np.zeros((5, 1024, 2), np.float32)),
                ("global_cls", np.full(1024, np.nan, np.float16)),
                ("global_cls", np.ones(1024, np.float32)),
                ("valid", np.ones((5, 1024), bool)),
                ("coverage", np.full((5, 1024), -0.1, np.float32))]:
            self.index["entries"].clear()
            self.add(**{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.store().load("1_2", "week_03", role="train")

    def test_d_history_packs_views_and_raster_without_shifting_gaps(self):
        self.add(week="week_01", cells=((0, 23),))
        self.add(cells=((4, 34), (0, 32), (0, 5), (1, 2)))
        self.add("1_3", cells=((0, 15),))
        self.index["entries"].append(dict(fruit_id="1_3", week="week_02", role="train",
                                          is_pilot=True, support=[], status="review"))
        store = self.store()
        with self.assertRaises(ValueError):
            store.load("1_3", "week_02", role="train")
        with self.assertRaises(ValueError):
            store.history(["1_2"], 2, role="train")
        with self.assertRaises(ValueError):
            store.history(["7_7"], 3, role="train")
        out = store.history(["1_3", "1_2"], "week_03", role="train")
        self.assertEqual(out["patches"].shape, (2, 3, 4, 1024))
        self.assertEqual(out["coords"].shape, (2, 3, 4, 2))
        np.testing.assert_array_equal(out["history_valid"], [[0, 0, 1], [1, 0, 1]])
        np.testing.assert_array_equal(out["valid"].sum(-1), [[0, 0, 1], [1, 0, 4]])
        np.testing.assert_array_equal(out["patches"][1, 2, :, 0], [5, 32, 102, 434])
        np.testing.assert_array_equal(out["view_id"][1, 2], [0, 0, 1, 4])
        np.testing.assert_array_equal(out["coords"][1, 2, 3], [75.5, 139])
        np.testing.assert_array_equal(out["patches"][~out["valid"]], 0)
        np.testing.assert_array_equal(out["view_id"][~out["valid"]], -1)
