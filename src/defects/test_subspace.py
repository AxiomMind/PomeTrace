"""只使用构造的图块与键，覆盖折、时间、标签、坐标和版本边界。"""
from copy import deepcopy
from dataclasses import replace
import importlib.util
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.defects.subspace import NormalFrame, Scope, fingerprint, fit_normal
from src.defects.bridge import (WEIGHT_SHA256, d2_frame, pack_history, selected_entries,
                                smoke, synthetic_space)


class TestNormal(unittest.TestCase):
    def setUp(self):
        keys = frozenset((fid, "week_02") for fid in ("1_1", "2_1", "4_1"))
        self.scope = Scope(1, 6, "test", frozenset([7, 3]), frozenset(["5_1"]), keys)
        rng = np.random.default_rng(17)
        self.rows = [NormalFrame(f, w, 1, 6, "test", rng.normal(size=(12+i, 24)), 0, 0, True, True)
                     for i, (f, w) in enumerate(sorted(keys))]

    def fit(self, rows=None, **kw):
        return fit_normal(self.rows if rows is None else rows, self.scope,
                          **dict(dict(query_fruits={"6_1"}, through=3, rank=4), **kw))

    def test_balanced_deterministic(self):
        a, b = self.fit(), self.fit(self.rows[::-1])
        self.assertEqual(a.audit, b.audit)
        self.assertEqual((a.audit["count"], a.audit["per_fruit"]), (36, 12))
        np.testing.assert_allclose(a.axes @ a.axes.T, np.eye(4), atol=1e-5)
        self.assertNotEqual(a.audit["selection_sha256"], self.fit(seed=29).audit["selection_sha256"])
        with TemporaryDirectory() as tmp:
            dst = Path(tmp) / "audit.json"
            a.save_audit(dst)
            self.assertEqual(json.loads(dst.read_text()), a.audit)
            with self.assertRaises(FileExistsError):
                a.save_audit(dst)

    def test_reject_bad_bank(self):
        for bad in (dict(fruit_id="3_9"), dict(fruit_id="5_1"), dict(fruit_id="1_2"),
                    dict(config="other"), dict(fold=4), dict(origin=7), dict(week="week_11"),
                    dict(stage=1), dict(stage=-1), dict(scratch=1), dict(scratch=-1),
                    dict(reviewed=False), dict(training_allowed=False), dict(stage=False),
                    dict(patches=np.zeros((12, 24))), dict(patches=np.full((12, 24), np.nan))):
            with self.subTest(keys=list(bad)), self.assertRaises(ValueError):
                self.fit([replace(self.rows[0], **bad)] + self.rows[1:])
        for frames in ([], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                self.fit(frames)
        for options in (dict(query_fruits={"1_1"}), dict(through=1), dict(rank=24), dict(per_fruit=0)):
            with self.assertRaises(ValueError):
                self.fit(**options)

    def test_temporal_and_target_exclusion_even_with_permissive_policy(self):
        for f, w in (("5_1", "week_02"), ("7_2", "week_02"), ("4_3", "week_07")):
            scope = replace(self.scope, permitted=frozenset([(f, w)]))
            with self.assertRaises(ValueError):
                scope.check(f, w)
        space = self.fit()
        kw = dict(week="week_03", fruit_id="6_1", fold=1, origin=6, config="test")
        for bad in (dict(week="week_01"), dict(week="week_07"), dict(fruit_id="1_1"),
                    dict(config="old"), dict(fold=5), dict(origin=4)):
            with self.assertRaises(ValueError):
                space.residual(self.rows[0].patches, **dict(kw, **bad))

    def test_projection_matches_direct_orthogonal_distance(self):
        space = self.fit()
        x = self.rows[1].patches
        y = space.residual(x, fruit_id="7_8", week="week_02", fold=1, origin=6, config="test")
        z = x / np.linalg.norm(x, axis=1, keepdims=True) - space.mean
        expected = np.linalg.norm(z @ (np.eye(24) - space.axes.T @ space.axes), axis=1)
        np.testing.assert_allclose(y[:, 0], expected, atol=1e-6)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch check")
    def test_matches_research_head(self):
        import torch
        from src.forecast.research_head import residual
        space = self.fit()
        x = self.rows[1].patches
        actual = space.residual(x, fruit_id="6_1", week="week_03", fold=1, origin=6, config="test")
        expected = residual(torch.from_numpy(x), (torch.from_numpy(space.mean), torch.from_numpy(space.axes)))
        np.testing.assert_allclose(actual, expected.numpy(), atol=1e-6)

    def test_normal_query_iterator(self):
        for queries in (iter([]), iter(["2_1"]), "2_1"):
            with self.assertRaises(ValueError):
                self.fit(query_fruits=queries)
        self.assertEqual(self.fit().audit, self.fit(query_fruits=iter(["6_1"])).audit)

    def test_constant_and_collinear_vectors(self):
        direction = self.rows[0].patches[0].astype(np.float32)
        for scale in (np.ones(12), np.arange(1, 13)):
            flat = replace(self.rows[0], patches=direction * scale[:, None])
            with self.assertRaisesRegex(ValueError, "有效变化"):
                self.fit([flat], rank=1)

    def test_d2_coordinates_and_padding(self):
        scope = replace(self.scope, permitted=frozenset([("8_7", "week_04"), ("8_7", "week_06")]))
        s = synthetic_space(scope, {"8_7"}, 17)
        keys = dict(fruit_id="8_7", week="week_06", scope=scope, space=s,
                    support_max_week=4, version="b2-interface-only")
        xy = np.array([[0, 3, 7, 7], [1, 3, 7, 7]], np.float32)
        x = np.ones((2, 1024), np.float32)
        last = d2_frame(x, xy, **keys)
        prev = d2_frame(x[:1], xy[:1], **dict(keys, week="week_04"))
        frames = {("8_7", "week_06"): last, ("8_7", "week_04"): prev}
        batch = pack_history(frames, ["8_7"], 6)
        np.testing.assert_array_equal(batch["history_valid"], [[True, False, True]])
        self.assertEqual(batch["residual"].shape, (1, 3, 2, 1))
        self.assertTrue((batch["residual"][~batch["valid"]] == 0).all())
        for coords in (xy[::-1], xy[:1], np.repeat(xy[:1], 2, axis=0)):
            with self.assertRaises(ValueError):
                d2_frame(x, coords, **keys)
        with self.assertRaises(ValueError):
            d2_frame(x, xy, **dict(keys, version="real"))
        for bad in (dict(fruit_id="5_1"), dict(fruit_id="8_8"), dict(evaluation_keys={("8_7", "week_06")})):
            with self.assertRaises(ValueError):
                d2_frame(x, xy, **dict(keys, **bad))
        for bad in (dict(normal_max_week=5), dict(support_max_week=5), dict(bank_sha256="other")):
            with self.assertRaises(ValueError):
                pack_history({**frames, ("8_7", "week_04"): dict(prev, **bad)}, ["8_7"], 6)
        last["residual_xy"] = xy[::-1]
        with self.assertRaises(ValueError):
            pack_history(frames, ["8_7"], 6)


class TestA2Cache(unittest.TestCase):
    """完全合成的 A1 计划、两份白名单和一个 A2 帧，不依赖机器上的真实协议。"""

    def write_json(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value))
        return str(path), sha256(path.read_bytes()).hexdigest()

    def policy(self, name, ids):
        return self.write_json(name, dict(version="B1-holdout-v1", groups=self.groups,
                                          allowed={f: ["week_03"] for f in ids}))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.groups = [[7, 3], [9, 4], [8, 2], [10, 1], [5, 6]]
        _, groups_sha = self.write_json("folds.json", self.groups)
        self.write_json("targets_11_14.jsonl", dict(fruit_id="1_8", week="week_11"))
        items = {}
        for t in range(1, 11):
            for i in range(1, 5):
                w = "week_04" if t == 2 else "week_03"
                items[f"{w}__{t}_{i}"] = dict(tree=t, role="support" if i == 1 else "evaluation",
                                               image_sha256="d"*64, mask_sha256="c"*64)
        folds = [{role: [k for k, item in items.items() if item["role"] == role and
                         (item["tree"] in held) == (role == "evaluation")]
                  for role in ("support", "evaluation")} for held in self.groups]
        self.plan = dict(items=items, folds=folds, seed=17, per_tree=3)
        plan, frozen_sha = self.write_json("a1.json", self.plan)
        self.pins = dict(a1_plan=plan, a1_plan_sha256=frozen_sha, frozen_sha256=frozen_sha)
        records = [dict(fruit_id=k.split("__")[1], week=k.split("__")[0], co_review=None)
                   for k in items]
        self.ids = ["3_7", "1_7", "1_6"]
        records.extend(dict(fruit_id=f, week="week_03", co_review="B" if f == "1_9" else None)
                       for f in self.ids + ["1_9"])
        (self.root / "labels_template.jsonl").write_text("\n".join(map(json.dumps, records)))
        self.policies = [self.policy("old", self.ids), self.policy("new", self.ids[:2])]
        self.config = dict(groups_sha256=groups_sha, frozen_sha256=frozen_sha, revision="visual-v2",
                           views=["full", "TL", "TR", "BL", "BR"], local_fraction=.6, image_size=512,
                           patch_size=16, feature_dim=1024, valid_min_fraction=.5)
        support = [dict(fruit_id=k.split("__")[1], week=k.split("__")[0])
                   for k in folds[0]["support"] if k.startswith("week_03")]
        self.row = dict(fruit_id="1_7", week="week_03", path="week_03__1_7.npz", role="train",
                        status="ready", is_pilot=False, support=support, sha256="0"*64)
        self.index = dict(schema=1, entries=[self.row, dict(fruit_id="1_6", week="week_03")],
                          weights_sha256=WEIGHT_SHA256, config=self.config,
                          config_sha256=fingerprint(self.config), fold=1, cutoff=3, groups_sha256=groups_sha)

    def scope(self, policies=None, **overrides):
        return Scope.from_files(self.root, self.policies if policies is None else policies, 1, 3,
                                fingerprint(self.config), **dict(self.pins, **overrides))

    def test_reject_float_a1_counts_even_with_matching_pins(self):
        for field in ("seed", "per_tree"):
            altered = dict(self.plan, **{field: float(self.plan[field])})
            path, pin = self.write_json("invalid", altered)
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.scope(a1_plan=path, a1_plan_sha256=pin, frozen_sha256=pin)

    def test_intersection_and_pins(self):
        scope = self.scope()
        self.assertEqual(scope.permitted, {("1_7", "week_03")})
        self.assertEqual(len(scope.support), 8)
        self.assertEqual(scope, self.scope(self.policies[::-1]))
        for fruit in ("1_1", "1_2", "1_8", "1_9", "8_99"):
            with self.subTest(fruit=fruit), self.assertRaises(ValueError):
                self.scope([self.policies[0], self.policy("bad", ["1_7", fruit])])
        # 两版如果仅在留出树上不同，仍应先区分版本再取本折交集。
        combined = self.scope([self.policies[1], self.policy("no-held", ["1_7"])])
        self.assertEqual(combined.permitted, scope.permitted)

    def test_transition_requires_exactly_original_and_candidate(self):
        old, new = self.policies
        third = self.policy("third", ["1_7"])
        for versions in ([], [old], [new], [old, new, third]):
            with self.subTest(versions=versions), self.assertRaisesRegex(ValueError, "两份"):
                self.scope(iter(versions))
        self.assertEqual(self.scope(iter([old, new])), self.scope([new, old]))

    def test_transition_rejects_copies_even_with_reordered_keys(self):
        old, new = self.policies
        copy = self.policy("copy", self.ids)
        reordered = self.policy("reordered", self.ids[::-1])
        self.assertEqual(old[1], copy[1])
        self.assertNotEqual(old[1], reordered[1])
        for versions in ([old, old], [new, new], [old, copy], [old, reordered]):
            with self.subTest(versions=versions), self.assertRaisesRegex(ValueError, "重复"):
                self.scope(versions)

    def test_transition_rejects_invalid_pin_or_entry(self):
        old, (path, pin) = self.policies
        for bad in (None, [], [path], [path, pin, 1], [None, pin], [path, "bad"], [path, "f"*64]):
            with self.subTest(entry=bad), self.assertRaises(ValueError):
                self.scope([old, bad])

    def test_both_policies_must_be_valid_before_intersection(self):
        old, new = self.policies
        original = json.loads(Path(old[0]).read_bytes())
        for data in (None, [], {}, dict(original, allowed={}), dict(original, version="old"),
                     dict(original, groups=self.groups[::-1]), dict(original, extra=True),
                     dict(original, allowed={"1_7": ["week_03"], "1_6": ["week_03", "week_03"]})):
            invalid = self.write_json("invalid", data)
            for entries in ([new, invalid], [invalid, new]):
                with self.subTest(data=data), self.assertRaises(ValueError):
                    self.scope(entries)

    def test_rejects_empty_intersection_and_only_held_tree(self):
        for keys in (["1_6"], ["3_7", "1_6"]):
            with self.subTest(keys=keys), self.assertRaisesRegex(ValueError, "无可用"):
                self.scope([self.policies[1], self.policy("other", keys)])

    def test_bank_audit_records_scope_without_exposing_query_ids(self):
        scope = self.scope()
        row = NormalFrame("1_7", "week_03", 1, 3, scope.config, np.eye(4), 0, 0, True, True)
        audit = fit_normal([row], scope, through=3, rank=1, query_fruits=["3_7"]).audit
        self.assertEqual(audit["policy_pins"], sorted(pin for _, pin in self.policies))
        self.assertEqual(audit["through"], 3)
        self.assertEqual(audit["query_fruits_sha256"], fingerprint(["3_7"]))
        self.assertEqual(audit["allowlist_sha256"], scope.allowlist_sha256)
        self.assertEqual(audit["frozen_sha256"], scope.frozen_sha256)
        self.assertEqual(audit["groups_sha256"], scope.groups_sha256)
        self.assertNotIn("3_7", json.dumps(audit))

    def test_strict_a1_and_legacy_scope(self):
        for options in (dict(a1_plan_sha256="e"*64), dict(frozen_sha256="a"*64)):
            with self.assertRaises(ValueError):
                self.scope(**options)
        plan = deepcopy(self.plan)
        plan["folds"][1]["support"].pop()
        path, pin = self.write_json("invalid", plan)
        with self.assertRaisesRegex(ValueError, "验收树"):
            self.scope(a1_plan=path, a1_plan_sha256=pin, frozen_sha256=pin)
        for item in self.plan["items"].values():
            del item["image_sha256"], item["mask_sha256"]
        path, pin = self.write_json("rebuilt", self.plan)
        with self.assertRaisesRegex(ValueError, "冻结"):
            self.scope(a1_plan=path, a1_plan_sha256=pin, frozen_sha256=pin)
        scope = self.scope(a1_plan=path, a1_plan_sha256=pin, reconstructed_for_smoke=True)
        self.assertEqual(selected_entries(self.index, scope), [self.row])
        with self.assertRaisesRegex(ValueError, "重建"):
            fit_normal([], scope, query_fruits=["1_7"], through=1)

    def test_index_excludes_before_loading(self):
        self.assertEqual(selected_entries(self.index, self.scope()), [self.row])
        for updates in (dict(path="../x.npz"), dict(is_pilot=True), dict(status="review"),
                        dict(sha256="bad"), dict(role="eval")):
            with self.assertRaises(ValueError):
                selected_entries(dict(self.index, entries=[dict(self.row, **updates)]), self.scope())

    def test_duplicate_missing_unapproved_and_future_support(self):
        refs = self.row["support"]
        for bad in ([*refs, refs[0]], refs[:-1], [refs[0]]*len(refs),
                    *[[dict(fruit_id=f, week=w), *refs[1:]] for f, w in
                      (("3_1", "week_03"), ("2_1", "week_04"), ("8_99", "week_03"),
                       ("1_9", "week_03"), ("1_7", "week_03"), ("1_2", "week_03"))]):
            with self.subTest(first=bad[0]), self.assertRaisesRegex(ValueError, "支持图"):
                selected_entries(dict(self.index, entries=[dict(self.row, support=bad)]), self.scope())

    def test_independently_pinned_versions(self):
        for change in (dict(groups_sha256="d"*64), dict(config_sha256="e"*64),
                       dict(weights_sha256="3"*64), dict(fold=True), dict(schema=2)):
            with self.assertRaises(ValueError):
                selected_entries(dict(self.index, **change), self.scope())
        for key in ("groups_sha256", "frozen_sha256", "allowlist_sha256"):
            # 即使同步更新外层配置摘要，仍要与独立的折、冻结清单和许可校验。
            config = dict(self.config, **{key: "e"*64})
            digest = fingerprint(config)
            with self.subTest(key=key), self.assertRaises(ValueError):
                selected_entries(dict(self.index, config=config, config_sha256=digest),
                                 replace(self.scope(), config=digest))

    @staticmethod
    def arrays(boxes):
        coords = np.empty((5, 1024, 2), np.float32)
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            for k in range(1024):
                y, x = divmod(k, 32)
                coords[i, k] = x0 + (x+.5)*(x1-x0)/32, y0 + (y+.5)*(y1-y0)/32
        mask = np.zeros((5, 1024), bool)
        mask[0, 0] = mask[1, 3] = True
        return dict(boxes=np.asarray(boxes, np.int32), coords=coords, valid=mask,
                    coverage=mask.astype(np.float32), image_hw=np.array([96, 128], np.int32),
                    global_cls=np.ones(1024, np.float16), patches=np.ones((5, 1024, 1024), np.float16))

    def run_smoke(self, boxes, change=None, weights=WEIGHT_SHA256):
        arrays = self.arrays(boxes)
        arrays.update(key="week_03__1_7", fold=1, cutoff=3,
                      weights_sha256=weights, config_sha256=fingerprint(self.config))
        if change:
            change(arrays)
        path = self.root / self.row["path"]
        np.savez_compressed(path, **arrays)
        self.row["sha256"] = sha256(path.read_bytes()).hexdigest()
        self.index["weights_sha256"] = weights
        _, pin = self.write_json("index.json", self.index)
        pins = dict(self.pins, config_sha256=fingerprint(self.config), index_sha256=pin,
                    policies=self.policies, permitted_keys_sha256=fingerprint([("1_7", "week_03")]))
        return smoke(self.root, self.root, pins, self.root / f"out-{pin}")

    def test_full_grid_before_mask_even_when_coordinates_move_with_boxes(self):
        # 全果 101 × 77，向上取整后四角 61 × 47。
        boxes = [(2, 4, 103, 81), (2, 4, 63, 51), (42, 4, 103, 51),
                 (2, 34, 63, 81), (42, 34, 103, 81)]
        self.assertEqual(self.run_smoke(boxes)["valid"], 2)
        with self.assertRaisesRegex(ValueError, "四角"):
            self.run_smoke([boxes[0], boxes[2], boxes[1], *boxes[3:]])
        with self.assertRaisesRegex(ValueError, "全网格"):
            self.run_smoke(boxes, lambda a: a["coords"].__setitem__((4, 999, 0), 0))
        with self.assertRaisesRegex(ValueError, "权重"):
            self.run_smoke(boxes, weights="b"*64)
        with self.assertRaisesRegex(ValueError, "帧版本"):
            self.run_smoke(boxes, lambda a: a.update(fold=True))
        with self.assertRaisesRegex(ValueError, "数值"):
            self.run_smoke(boxes, lambda a: a["patches"].__setitem__((3, 0, 0), np.nan))


if __name__ == "__main__":
    unittest.main()
