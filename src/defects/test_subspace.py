"""只使用构造的图块与键，覆盖折、时间、标签、坐标和版本边界。"""
from dataclasses import replace
import importlib.util
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.defects.subspace import NormalFrame, Scope, fingerprint, fit_normal
from src.defects.bridge import d2_frame, pack_history, selected_entries, synthetic_space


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

    def test_intersection_and_pins(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            groups = [[7, 3], [9, 4], [8, 2], [10, 1], [5, 6]]
            (folder / "folds.json").write_text(json.dumps(groups))
            (folder / "targets_11_14.jsonl").write_text('{"fruit_id":"1_8"}')
            def policy(path, ids):
                data = dict(version="B1-holdout-v1", groups=groups,
                            allowed={fid: ["week_02"] for fid in ids})
                path.write_text(json.dumps(data))
                return path, sha256(path.read_bytes()).hexdigest()
            ids = ["3_1", "1_7", "1_8", "1_9", "1_2"]
            (folder / "labels_template.jsonl").write_text("\n".join(
                json.dumps(dict(fruit_id=f, week="week_02", co_review="B" if f == "1_9" else None))
                for f in ids))
            with self.assertRaises(ValueError):
                Scope.from_files(folder, iter([]), 1, 3, "test")
            a = policy(folder / "a", ["3_1", "1_7", "1_2"])
            b = policy(folder / "b", ["3_1", "1_7"])
            self.assertEqual(Scope.from_files(folder, [a, b], 1, 3, "test").permitted, {("1_7", "week_02")})
            for file in ((a[0], "bad"), policy(folder / "c", ids[:3]),
                         policy(folder / "d", ["1_7", "1_9"])):
                with self.assertRaises(ValueError):
                    Scope.from_files(folder, [file], 1, 3, "test")

    def test_index_excludes_before_loading(self):
        row = dict(fruit_id="1_1", week="week_02", path="week_02__1_1.npz", role="train",
                   status="ready", is_pilot=False, support=[dict(fruit_id="4_7", week="week_01")])
        scope = replace(self.scope, config=fingerprint({}))
        index = dict(entries=[row, dict(fruit_id="4_5", week="week_02")],
                     config={}, fold=1, cutoff=6, config_sha256=scope.config)
        self.assertEqual(selected_entries(index, scope), [row])
        for updates in (dict(path="../x.npz"), dict(is_pilot=True), dict(status="review"),
                        dict(support=[dict(fruit_id="1_1", week="week_01")]),
                        dict(support=[dict(fruit_id="4_5", week="week_03")])):
            with self.assertRaises(ValueError):
                selected_entries(dict(index, entries=[dict(row, **updates)]), scope)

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


if __name__ == "__main__":
    unittest.main()
