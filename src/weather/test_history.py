"""仅用合成值验证历史边界、折隔离和缺测处理。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .history import WeatherHistory
from .week_probe import evaluate


def example(fruit, week, temp, rh=50):
    return dict(fruit_id=fruit, week=f"week_{week:02d}", temp=temp,
                rh=rh, precip_rate=0, solar_rad=300)


def window(fruit="1_1", end=3, fold=4):
    return dict(fruit_id=fruit, fold=fold, origin=f"week_{end:02d}",
                history=[f"week_{i:02d}" for i in range(end-2, end+1)])


class HistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "synthetic.jsonl"
        self.rows = [example("1_1", 1, 10), example("1_1", 2, 20, None),
                     example("1_1", 3, 30), example("1_1", 4, 40),
                     example("7_1", 1, 1000), example("1_1", 11, "ignored")]
        self.data = self.load()

    def load(self, cutoff=10):
        self.source.write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")
        return WeatherHistory(self.source, cutoff=cutoff)

    def test_missing_order_and_readonly(self):
        x, mask = self.data.batch([window(), window(end=4)])
        self.assertEqual(x.shape, (2, 3, 4))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_equal(x[0, 0], [10, 50, 0, 300])
        np.testing.assert_equal(mask, np.isnan(x))
        self.assertTrue(mask[0, 1, 1] and mask[1, 0, 1])
        self.assertEqual(mask.sum(), 2)
        x[:] = 0
        self.assertEqual(self.data.batch([window()])[0][0, 0, 0], 10)

    def test_reject_late_or_malformed(self):
        for row in [window(end=11), window(end=2), dict(window(), history=window(end=4)["history"]),
                    dict(window(), history=["week_02", "week_01", "week_03"])]:
            with self.assertRaises(ValueError):
                self.data.batch([row])
        with self.assertRaises(ValueError):
            self.load(11)
        with self.assertRaises(ValueError):
            self.load(3).batch([window(end=4)])

    def test_scaling_isolated_and_deduplicated(self):
        scale = self.data.fit([window(), window(end=4), window("7_1", fold=1)], held_fold=1)
        self.assertEqual(scale.n_keys, 4)
        np.testing.assert_equal(scale.mean, [25, 50, 0, 300])
        x, mask = self.data.batch([window()], scale=scale, held_fold=1)
        np.testing.assert_allclose(x[0, :, 0], np.array([-15, -5, 5])/np.std([10,20,30,40]))
        self.assertTrue(mask[0, 1, 1] and np.isnan(x[0, 1, 1]))
        self.assertEqual(x[0, 0, 2], 0)
        with self.assertRaises(ValueError):
            self.load(6).batch([window()], scale=scale, held_fold=1)

    def test_wrong_scale_for_test_fold(self):
        self.rows.extend(example("7_1", w, 1000) for w in range(2, 5))
        data = self.load(cutoff=4)
        train = [window(), window("7_1", fold=1)]
        test = [window("7_1", end=4, fold=1)]
        right = data.fit(train, held_fold=1)
        wrong = data.fit(train, held_fold=2)
        expected, _ = data.batch(test, scale=right, held_fold=1)
        np.testing.assert_equal(data.batch(test, scale=right)[0], expected)
        for batch in (test, [window()] + test):
            with self.assertRaisesRegex(ValueError, "标准化参数.*留出折"):
                data.batch(batch, scale=wrong)
        with self.assertRaisesRegex(ValueError, "窗口与留出折"):
            data.batch(test, scale=wrong, held_fold=2)

    def test_training_minibatch_requires_unambiguous_fold(self):
        scale = self.data.fit([window()], held_fold=1)
        with self.assertRaisesRegex(ValueError, "指定留出折"):
            self.data.batch([window()], scale=scale, held_fold=2)
        with self.assertRaisesRegex(ValueError, "显式传入 held_fold"):
            self.data.batch([window()], scale=scale)
        with self.assertRaisesRegex(ValueError, "窗口与留出折"):
            self.data.batch([window("7_1", fold=1)], scale=scale, held_fold=1)

    def test_full_training_split_infers_held_fold(self):
        train = [window()]
        for tree, fold in [(9, 2), (8, 3), (5, 5)]:
            fruit = f"{tree}_1"
            self.rows.extend(example(fruit, w, w) for w in range(1, 4))
            train.append(window(fruit, fold=fold))
        data = self.load()
        scale = data.fit(train, held_fold=1)
        expected, _ = data.batch(train, scale=scale, held_fold=1)
        np.testing.assert_equal(data.batch(iter(train), scale=scale)[0], expected)
        with self.assertRaisesRegex(ValueError, "标准化参数.*留出折"):
            data.batch(train, scale=data.fit(train, held_fold=2))

    def test_invalid_fold_and_tree_metadata(self):
        for invalid in (True, 1.0, 0, 6, "1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.data.fit([window()], held_fold=invalid)
        for row in (window(fold=2), window(fold=4.0), dict(window(), tree=7)):
            with self.assertRaises(ValueError):
                self.data.batch([row])
            with self.assertRaises(ValueError):
                self.data.fit([row], held_fold=1)

    def test_unknown_fruit_in_fit_and_batch(self):
        self.rows.append(example("1_99999", 11, 20))
        data = self.load()
        for fruit in ("1_99999", "7_99"):
            row = window(fruit, fold=4 if fruit.startswith("1_") else 1)
            with self.assertRaisesRegex(ValueError, f"未知果实编号 {fruit}"):
                data.batch([window(), row])
            with self.assertRaisesRegex(ValueError, f"未知果实编号 {fruit}"):
                data.fit([window(), row], held_fold=1)

    def test_bad_fruit_format(self):
        for fruit in ("01_1", "1_01", "1_0", "11_1", "1_1 ", "1_x", None, 1):
            with self.subTest(fruit=fruit), self.assertRaisesRegex(ValueError, "非法果实编号"):
                self.data.batch([window(fruit)])
        self.rows.append(example("01_1", 1, 20))
        with self.assertRaisesRegex(ValueError, "非法果实编号"):
            self.load()

    def test_missing_weather_key_in_fit_and_batch(self):
        incomplete = window("7_1", fold=1)
        with self.assertRaisesRegex(ValueError, "气象主键缺失.*7_1.*week_02"):
            self.data.batch([incomplete])
        with self.assertRaisesRegex(ValueError, "气象主键缺失.*7_1.*week_02"):
            self.data.fit([window(), incomplete], held_fold=2)

    def test_missing_key_in_scaled_batch(self):
        self.rows.extend(example("7_1", w, 1000) for w in (2, 4))
        data = self.load(cutoff=4)
        scale = data.fit([window()], held_fold=1)
        with self.assertRaisesRegex(ValueError, "气象主键缺失.*week_03"):
            data.batch([window("7_1", end=4, fold=1)], scale=scale, held_fold=1)

    def test_missing_primary_key_field(self):
        for field in ("fruit_id", "week"):
            row = self.rows[0].copy()
            del row[field]
            self.rows.append(row)
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.load()
            self.rows.pop()

    def test_bad_fit(self):
        for rows in [[], [window(fold=2)], [window(end=10)], [window("7_1", fold=1)]]:
            with self.assertRaises(ValueError):
                self.data.fit(rows, held_fold=1)

    def test_duplicate_key(self):
        self.rows.append(self.rows[0])
        with self.assertRaises(ValueError):
            self.load()

    def test_confusion_orientation(self):
        rows = [dict(fruit_id=k, week=w, weather={"temp": 12}) for k,w in
                [("1_1", "week_01"), ("1_2", "week_01"), ("2_1", "week_02")]]
        result = evaluate(rows, ["temp"])
        self.assertEqual(result["confusion"][0][1], 2)
        self.assertEqual(result["confusion"][1][0], 1)
        self.assertEqual(np.trace(result["confusion"]), result["correct"])
        # 气象完全相同但真实周次不同。完全匹配不能直接计为命中。
        overlap = result["training_vector_overlap"]
        self.assertEqual(overlap["exact"]["n"], 3)
        self.assertEqual(overlap["exact"]["correct"], 0)
        self.assertIsNone(overlap["non_exact"]["accuracy"])

    def test_overlap_excludes_held_tree_and_checks_every_column(self):
        rows = [dict(fruit_id=k, week="week_01", weather={"temp": 25, "rh": rh})
                for k, rh in [("1_1", 51), ("1_2", 51), ("1_3", 50), ("2_1", 50)]]
        for unique, n in [(False, 2), (True, 1)]:
            result = evaluate(rows, ["temp", "rh"], unique)
            groups = result["training_vector_overlap"]
            self.assertEqual(groups["exact"]["n"], 2)
            self.assertEqual(groups["non_exact"]["n"], n)
            self.assertEqual(groups["non_exact"]["correct"], n)
            self.assertAlmostEqual(sum(g["share"] for g in groups.values()), 1)

    def test_no_overlap(self):
        rows = [dict(fruit_id=k, week="week_01", weather={"temp": x})
                for k, x in [("1_1", 24), ("2_1", 24.000001)]]
        groups = evaluate(rows, ["temp"])["training_vector_overlap"]
        self.assertIsNone(groups["exact"]["accuracy"])
        self.assertEqual(groups["non_exact"]["n"], 2)
        self.assertEqual(groups["non_exact"]["accuracy"], 1.)


if __name__ == "__main__":
    unittest.main()
