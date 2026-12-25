"""合成缓存验证无标签读取和前向检查。"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.vision.a2_bridge import check_forward, feature_reader

try:
    import torch
except ModuleNotFoundError:
    torch = None


class Bridge(unittest.TestCase):
    def setUp(self):
        entry = dict(fruit_id="1_2", week="week_02", role="train", is_pilot=False, status="ready")
        self.row = dict(entry, fold=1, cutoff=3)
        self.store = SimpleNamespace(fold=1, cutoff=3, entries=[
            dict(entry, fruit_id="1_1", status="review"),
            dict(entry, fruit_id="3_1", role="eval"), entry], load=Mock())

    def test_metadata_checked_before_loading(self):
        read = feature_reader(self.store)
        for changes in [dict(fold=True), dict(fold=2), dict(cutoff=2), dict(cutoff=3.0),
                        dict(is_pilot=0), dict(is_pilot=True), dict(role="eval"),
                        dict(fruit_id="1_1"), dict(week="week_01"), dict(key="other")]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                read(self.row | changes)
        for field in ("fold", "cutoff", "role", "fruit_id", "week", "is_pilot"):
            with self.assertRaises(ValueError):
                read({k: v for k, v in self.row.items() if k != field})
        self.store.load.assert_not_called()

    @unittest.skipIf(torch is None, "本机未安装 PyTorch")
    def test_grid_order_half_precision_and_forward_only(self):
        valid = np.zeros((5, 1024), bool)
        features = np.zeros((5, 1024, 1024), np.float16)
        for v, j in [(4, 3), (0, 100), (1, 10), (0, 1)]:
            valid[v, j] = True
            features[v, j, 0] = v * 100 + j
        self.store.load.return_value = dict(patches=features, valid=valid,
                                            global_cls=np.ones(1024, np.float16))
        sample = feature_reader(self.store)(self.row)
        self.store.load.assert_called_once_with("1_2", "week_02", role="train")
        self.assertEqual(sample["patches"].shape, (4, 1024))
        self.assertEqual(sample["patches"].dtype, torch.float16)
        self.assertEqual(sample["patches"][:, 0].tolist(), [1, 100, 110, 403])
        self.assertEqual(sample["view_id"].tolist(), [0, 0, 1, 4])
        self.assertEqual(sample["valid"].dtype, torch.bool)
        self.assertTrue(sample["valid"].all())
        self.assertEqual(sample["global_cls"].dtype, torch.float16)
        self.store.load.reset_mock()
        result = check_forward(self.store)
        self.store.load.assert_called_once_with("1_2", "week_02", role="train")
        self.assertEqual(result["batch_size"], 1)
        self.assertEqual(len(result["methods"]), 4)
        self.assertTrue(result["probabilities_valid"])
        self.assertNotIn("1_2", str(result))
        with patch("src.vision.a2_models.A2Model.forward",
                   return_value={"prob": torch.ones(1, 3)}), self.assertRaises(ValueError):
            check_forward(self.store)
