"""小批量流程的 CPU 接口检查，不需要权重或真实照片。"""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image

from src.vision.a2_extract import process


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (128, 96), "red")
        self.mask = np.zeros((96, 128), dtype=bool)
        cuda = SimpleNamespace(synchronize=lambda: None, reset_peak_memory_stats=lambda: None,
                               max_memory_allocated=lambda: 4*2**20)
        self.engine = SimpleNamespace(
            _torch=SimpleNamespace(cuda=cuda), predict=lambda refs, image: self.mask,
            last_stats={"seconds": .1, "peak_allocated_mib": 6})

    def test_empty_segmentation_kept_out_of_cache(self):
        _, _, arrays, stats = process(self.engine, self.image, [])
        self.assertIsNone(arrays)
        self.assertEqual(stats["reason"], "empty_segmentation")

    def test_invalid_patches_zeroed_and_background_replacement_checked(self):
        self.mask[2:90, 2:80] = True
        self.mask[30:55, 40:72] = False
        def encode(views):
            self.assertEqual([v.size for v in views], [(512, 512)]*5)
            return np.ones((5, 1024, 1024), dtype=np.float16), np.ones(1024, dtype=np.float16)
        self.engine.encode = encode
        with patch("src.vision.a2_extract.main_component", side_effect=lambda m: m):
            _, _, a, stats = process(self.engine, self.image, [])
        self.assertTrue(stats["background_invariant"])
        self.assertTrue((~a["valid"]).any())
        self.assertFalse(a["patches"][~a["valid"]].any())
        self.assertTrue(a["patches"][a["valid"]].all())
        self.assertEqual(stats["peak_mib"], 6)
        self.assertEqual(stats["encode_peak_mib"], 4)
        self.assertEqual(stats["valid_patches"], int(a["valid"].sum()))
