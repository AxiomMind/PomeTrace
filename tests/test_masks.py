"""原图大小的果皮掩膜与分割指标，测试仅使用合成像素。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from src.vision import masks


class MaskFiles(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "mask.png"
        self.array = np.array([[True, False, False], [False, True, False]])

    def test_save_writes_grayscale_without_overwriting(self):
        path = self.path.parent / "fold1" / "prediction.png"
        masks.save_mask(path, self.array)
        with Image.open(path) as image:
            self.assertEqual((image.format, image.mode, image.size), ("PNG", "L", (3, 2)))
            np.testing.assert_array_equal(np.asarray(image), [[255, 0, 0], [0, 255, 0]])
        with self.assertRaises(FileExistsError):
            masks.save_mask(path, ~self.array)
        loaded = masks.load_mask(path, (3, 2))
        self.assertEqual(loaded.dtype, np.bool_)
        np.testing.assert_array_equal(loaded, self.array)

    def test_non_boolean_or_non_image_arrays_are_rejected_before_writing(self):
        for bad in [self.array.astype(float), self.array.ravel(), self.array[:, :, None]]:
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                masks.save_mask(self.path, bad)
            self.assertFalse(self.path.exists())

    def test_must_match_original_width_and_height(self):
        Image.new("L", (3, 2), 255).save(self.path)
        with self.assertRaises(ValueError):
            masks.load_mask(self.path, (2, 3))

    def test_empty_masks_require_explicit_opt_in(self):
        masks.save_mask(self.path, np.zeros((2, 3), dtype=bool))
        with self.assertRaises(ValueError):
            masks.load_mask(self.path, (3, 2))
        self.assertFalse(masks.load_mask(self.path, (3, 2), allow_empty=True).any())

    def test_opaque_black_and_white_masks(self):
        for mode in ["1", "L", "LA", "RGB", "RGBA", "P"]:
            with self.subTest(mode=mode):
                Image.fromarray(self.array).convert(mode).save(self.path)
                np.testing.assert_array_equal(masks.load_mask(self.path, (3, 2)), self.array)

    def test_nonbinary_colored_transparent_or_disguised_images_are_rejected(self):
        for mode, pixel, options in [
            ("L", 1, {}), ("L", 254, {}), ("RGB", (255, 0, 0), {}),
            ("RGBA", (255, 255, 255, 120), {}), ("L", 255, {"transparency": 255}),
            ("L", 255, {"format": "BMP"}),
        ]:
            with self.subTest(mode=mode, pixel=pixel, options=options):
                Image.new(mode, (3, 2), pixel).save(self.path, **options)
                with self.assertRaises(ValueError):
                    masks.load_mask(self.path, (3, 2), allow_empty=True)


class MaskScores(unittest.TestCase):
    def setUp(self):
        self.truth = np.array([[True, True, False, False]])

    def test_partial_overlap_uses_foreground_union(self):
        prediction = np.array([[False, True, True, False]])
        self.assertEqual(masks.score_mask(self.truth, prediction),
                         {"iou": 1 / 3, "dice": 0.5, "miss": False})

    def test_miss_includes_wrong_location_and_no_detection(self):
        for prediction in [~self.truth, np.zeros_like(self.truth)]:
            self.assertEqual(masks.score_mask(self.truth, prediction),
                             {"iou": 0, "dice": 0, "miss": True})

    def test_no_empty_reference_or_silent_broadcasting(self):
        for bad in [np.zeros_like(self.truth), self.truth[:, :1], self.truth.astype(int)]:
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                masks.score_mask(bad, self.truth)


class MaskSummary(unittest.TestCase):
    def setUp(self):
        self.hit = {"iou": 1, "dice": 1, "miss": False, "tags": ["转色", "高光"]}
        self.miss = {"iou": 0, "dice": 0, "miss": True, "tags": ["转色"]}

    def test_per_image_mean_keeps_misses_and_overlapping_tags(self):
        rows = [dict(self.hit, seconds=2, peak_allocated_mib=120, private_key="hidden"),
                dict(self.miss, seconds=1, peak_allocated_mib=80)]
        both = dict(n=2, iou=0.5, dice=0.5, misses=1, miss_rate=0.5,
                    mean_seconds=1.5, max_peak_allocated_mib=120)
        hit = dict(n=1, iou=1, dice=1, misses=0, miss_rate=0,
                   mean_seconds=2, max_peak_allocated_mib=120)
        self.assertEqual(masks.summarize(rows),
                         {"overall": both, "by_tag": {"转色": both, "高光": hit}})

    def test_no_benchmark_fields_when_unmeasured(self):
        result = masks.summarize([dict(self.miss, tags=[])])
        self.assertEqual(result, {"overall": dict(n=1, iou=0, dice=0, misses=1, miss_rate=1),
                                  "by_tag": {}})

    def test_incomplete_or_invalid_measurements_are_not_silently_dropped(self):
        timed = dict(self.hit, seconds=1, peak_allocated_mib=120)
        for rows in [[], [None], [timed, self.miss], [dict(self.hit, seconds=1)],
                     [dict(self.hit, peak_allocated_mib=100)], [dict(timed, seconds=-1)],
                     [dict(timed, peak_allocated_mib=float("inf"))], [dict(self.hit, dice=1.2)],
                     [dict(self.hit, iou=float("nan"))], [dict(self.hit, miss="false")],
                     [dict(self.hit, miss=True)], [dict(self.miss, dice=0.25)],
                     [dict(self.hit, tags="转色")], [dict(self.hit, tags=["高光", "高光"])]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                masks.summarize(rows)
