"""合成像素验证五视图的裁剪、图块投影和果皮面积。"""
from importlib.util import find_spec
import unittest

import numpy as np
from PIL import Image

from src.vision.a2_views import main_component, make_views


class Views(unittest.TestCase):
    def test_rectangular_box_corners_and_patch_centres_in_original_pixels(self):
        image = Image.new("RGB", (105, 70))
        mask = np.zeros((70, 105), dtype=bool)
        mask[5:69, 7:103] = True
        colors = [(230, 0, 0), (0, 230, 0), (0, 0, 230), (230, 230, 0)]
        for color, box in zip(colors, [(7, 5, 55, 37), (55, 5, 103, 37),
                                       (7, 37, 55, 69), (55, 37, 103, 69)]):
            image.paste(color, box)
        images, boxes, coords, coverage = make_views(image, mask)
        self.assertEqual(len(images), 5)
        for view in images:
            self.assertEqual((view.size, view.mode), ((512, 512), "RGB"))
        self.assertEqual([v.getpixel((256, 256)) for v in images[1:]], colors)
        self.assertEqual(boxes.dtype, np.int32)
        np.testing.assert_array_equal(boxes, [[7, 5, 103, 69], [7, 5, 65, 44], [45, 5, 103, 44],
                                              [7, 30, 65, 69], [45, 30, 103, 69]])
        self.assertEqual((coords.shape, coords.dtype), ((5, 1024, 2), np.float32))
        np.testing.assert_array_equal(coords[0, [0, 1, 32, -1]], [
            [8.5, 6], [11.5, 6], [8.5, 8], [101.5, 68]])
        np.testing.assert_array_equal(coords[4, 0], [45.90625, 30.609375])
        self.assertEqual((coverage.shape, coverage.dtype), ((5, 1024), np.float32))
        np.testing.assert_array_equal(coverage, 1)

    def test_background_is_removed_before_resizing_and_half_patches_are_preserved(self):
        mask = np.ones((64, 64), dtype=bool)
        mask[:2, 0] = False
        mask[16:48, 16:48] = False
        image = Image.new("RGB", (64, 64), "red")
        other = image.copy()
        other.paste("blue", (0, 0, 64, 64), Image.fromarray(~mask))
        first, _, _, coverage = make_views(image, mask)
        second, _, _, _ = make_views(other, mask)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        self.assertEqual(first[0].getpixel((256, 256)), (124, 116, 104))
        self.assertEqual(other.getpixel((32, 32)), (0, 0, 255))
        self.assertEqual(coverage[0, 0], 0.5)
        self.assertEqual(coverage[0, 16 * 32 + 16], 0)
        self.assertEqual(coverage[0, -1], 1)

    def test_fractional_original_pixel_areas_at_patch_intersections(self):
        mask = np.ones((48, 48), dtype=bool)
        mask[1, 1] = False  # 四个 1.5×1.5 图块各缺少四分之一像素。
        _, _, _, coverage = make_views(Image.new("RGB", (48, 48)), mask)
        np.testing.assert_allclose(coverage[0, [0, 1, 32, 33]], 8 / 9)
        self.assertEqual(np.count_nonzero(coverage[0] != 1), 4)
        np.testing.assert_allclose(coverage.mean(axis=1, dtype=np.float64),
                                   [1 - 1 / 48**2, 1 - 1 / 29**2, 1, 1, 1])
        self.assertTrue(np.all((coverage >= 0) & (coverage <= 1)))

    def test_single_pixel_at_bottom_right_still_has_valid_views(self):
        mask = np.zeros((2, 3), dtype=bool)
        mask[-1, -1] = True
        _, boxes, _, coverage = make_views(Image.new("RGB", (3, 2)), mask)
        np.testing.assert_array_equal(boxes, [[2, 1, 3, 2]] * 5)
        np.testing.assert_array_equal(coverage, 1)

    def test_reject_invalid_or_empty_inputs(self):
        image = Image.new("RGB", (4, 3))
        mask = np.ones((3, 4), dtype=bool)
        for bad in [None, ~mask, mask[0], mask[..., None], mask.astype(np.uint8)]:
            with self.subTest(mask=type(bad)), self.assertRaises(ValueError):
                make_views(image, bad)
            with self.assertRaises(ValueError):
                main_component(bad)
        for bad_image in [image.convert("L"), image.convert("RGBA"), Image.new("RGB", (3, 4))]:
            with self.assertRaises(ValueError):
                make_views(bad_image, mask)


@unittest.skipUnless(find_spec("scipy"), "最大连通域需要 SciPy")
class MainComponent(unittest.TestCase):
    def test_eight_connected_largest_region_retains_holes(self):
        mask = np.zeros((6, 9), dtype=bool)
        mask[:3, :3] = True
        mask[1, 1] = False
        mask[3, 3] = True
        expected = mask.copy()
        mask[:4, 7:] = True
        result = main_component(mask)
        self.assertEqual(result.dtype, np.bool_)
        np.testing.assert_array_equal(result, expected)
        self.assertTrue(mask[0, 8])

    def test_equal_areas_choose_first_in_scan_order(self):
        mask = np.array([[0, 0, 1], [1, 0, 0]], dtype=bool)
        np.testing.assert_array_equal(main_component(mask), [[0, 0, 1], [0, 0, 0]])
