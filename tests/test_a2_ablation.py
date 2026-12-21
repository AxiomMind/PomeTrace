import json
import unittest

from src.vision.a2_archive_plan import COUNTS, capacity

try:
    import torch
except ModuleNotFoundError:
    torch = None
if torch is not None:
    from src.vision.a2_ablation import AblationHead, FLAGS


class Storage(unittest.TestCase):
    def test_limits(self):
        limits = capacity(COUNTS)
        self.assertEqual([limits[k] for k in ("same_disk_gib", "work_gib", "archive_gib")],
                         [48, 22, 39])
        for bad in ({}, {**COUNTS, 1: 773}, {**COUNTS, 3: 909}):
            with self.assertRaises(ValueError):
                capacity(bad)


@unittest.skipIf(torch is None, "requires torch")
class Switches(unittest.TestCase):
    def setUp(self):
        self.x = torch.ones(2, 3, 1024)
        self.valid = torch.tensor([[True, True, False], [True, True, True]])
        self.xy = torch.tensor([[[0, 1, 8, 8], [1, 2, 12, 12], [4, 3, 14, 14]]]*2)
        self.args = (self.x, self.valid, self.xy)
        self.extra = dict(residual=torch.ones(2, 3, 1), residual_xy=self.xy.clone())

    def test_three_variants(self):
        for variant, (use_r, use_s) in FLAGS.items():
            model = AblationHead(variant).eval()
            with torch.no_grad():
                out = model(*self.args, **(self.extra if use_r else {}))
                loss, aux = model.losses(out, torch.tensor([1, 2]),
                                         torch.tensor([1, -1]) if use_s else None)
                fields = model.fields(out, threshold=0.5 if use_s else None)
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(len(fields), 2)
            self.assertEqual(model.residual is not None, use_r)
            self.assertEqual(model.scratch is not None, use_s)
            self.assertEqual(aux is not None, use_s)
            self.assertEqual(out["attention"][0, 2].item(), 0)
            if use_s:
                self.assertTrue(torch.isfinite(aux))
                self.assertTrue(all(type(r["scratch"]) is int for r in fields))
            else:
                self.assertEqual(json.dumps(fields).count("null"), 2)
                with self.assertRaises(ValueError):
                    model.losses(out, torch.tensor([1, 2]), torch.zeros(2, dtype=torch.long))

    def test_misaligned_or_unwanted(self):
        with self.assertRaises(ValueError):
            AblationHead("no_residual")(*self.args, **self.extra)
        model = AblationHead("no_scratch")
        with self.assertRaises(ValueError):
            model(*self.args)
        self.extra["residual_xy"][0, 0, 2] += 1
        with self.assertRaises(ValueError):
            model(*self.args, **self.extra)
        self.extra["residual_xy"] = self.xy
        self.extra["residual"][1, 2] = -1
        with self.assertRaises(ValueError):
            model(*self.args, **self.extra)
