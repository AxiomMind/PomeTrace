"""合成历史标签和双头梯度检查。基础环境无需 PyTorch。"""
import importlib.util
import unittest

import numpy as np

from src.defects.auxiliary import auxiliary_targets


class AuxiliaryTests(unittest.TestCase):
    def setUp(self):
        self.inputs = dict(
            stage=[[0, 1, 2], [2, 1, 0]],
            scratch=[[1, 1, 0], [1, 0, 1]],
            observed=[[True, True, True], [False, True, True]],
            stage_reviewed=[[True, True, True], [True, False, True]],
            scratch_reviewed=[[True, True, True], [True, True, False]],
        )

    def test_independent_masks_and_coexisting_symptoms(self):
        t = auxiliary_targets(**self.inputs)
        np.testing.assert_array_equal(t.stage, [[0, 1, 2], [-1, -1, 0]])
        np.testing.assert_array_equal(t.scratch, [[1, 1, 0], [-1, 0, -1]])
        np.testing.assert_array_equal(t.hard_negative, [[1, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(t.mixed, [[0, 1, 0], [0, 0, 0]])

    def test_unknown_and_unreviewed_never_become_negative(self):
        self.inputs["stage"][0] = [-1, 1, 2]
        self.inputs["scratch"][0] = [1, -1, 1]
        t = auxiliary_targets(**self.inputs)
        np.testing.assert_array_equal(t.stage[0], [-1, 1, 2])
        np.testing.assert_array_equal(t.scratch[0], [1, -1, 1])
        self.assertFalse(t.hard_negative.any())
        self.assertTrue(t.mixed[0, 2])
        self.inputs["stage_reviewed"] = self.inputs["scratch_reviewed"] = np.zeros((2, 3), bool)
        t = auxiliary_targets(**self.inputs)
        self.assertTrue((t.stage == -1).all() and (t.scratch == -1).all())

    def test_masks_are_field_local_and_never_authorize(self):
        mask = [[True, False, False], [False, False, False]]
        for field in ("stage", "scratch", "stage_reviewed", "scratch_reviewed", "observed"):
            values = np.ma.array(self.inputs[field], mask=mask)
            if field == "stage":
                values = values.astype(np.uint8)
            with self.subTest(field=field):
                targets = auxiliary_targets(**dict(self.inputs, **{field: values}))
                self.assertFalse(targets.hard_negative[0, 0])
                self.assertEqual(targets.stage[0, 0], 0 if field.startswith("scratch") else -1)
                self.assertEqual(targets.scratch[0, 0], 1 if field.startswith("stage") else -1)
                self.assertTrue(targets.mixed[0, 1])

    def test_mixed_boolean_labels_cannot_be_promoted(self):
        for key in ("stage", "scratch"):
            for value in (False, True, np.bool_(False)):
                with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                    auxiliary_targets(**dict(self.inputs, **{key: [[value, 1, 0], [0, 1, 0]]}))

    def test_strict_shapes_types_and_ranges(self):
        for key, value in [
            ("stage", np.zeros((2, 1), int)), ("stage", np.full((2, 3), 3)),
            ("scratch", np.full((2, 3), 2)), ("scratch", np.full((2, 3), -2)),
            ("scratch", np.ones((2, 3), float)), ("stage", np.zeros((2, 3), bool)),
            ("observed", np.ones((2, 3), int)), ("observed", np.ones((2, 4), bool)),
            ("stage_reviewed", True), ("scratch_reviewed", np.ones((2, 3), int)),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                auxiliary_targets(**{**self.inputs, key: value})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch test")
    def test_existing_two_head_loss(self):
        import torch
        from src.forecast.research_head import ForecastHead, joint_loss

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            model = ForecastHead(1025).eval()
            patch = torch.randn(2, 3, 4, 1025)
        observed = torch.tensor(self.inputs["observed"])
        keep = observed.unsqueeze(-1).expand(-1, -1, 4)
        out = model(patch, keep, torch.zeros(2, 3, 4), observed)
        stage, scratch = out["stage_logits"], out["scratch_logits"]
        stage.retain_grad()
        scratch.retain_grad()
        # 屏蔽所有预测目标，单独验证历史两分支的监督方向。
        targets = auxiliary_targets(**self.inputs)
        loss = joint_loss(out, torch.full((2, 4), -1), observed=observed,
                          **targets.torch_kwargs(stage.device))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(stage.grad[0, 0, 0].item(), 0)
        self.assertLess(stage.grad[0, 1, 0].item(), 0)
        self.assertTrue((scratch.grad[0, :2] < 0).all())
        self.assertTrue((stage.grad[1, :2] == 0).all())
        self.assertTrue((scratch.grad[1, [0, 2]] == 0).all())
        self.assertGreater(scratch.grad[1, 1].item(), 0)
        self.assertGreater(stage.grad[1, 2, 0].item(), 0)
        for head in (model.scratch, model.visible):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.norm().item(), 0)
