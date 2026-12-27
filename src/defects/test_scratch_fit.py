"""Reject invalid training inputs before importing the optional torch runtime."""
import unittest

from src.defects.scratch_fit import fit_fold


class ScratchFitTests(unittest.TestCase):
    def test_reject_invalid_fit_scope_before_model_or_data_access(self):
        key = "1_1", "week_01"
        base = dict(fruit_id=key[0], week=key[1], stage=0, scratch=1, inner_role="development",
                    reviewed=True, training_allowed=True)
        grant = dict(fruit_id=key[0], week=key[1], model_fit_allowed=True, allowed_use="fit_history",
                     training_allowed=True, validation_allowed=False, approved=True, quality_accepted=True,
                     time_verified=True, history=True, residual_export_allowed=True)
        for end, change in ((4, {}), (3, {"inner_role": "validation_only"}),
                            (3, {"training_allowed": False}), (3, {"scratch": True})):
            with self.subTest(end=end, change=change), self.assertRaises(ValueError):
                fit_fold(self.fail, {key: end}, {key: dict(base, **change)}, self.fail,
                         approvals={key: grant}, variant="full", seed=29, lr=0.001, epochs=1)
        for change in (dict(allowed_use="normal_bank_only"), dict(model_fit_allowed=False),
                       dict(validation_allowed=True), dict(time_verified=1), dict(week="week_02")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit_fold(self.fail, {key: 3}, {key: base}, self.fail, approvals={key: dict(grant, **change)},
                         variant="full", seed=29, lr=0.001, epochs=1)
