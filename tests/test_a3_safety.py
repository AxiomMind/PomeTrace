import unittest

from src.vision.a3_damage import exif_preview
from src.vision.a3_errors import authorized_rows, summarize


class A3Safety(unittest.TestCase):
    def test_missing_thumbnail(self):
        with self.assertRaises(ValueError):
            exif_preview(b"not a JPEG")

    def test_score_raw_prediction_only(self):
        key = dict(week="week_03", fruit_id="1_1")
        p = dict(key, method="m", seed=17, fold=4, cutoff=3, is_pilot=False, pred=0, review=1)
        y = dict(key, reviewed=True, scoring_allowed=True, time_verified=True, synthetic=False,
                 input_max_week=3, stage=1, scratch=True)

        def checked(row, label):
            return authorized_rows([row], [label], {("week_03", "1_1")}, "m", 17)

        result = summarize(checked(p, y))
        self.assertEqual(result["mixed_fn"]["errors"], 1)
        self.assertEqual(result["unknown_rule_selection"]["n"], 1)
        self.assertIsNone(result["tree_mean_macro_f1"]["value"])
        for change in (dict(fold=1), dict(cutoff=4), dict(synthetic=True), dict(role="train")):
            with self.assertRaises(ValueError):
                checked(dict(p, **change), y)
        for change in (dict(scoring_allowed=False), dict(input_max_week=4), dict(time_verified=False)):
            with self.assertRaises(ValueError):
                checked(p, dict(y, **change))
