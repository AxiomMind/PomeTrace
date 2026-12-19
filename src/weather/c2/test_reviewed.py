"""Public tests use synthetic panels and never load the group reader."""
import unittest
from unittest.mock import patch

from . import reviewed
from .test_c2 import fixture


class TestReviewed(unittest.TestCase):
    def setUp(self):
        self.weather = fixture()
        self.frame = self.weather.assign(stage=self.weather.week % 3)

    def test_complete_calendar(self):
        pairs = reviewed.validate_panel(self.weather, self.frame)
        self.assertEqual(len(pairs), 260)
        self.assertTrue((pairs.stage_lag == (pairs.week - 1) % 3).all())

    def test_stage_types(self):
        for stage in (True, 1.0, -1, 3, None, "1"):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                reviewed.validate_panel(self.weather, self.frame.assign(stage=stage))

    def test_no_modified_weather(self):
        for frame in (self.frame.iloc[::-1], self.frame.assign(temp=0),
                      self.frame.assign(extra=1), self.frame.iloc[1:]):
            with self.assertRaises(ValueError):
                reviewed.validate_panel(self.weather, frame)

    def test_no_mixed_labels(self):
        with self.assertRaises(ValueError):
            reviewed.validate_panel(self.frame, self.frame)

    def test_incomplete_panel(self):
        with self.assertRaises(ValueError):
            reviewed.validate_panel(self.weather.iloc[:-1], self.frame.iloc[:-1])

    def test_identity_and_calendar_types(self):
        for weather in (self.weather.assign(tree=self.weather.tree % 10 + 1),
                        self.weather.astype({"week": float}),
                        self.weather.astype({"tree": float})):
            with self.assertRaises(ValueError):
                reviewed.validate_panel(weather, weather.assign(stage=1))

    def test_conflicting_declarations(self):
        reviewed.check_manifest({"version": "v"}, "v")
        for key, value in (("other_samples", "allow"), ("isolation_checked", False),
                           ("isolation_checked", 1), ("model_selection_allowed", True),
                           ("scoring_allowed", True), ("tuning_allowed", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                reviewed.check_manifest({"version": "v", key: value}, "v")

    def test_no_simulation_in_reviewed_directory(self):
        from . import __main__ as runner
        for folder in ("c2-reviewed", "C2-REVIEWED.", "c2_interface"):
            with patch("sys.argv", ["c2", "--out", folder]), patch("sys.stderr"), \
                    patch.object(runner, "run") as run, self.assertRaises(SystemExit):
                runner.main()
            run.assert_not_called()

    def test_independent_parameters_required(self):
        with patch.object(reviewed, "pilot_weather") as weather:
            for version, digest in (("", "a"*64), ("v", None), ("v", "x"*64)):
                with self.assertRaises(ValueError):
                    reviewed.load_reviewed(version, digest)
            weather.assert_not_called()
