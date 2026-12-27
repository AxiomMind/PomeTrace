"""Task-one inference has its own scope and cannot promote W10 records."""
import unittest

from src.vision.a2_cache import config_digest
from src.vision.a2_task1 import batches, WEIGHT_SHA256


class SameWeek(unittest.TestCase):
    def test_late_query_requires_dedicated_permission_and_causal_inputs(self):
        support = [dict(fruit_id="4_105", week="week_01")]
        proof = dict(fruit_id="7_900", week="week_14", role="task1", image_sha256="1"*64,
                     mask_sha256="2"*64, sha256="3"*64, revised=False,
                     support_sha256=config_digest(dict(refs=support)),
                     inputs={k: dict(verified=True, max_week=w, basis_sha256="c"*64)
                             for k, w in (("mask", 14), ("support", 1))})
        source = dict(proof, fold=1, cutoff=14, status="ready", synthetic=False, is_pilot=False,
                      support=support, delivery_allowed=True, training_allowed=False, scoring_allowed=False,
                      weights_sha256=WEIGHT_SHA256, quality_accepted=True, time_verified=True,
                      evidence=proof, evidence_sha256=config_digest(proof), path="week_14__7_900.npz",
                      config_sha256="4"*64)

        def validate(*items):
            return batches(items, {("week_14", "7_900")}, [[7, 3], [4, 9]])

        self.assertEqual(list(validate(source)), [(1, 14)])
        for change in (dict(role="eval"), dict(status="review"), dict(fold=2), dict(delivery_allowed=False),
                       dict(cutoff=10), dict(training_allowed=True), dict(evidence_sha256="1"*64)):
            with self.assertRaises(ValueError):
                validate(dict(source, **change))
        for key, week in (("3_901", "week_01"), ("4_105", "week_11")):
            refs = [dict(fruit_id=key, week=week)]
            altered = dict(proof, support_sha256=config_digest(dict(refs=refs)),
                           inputs=dict(proof["inputs"], support=dict(proof["inputs"]["support"],
                                                                     max_week=int(week[-2:]))))
            with self.assertRaises(ValueError):
                validate(dict(source, support=refs, evidence=altered, evidence_sha256=config_digest(altered)))
        with self.assertRaises(ValueError):
            validate(source, source)
        with self.assertRaises(ValueError):
            validate()
