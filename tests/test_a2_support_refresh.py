import json
import time
import unittest
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

from src.vision import a2_support_refresh as refresh
from src.vision.a2_inner_run import check_slot


class SupportRefresh(unittest.TestCase):
    def test_only_support_hashes_may_change(self):
        items, changes = {}, []
        for i in range(10):
            key = f"week_01__{i+1}_1"
            image, old, new = (sha256(f"{i}/{j}".encode()).hexdigest() for j in range(3))
            items[key] = dict(role="support", image_sha256=image, mask_sha256=old)
            changes.append(dict(key=key, image_sha256=image, old_mask_sha256=old,
                                new_mask_sha256=new, human_basis="current_frame_only"))
        prior = json.dumps(dict(items=items)).encode()
        candidate = prior
        for row in changes:
            candidate = candidate.replace(row["old_mask_sha256"].encode(), row["new_mask_sha256"].encode())
        doc = dict(changes=changes, base_frozen_sha256=sha256(prior).hexdigest(),
                   candidate_frozen_sha256=sha256(candidate).hexdigest())
        refresh.check_replacement(candidate, doc)
        with self.assertRaises(ValueError):
            refresh.check_replacement(prior, doc)
        changed = candidate.replace(b"support", b"evaluation", 1)
        with self.assertRaises(ValueError):
            refresh.check_replacement(changed, dict(doc, candidate_frozen_sha256=sha256(changed).hexdigest()))

    def test_held_unused_and_normal_membership(self):
        ids = [[f"2_{i}", "week_01"] for i in range(1, 406)]
        keys = {w+"__"+f for f, w in ids}
        roster = dict(required=ids[:392], history=ids[:369], normal=ids[284:392],
                      held=ids[392:401], unused=ids[401:])
        self.assertEqual(len(refresh.selected_keys(roster, keys)), 392)
        for delta in (dict(held=ids[:9]), dict(normal=ids[285:393]), dict(unused=ids[400:])):
            with self.assertRaises(ValueError):
                refresh.selected_keys(dict(roster, **delta), keys)

    def test_time_order_and_validation_tree(self):
        keys = ["week_01__9_2", "week_01__4_3", "week_03__2_4"]
        frozen = dict(folds=[dict(support=keys, evaluation=[])],
                      items={k: dict(role="support", tree=t) for k, t in zip(keys, (9, 4, 2))})
        scope = SimpleNamespace(fold=1, permitted={("9_5", "week_02")}, support={("4_3", "week_01")})
        row = dict(role="inner_val", support=[keys[1]], image_sha256="1"*64)
        args = (scope, frozen, [7, 3], "9_5", "week_02")
        refresh.query(*args, row)
        for patch in (dict(role="inner_train"), dict(support=keys[:2]), dict(support=keys[1:])):
            with self.assertRaises(ValueError):
                refresh.query(*args, dict(row, **patch))

    def test_supplement_excludes_inner_and_future_and_separates_f3_prior(self):
        k, inner, later = "week_01__4_3", "week_05__10_4", "week_06__1_2"
        asset = dict(mask_sha256="a"*64, image_sha256="b"*64)
        frozen = dict(folds=[{}, {}, dict(support=[k, inner, later], evaluation=[])],
                      items={name: dict(asset, tree=t, role="support")
                             for name, t in ((k, 4), (inner, 10), (later, 1))})
        scope = SimpleNamespace(fold=3, cutoff=10, digest="c"*64, frozen_sha256="d"*64,
                                permitted={("10_2", "week_02")}, support={("4_3", "week_01")})
        row = dict(week="week_02", fruit_id="10_2", role="inner_val", image_sha256="e"*64,
                   support=[k], reason="needs_outer_subset")
        prop = dict(fold=3, cutoff=10, status="proposal_only", approved=False, issued=False,
                    extraction_allowed=False, held=[2, 8], inner_trees=[10], scope_sha256=scope.digest,
                    frozen_sha256=scope.frozen_sha256, frames_needed=1, candidates=[row],
                    support_assets={k: asset})
        with patch.dict(refresh.SUPPLEMENT, {3: (1, 1, 0, 1, 30)}):
            def build(**changes):
                return refresh.supplement_job(scope, frozen, [8, 2], dict(prop, **changes))
            self.assertEqual(build()["frames"][0]["support"], [k])
            for change in (dict(issued=True), dict(reuse_allowed=True), dict(support_assets={}),
                           dict(candidates=[row, row]), dict(candidates=[dict(row, role="inner_train")]),
                           dict(candidates=[dict(row, support=[k, later])]),
                           dict(candidates=[dict(row, week="week_05", fruit_id="4_3", support=[inner])])):
                with self.assertRaises(ValueError):
                    build(**change)

    def test_strict_new_grant_and_slot(self):
        request = dict(fold=4, frames=915, frozen_sha256="a"*64, training_allowed=False)
        grant = dict(request, schema="B-W10-support-refresh-grant-v1",
                     request_sha256=refresh.config_digest(request), issued=True, approved=True,
                     extraction_allowed=True, support_version_accepted=True)
        refresh.authorize(grant, request)
        for delta in (dict(fold=5), dict(frames=3), dict(frozen_sha256="0"*64),
                      dict(support_version_accepted=False), dict(training_allowed=True),
                      dict(schema="A2-extraction-v1")):
            with self.assertRaises(ValueError):
                refresh.authorize(dict(grant, **delta), request)
        slot = (time.time()+2200, 20*2**30, 20*2**30, 915)
        check_slot(*slot, 45)
        with self.assertRaises(ValueError):
            check_slot(*slot, 30)
