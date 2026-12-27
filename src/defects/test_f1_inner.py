"""Metadata-only test of the two F1 development roles. No real frames or labels."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.defects.bridge import WEIGHT_SHA256
from src.defects.d2_residuals import REFRESH_POLICY, inspect_release
from src.defects.f1_inner import SUPPORT_POLICY
from src.defects.refit_fixture import _frames, _write
from src.defects.subspace import Scope, fingerprint


def example(root):
    groups, frozen = "1"*64, "2"*64
    policies = ("c"*64, "d"*64)
    allow = fingerprint([1, 10, groups, frozen, list(policies)])
    shared = dict(fold=1, cutoff=10, groups_sha256=groups, frozen_sha256=frozen,
                  allowlist_sha256=allow, inner_trees=[9], weights_sha256=WEIGHT_SHA256)
    base = dict(shared, held=[7, 3], support_policy=SUPPORT_POLICY, image_size=512, patch_size=16,
                views=["full", "TL", "TR", "BL", "BR"], feature_dim=1024, local_fraction=.6,
                valid_min_fraction=.5, component="largest_8_connected", coords="original_xy_patch_centres",
                purpose="inner_reextract_review_only")
    revised = dict(base, purpose="inner_mask_delta_review_only", mask_source="confirmed_export_for_delta",
                   parent_config_sha256=fingerprint(base), reuse_identity="preserve_original_npz_and_config")
    configs = dict(original_bytes=fingerprint(base), confirmed_mask_encoding=fingerprint(revised))
    source = dict(shared, config=base, config_sha256=fingerprint(base), entries=[], schema=1,
                  status="review", publication_allowed=False, training_allowed=False)
    review = dict(source, config=revised, config_sha256=fingerprint(revised), ready=0, entries=[],
                  schema="A-H38-inner-mixed-review-v1", source_config=base, source_config_sha256=fingerprint(base))
    release = dict(review, entries=[], ready=2, schema=1, status="ready", purpose="mixed_release_v1",
                   quality_accepted=True, time_verified=True, publication_allowed=True, training_allowed=True,
                   scoring_allowed=False, synthetic=False, version="release-test")
    (root / "masks").mkdir()
    w = "week_01"
    support = [dict(fruit_id="2_100", week=w)]
    for fid, val in (("1_101", False), ("9_101", True)):
        key = w + "__" + fid
        mask = key.encode()
        (root / "masks" / (key+".png")).write_bytes(mask)
        orig = dict(key=key, path=key+".npz", fruit_id=fid, week=w, fold=1, cutoff=10,
                    role="inner_val" if val else "inner_train", config_sha256=fingerprint(base),
                    image_sha256="a"*64, mask_sha256=sha256(mask).hexdigest() if val else "3"*64,
                    weights_sha256=WEIGHT_SHA256, status="review", is_pilot=False, support=support,
                    support_max_week=w, latest_input_week=w, revision=False, sha256="4"*64, valid_patches=10)
        source["entries"].append(orig)
        origin = "original_bytes" if val else "confirmed_mask_encoding"
        ref = dict(orig, origin=origin, revision=not val, human_reviewed=not val,
                   source_mask_sha256=orig["mask_sha256"], mask_sha256=sha256(mask).hexdigest(),
                   source_feature_sha256=orig["sha256"], sha256="4"*64 if val else "5"*64,
                   source_config_sha256=fingerprint(base), config_sha256=configs[origin])
        review["entries"].append(ref)
        row = dict(ref, status="ready", quality_accepted=True, time_verified=True,
                   training_allowed=not val, validation_allowed=val, evaluation_allowed=False,
                   scoring_allowed=False, normal_bank_allowed=not val)
        proof = {k: row[k] for k in ("fruit_id","week","role","sha256","image_sha256","mask_sha256")}
        inputs = {k:dict(verified=True, max_week=1, basis_sha256="6"*64) for k in ("mask","support")}
        if not val:
            row["revision_chain_sha256"] = "7"*64
            inputs["revision"] = dict(verified=True, max_week=1, basis_sha256="7"*64)
        proof.update(inputs=inputs, revised=not val, support_sha256=fingerprint(dict(refs=support)))
        release["entries"].append(dict(row, evidence=proof, evidence_sha256=fingerprint(proof)))
    review["source_index_sha256"] = release["source_index_sha256"] = _write(root/"source.json", source)
    pins = dict(review_sha256=_write(root/"review.json", review), configs=configs, approved=True)
    release["provenance"] = dict(train=dict(source_sha256=pins["review_sha256"], grant_sha256="8"*64,
                                            quality_sha256="9"*64, excluded=[], counts={}))
    scope = Scope(1, 10, fingerprint(revised), frozenset([7,3]), frozenset(),
                  frozenset((r["fruit_id"],w) for r in release["entries"]),
                  frozenset([("2_100",w),("9_100",w)]), groups, frozen, allow, policy_pins=policies)
    return release, dict(source=root, scope=scope, mixed=pins, inner_trees=[9])


class InnerSourceTests(unittest.TestCase):
    def test_refresh_needs_a_separate_release_and_the_original_support_order(self):
        from src.defects.test_d2_residuals import release_fixture
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            _, args = example(root)
            scope = args["scope"]
            cfg = dict(views=["full", "TL", "TR", "BL", "BR"], feature_dim=1024,
                       allowlist_sha256=scope.allowlist_sha256, groups_sha256=scope.groups_sha256,
                       frozen_sha256=scope.frozen_sha256, weights_sha256=WEIGHT_SHA256,
                       valid_min_fraction=.5, patch_size=16, image_size=512, local_fraction=.6,
                       purpose="support_refresh_review_only", support_policy=REFRESH_POLICY,
                       fold=1, cutoff=10, held=[7, 3], inner_trees=[9], seed=17,
                       job_sha256="a"*64, dependencies_sha256="b"*64, commit="c"*40)
            order = tuple((f, "week_01") for f in ("5_100", "9_100", "2_100"))
            scope = replace(scope, config=fingerprint(cfg), support=frozenset(order), support_order=order)
            refs = [dict(fruit_id=f, week=w) for f, w in order if f != "9_100"]
            rows = list(_frames(root, scope.config, refs,
                                [(f, w, "train") for f, w in sorted(scope.permitted)], fold=1))
            data = release_fixture(dict(schema=1, fold=1, cutoff=10, config=cfg, inner_trees=[9],
                                        config_sha256=scope.config, groups_sha256=scope.groups_sha256,
                                        weights_sha256=WEIGHT_SHA256, entries=rows, training_allowed=True,
                                        status="ready", quality_accepted=True, time_verified=True,
                                        publication_allowed=True), scope)
            for i, row in enumerate(rows):
                row.update(config_sha256=scope.config, quality_accepted=True, time_verified=True,
                           training_allowed=i == 0, validation_allowed=i == 1, normal_bank_allowed=i == 0)

            def read():
                return inspect_release(source=root, index_sha256=_write(root/"index.json", data),
                                       scope=scope, inner_trees=[9], read_arrays=True)

            self.assertEqual(read()["npz_verified"], 2)
            for obj, key, value in ((data, "status", "review"), (data, "publication_allowed", False),
                                    (rows[0], "time_verified", False), (rows[1], "normal_bank_allowed", True)):
                saved, obj[key] = obj[key], value
                with self.assertRaises(ValueError):
                    read()
                obj[key] = saved
            refs.reverse()
            for row in rows:
                row["evidence"]["support_sha256"] = fingerprint(dict(refs=refs))
                row["evidence_sha256"] = fingerprint(row["evidence"])
            with self.assertRaisesRegex(ValueError, "support order"):
                read()

    def test_d2_single_config_validation_is_not_fit_data(self):
        from src.defects.test_d2_residuals import release_fixture
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            _, args = example(root)
            scope = args["scope"]
            cfg = dict(views=["full", "TL", "TR", "BL", "BR"], feature_dim=1024,
                       allowlist_sha256=scope.allowlist_sha256, groups_sha256=scope.groups_sha256,
                       frozen_sha256=scope.frozen_sha256, valid_min_fraction=.5,
                       patch_size=16, image_size=512, local_fraction=.6,
                       support_policy="training_tree_other_fruit_through_query_week")
            scope = replace(scope, config=fingerprint(cfg))
            rows = list(_frames(root, scope.config, [dict(fruit_id="2_100", week="week_01")],
                                [(f,w,"train") for f,w in sorted(scope.permitted)], fold=1))
            data = release_fixture(dict(schema=1, fold=1, cutoff=10, config=cfg, inner_trees=[9],
                                        config_sha256=scope.config, groups_sha256=scope.groups_sha256,
                                        weights_sha256=WEIGHT_SHA256, entries=rows, training_allowed=True), scope)
            rows[1].update(training_allowed=False, validation_allowed=True, normal_bank_allowed=False)
            def read(inner=(9,)):
                return inspect_release(source=root, index_sha256=_write(root/"index.json", data),
                                       scope=scope, inner_trees=inner, read_arrays=True)
            result = read()
            self.assertEqual((result["train"], result["validation"], result["npz_verified"]), (1,1,2))
            with self.assertRaises(ValueError):
                read(())
            for name in ("training_allowed", "validation_allowed", "normal_bank_allowed"):
                rows[1][name] = not rows[1][name]
                with self.assertRaises(ValueError):
                    read()
                rows[1][name] = not rows[1][name]

            cfg.update(version="inner405-single-v1", purpose="inner_fixed_mask_review",
                       mask_source="frozen_final_png", fold=1, cutoff=10, held=[7, 3],
                       inner_trees=[9], support_policy=SUPPORT_POLICY)
            scope = replace(scope, config=fingerprint(cfg))
            data.update(config_sha256=scope.config, status="ready", quality_accepted=True,
                        publication_allowed=True, time_verified=True)
            rows = list(_frames(root, scope.config, rows[0]["support"],
                                [(f,w,"train") for f,w in sorted(scope.permitted)], fold=1))
            data["entries"] = rows
            release_fixture(data, scope)
            rows[1].update(training_allowed=False, validation_allowed=True, normal_bank_allowed=False)
            for i, row in enumerate(rows):
                row.update(config_sha256=scope.config, quality_accepted=True, time_verified=True,
                           validation_allowed=(i == 1))
            self.assertEqual(read()["npz_verified"], 2)
            for row in rows:
                for field in ("quality_accepted", "time_verified", "config_sha256", "validation_allowed"):
                    with self.subTest(fruit=row["fruit_id"], missing=field):
                        saved = row.pop(field)
                        with self.assertRaisesRegex(ValueError, "fixed-mask frame"):
                            read()
                        row[field] = saved
            rows[0]["quality_accepted"] = 1
            with self.assertRaisesRegex(ValueError, "fixed-mask frame"):
                read()
            rows[0]["quality_accepted"] = True
            for field in ("quality_accepted", "publication_allowed", "time_verified"):
                data[field] = False
                with self.assertRaises(ValueError):
                    read()
                data[field] = True
            cfg["mask_source"] = "unverified"
            scope = replace(scope, config=fingerprint(cfg))
            data["config_sha256"] = scope.config
            with self.assertRaisesRegex(ValueError, "fixed-mask"):
                read()

    def test_release_keeps_validation_out_of_fit_and_bank(self):
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            data, args = example(root)
            def inspect(**extra):
                return inspect_release(index_sha256=_write(root/"index.json",data), **dict(args,**extra))
            receipt = inspect()
            self.assertEqual((receipt["train"], receipt["validation"], receipt["revised"]), (1,1,1))
            for changes in (dict(inner_trees=[]), dict(mixed=None), dict(mixed=dict(args["mixed"], approved=False))):
                with self.assertRaises(ValueError):
                    inspect(**changes)
            row = data["entries"][1]
            for field in ("normal_bank_allowed","training_allowed","scoring_allowed","time_verified"):
                row[field] = not row[field]
                with self.assertRaises(ValueError):
                    inspect()
                row[field] = not row[field]
            row["config_sha256"] = data["config_sha256"]
            with self.assertRaises(ValueError):
                inspect()


class FollowupJobTests(unittest.TestCase):
    """The second job can have a different encoder revision and validation partition."""

    def test_two_inner_sources_and_conditional_outer_bytes(self):
        import json
        from src.defects.refresh import bind_refresh_jobs, INNER
        from src.defects.test_d2_residuals import release_fixture

        def raw(obj):
            return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()

        for fold, held in ((3, [8, 2]), (5, [5, 6])):
            with self.subTest(fold=fold), TemporaryDirectory() as folder:
                root = Path(folder).resolve()
                inner = INNER[fold-1]
                w = "week_01"
                support = (("3_100", w), (f"{inner}_100", "week_05"))
                keys = [("1_101", w), (f"{inner}_101", w)]
                policies = ("a"*64, "b"*64)
                scope = Scope(fold, 10, "", frozenset(held), frozenset(), frozenset(keys),
                              support=frozenset(support), support_order=support, policy_pins=policies,
                              groups_sha256="1"*64, frozen_sha256="2"*64,
                              allowlist_sha256=fingerprint([fold, 10, "1"*64, "2"*64, list(policies)]))
                rows, sources = [], []
                for pos, (fid, week) in enumerate(keys):
                    outer = fold == 5 and pos == 1
                    row = dict(fruit_id=fid, week=week, image_sha256="4"*64,
                               role="train" if outer else ("inner_val" if pos else "inner_train"),
                               support=["week_01__3_100"])
                    job = dict(fold=fold, cutoff=10, frames=[row])
                    cfg = dict(views=["full", "TL", "TR", "BL", "BR"], feature_dim=1024,
                               allowlist_sha256=scope.allowlist_sha256, groups_sha256=scope.groups_sha256,
                               frozen_sha256=scope.frozen_sha256, weights_sha256=WEIGHT_SHA256,
                               valid_min_fraction=.5, patch_size=16, image_size=512, local_fraction=.6,
                               purpose="support_refresh_review_only", support_policy=REFRESH_POLICY,
                               fold=fold, cutoff=10, held=held, inner_trees=[] if outer else [inner],
                               seed=17, job_sha256=fingerprint(job), dependencies_sha256="d"*64,
                               commit=str(pos)*40)
                    pin = fingerprint(cfg)
                    grant = dict(schema="B-W10-support-refresh-grant-v1", support_version_accepted=True,
                                 approved=True, issued=True, extraction_allowed=True, training_allowed=False,
                                 reuse_allowed=False, publication_allowed=False, inference_allowed=False,
                                 normal_bank_allowed=False, residual_export_allowed=False, scoring_allowed=False,
                                 cutoff=10, fold=fold, held=held, inner_trees=cfg["inner_trees"], frames=1,
                                 role="outer" if outer else "inner", actual_config_sha256=pin,
                                 actual_execution_revision=cfg["commit"], purpose=cfg["purpose"],
                                 output_status="review", job_sha256=fingerprint(job), dependencies_sha256="d"*64,
                                 frozen_sha256=scope.frozen_sha256, scope_sha256=scope.allowlist_sha256)
                    sources.append((raw(grant), fingerprint(grant), raw(cfg), raw(job)))
                    refs = [dict(fruit_id="3_100", week=w)]
                    rows.extend(_frames(root, pin, refs, [(fid, week, "train")], fold=fold))
                    rows[-1].update(config_sha256=pin, quality_accepted=True, time_verified=True)
                primary = json.loads(sources[0][2])
                scope = replace(scope, config=fingerprint(primary))
                with self.assertRaisesRegex(ValueError, "Missing refresh frames"):
                    bind_refresh_jobs(scope, sources[:1], keys)
                data = release_fixture(dict(schema=1, fold=fold, cutoff=10, config=primary,
                    inner_trees=[inner], config_sha256=scope.config, groups_sha256=scope.groups_sha256,
                    weights_sha256=WEIGHT_SHA256, entries=rows, training_allowed=True, status="ready",
                    quality_accepted=True, time_verified=True, publication_allowed=True), scope)
                for i, row in enumerate(rows):
                    row.update(training_allowed=not i, normal_bank_allowed=not i,
                               validation_allowed=bool(i), valid_patches=3)
                conditional = None
                if fold == 5:
                    doc = {"5":dict(fold=5, config_sha256=pin, index_sha256="e"*64,
                           publication_allowed=False, reuse_allowed=False,
                           conditional=[dict(key=w+"__"+keys[1][0], role="inner_val",
                                             mask_sha256=rows[1]["mask_sha256"], sha256=rows[1]["sha256"])])}
                    conditional = raw(doc), fingerprint(doc)
                bound = bind_refresh_jobs(scope, sources, keys, conditional=conditional)

                def read():
                    return inspect_release(source=root, index_sha256=_write(root/"index.json", data),
                                           scope=bound, inner_trees=[inner], read_arrays=True)

                if conditional:
                    with self.assertRaisesRegex(ValueError, "reuse approval"):
                        read()
                    rows[1]["reuse_allowed"] = True
                    with self.assertRaisesRegex(ValueError, "forbids outer reuse"):
                        read()
                    data["reuse_allowed"] = True
                data["validation_allowed"] = False
                with self.assertRaisesRegex(ValueError, "forbids validation"):
                    read()
                data["validation_allowed"] = True
                check = read()
                self.assertEqual((check["train"], check["validation"], check["npz_verified"]), (1, 1, 2))
                rows[1]["config_sha256"] = scope.config
                with self.assertRaisesRegex(ValueError, "bound refresh job"):
                    read()
