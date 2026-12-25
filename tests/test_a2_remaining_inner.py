"""Synthetic isolation checks. No project data, GPU or network."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src.vision import a2_remaining_inner as gate
from src.vision import a2_followup_run as run


class RemainingTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.row = dict(fruit_id="10_1", week="week_02", role="inner_val",
                        image_sha256="a"*64, support=["week_01__5_2"])
        self.scope = SimpleNamespace(permitted={("10_1", "week_02")}, digest="b"*64,
                                     groups_sha256="c"*64, frozen_sha256="d"*64)

    def test_pending_source_is_not_an_executable_request(self):
        req = dict(fold=3, approved=False, issued=False, extraction_allowed=False,
                   source_index_sha256="c"*64, outer_dependency_pending=False)
        grant = dict(req, approved=True, issued=True, extraction_allowed=True, outer_accepted=True,
                     execution_request_sha256=gate.config_digest(req), schema="B-H38-remaining-grant-v1")
        p = self.root/"grant.json"
        p.write_bytes(gate.canonical(grant))
        pair = p, gate.file_hash(p)
        gate.authorize(pair, req)
        for field in (dict(fold=5), dict(outer_dependency_pending=True), dict(source_index_sha256=None),
                      dict(source_index_sha256="e"*64), dict(reuse_allowed=True)):
            with self.assertRaises(ValueError):
                gate.authorize(pair, dict(req, **field))
        with self.assertRaises(ValueError):
            gate.authorize(None, req)

    def test_single_frame_inner_plan(self):
        keys = ["week_02__10_2", "week_01__5_2", "week_03__1_1"]
        frozen = dict(items={k: dict(tree=int(k.split("__")[1].split("_")[0]), role="support",
                                     image_sha256="e"*64, mask_sha256="f"*64) for k in keys},
                      folds=[{}, {}, dict(support=keys, evaluation=[])])
        f, w = self.row["fruit_id"], self.row["week"]
        assets = dict(fold=3, cutoff=10, frames=[self.row],
                      support_assets={keys[1]: dict(fruit_id="5_2", week="week_01",
                                                    image_sha256="e"*64, mask_sha256="f"*64)})
        info = dict(role="inner_val", affected=True, support=[keys[1]])
        plan = dict(fold=3, tree=10, scope=self.scope.digest, jobs=[[f, w, info]])

        def pin(v):
            return sha256(gate.canonical(v)).hexdigest()

        spec = dict(schema="B-H38-inner-W10-prepared-v1", fold=3, cutoff=10, held=[8, 2],
                    inner_trees=[10], approved=False, issued=False, extraction_allowed=False,
                    requires_fresh_features=True, requires_new_segmentation=True, output_status="review",
                    frames=1, scope_sha256=self.scope.digest, frozen_sha256=self.scope.frozen_sha256,
                    groups_sha256=self.scope.groups_sha256, weights_sha256=gate.WEIGHT_SHA256,
                    plan_id=pin(plan), images_sha256=pin([[f, w, "a"*64]]),
                    key_role_sha256=pin([[f, w, "inner_val"]]),
                    ordered_support_sha256=pin([[f, w, [["5_2", "week_01"]]]]))
        with patch.dict(gate.BATCHES, {3: (10, [8, 2], 1, 0, 1, 1, 1)}):
            job = gate.make_job(3, self.scope, frozen, assets, spec)
            self.assertEqual(job["jobs"], plan["jobs"])
            for changes in (dict(support=keys), dict(support=[keys[2]]), dict(role="inner_train"),
                            dict(image_sha256="c"*64), dict(week="week_10")):
                with self.assertRaises(ValueError):
                    gate.make_job(3, self.scope, frozen,
                                  dict(assets, frames=[dict(self.row, **changes)]), spec)

    def test_outer_role_and_index(self):
        cfg = {"fold": 3, "commit": "a"*40}
        rel = "local/runs/A2/folds/f3-w10-rev282-v2/"+cfg["commit"]+"/"+gate.config_digest(cfg)+"/review"
        folder = self.root/rel
        folder.mkdir(parents=True)
        ix = dict(fold=3, cutoff=10, training_allowed=False, weights_sha256=gate.WEIGHT_SHA256,
                  allowlist_sha256=self.scope.digest, groups_sha256=self.scope.groups_sha256,
                  frozen_sha256=self.scope.frozen_sha256, config_sha256=gate.config_digest(cfg), config=cfg)
        job = dict(fold=3, frames=[self.row])

        def read(row, relative=rel):
            path = folder/"candidates.json"
            path.write_bytes(gate.canonical(dict(ix, entries=[row])))
            return gate.outer_source(self.root, relative, gate.file_hash(path), self.scope, job)

        with patch.dict(gate.BATCHES, {3: (10, [8, 2], 1, 0, 1, 1, 1)}):
            row = dict(self.row, role="train", is_pilot=False, status="review")
            self.assertEqual(read(row)["fold"], 3)
            for bad in (rel.replace(cfg["commit"]+"/", ""), rel.replace("-rev282-v2", "")):
                with self.assertRaises(ValueError):
                    read(row, bad)
            for changes in (dict(role="eval"), dict(status="ready"), dict(image_sha256="f"*64)):
                with self.assertRaises(ValueError):
                    read(dict(row, **changes))
            with self.assertRaises(ValueError):
                read(row, rel.replace("f3-w10", "f5-w10"))

    def test_readback_never_routes_f3_inner_through_mask_delta(self):
        for fold, tree in [(3, 10), (5, 8)]:
            folder = self.root/str(fold)
            folder.mkdir()
            (folder/(gate.key(self.row)+".npz")).touch()
            docs = dict(job=dict(frames=[self.row]), config=dict(inner_trees=[tree]),
                        request=dict(fold=fold, execution_config_sha256="a"*64))
            with patch.object(run, "inspect_npz", side_effect=ValueError("probe")) as reader, \
                    patch.object(run, "inspect_frame") as delta:
                with self.assertRaisesRegex(ValueError, "probe"):
                    run.audit(folder, docs, {}, {})
                self.assertEqual(reader.call_args.args[1]["fold"], fold)
                delta.assert_not_called()
