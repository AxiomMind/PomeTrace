import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from src.vision.a2_fold import cache_rows, budget, check_approval, FRAME, RESERVE
from src.vision.a2_labels import prepare, fit_reviewed
from src.vision.plan import sha256


class Next(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.label_context = dict(fold=1, cutoff=3, purpose="supervised_training", role="train",
                                  version="train-test", source_sha256="c"*64,
                                  scoring_allowed=False, scope_sha256="a"*64)
        self.keys = [("1_91", "week_03"), ("2_92", "week_03")]
        self.scope = SimpleNamespace(permitted=set(self.keys), digest="a"*64, fold=1, cutoff=3)
        self.rows = [dict(fruit_id=f, week=w, role="train", status="ready", is_pilot=False, training_allowed=True)
                     for f, w in self.keys]

    def run_cache(self, writer):
        return cache_rows(self.root, self.scope, "c"*64, self.rows, writer, reserve=10)

    def test_resume_verifies_bytes(self):
        calls = []
        def writer(row, file):
            calls.append(row["fruit_id"])
            file.write(b"data")
            if len(calls) == 2:
                raise RuntimeError
            return {"status": "review"}
        with self.assertRaises(RuntimeError):
            self.run_cache(writer)
        self.assertEqual(len(list(self.root.glob("*.npz"))), 1)
        self.run_cache(writer)
        self.run_cache(writer)
        self.assertEqual(len(calls), 3)
        next(self.root.glob("*.npz")).write_bytes(b"broken")
        with self.assertRaises(ValueError):
            self.run_cache(writer)

    def test_space_and_scope_before_writes(self):
        with patch("src.vision.a2_fold.shutil.disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaises(OSError):
                self.run_cache(None)
        self.scope.permitted.clear()
        with self.assertRaises(ValueError):
            self.run_cache(None)

    def test_budget(self):
        plan = budget([5, 3, 4, 1, 2])
        self.assertEqual(plan["peak_bytes"], RESERVE + FRAME*5)
        self.assertEqual(plan["retained_bytes"], RESERVE + FRAME*15)
        with self.assertRaises(ValueError):
            budget([5, 0])

    def test_approval(self):
        path = self.root / "approval.json"
        for flag in (False, 1, True):
            path.write_text(json.dumps(dict(schema="A2-extraction-v1",
                scope_sha256=self.scope.digest, extraction_allowed=flag)))
            if flag is True:
                check_approval(path, sha256(path), self.scope)
            else:
                with self.assertRaises(ValueError):
                    check_approval(path, sha256(path), self.scope)
        with self.assertRaises(ValueError):
            check_approval(path, "0"*64, self.scope)
        self.scope.digest = "b"*64
        with self.assertRaises(ValueError):
            check_approval(path, sha256(path), self.scope)

    def test_resume_interrupted_rename(self):
        def write(row, file):
            file.write(b"data")
            return {}
        self.run_cache(write)
        target = next(self.root.glob("*.npz"))
        target.rename(target.with_suffix(".part"))
        self.run_cache(None)
        self.assertTrue(target.is_file())
        marker = target.with_suffix(".json")
        marker.write_text(json.dumps(dict(json.loads(marker.read_bytes()), role="eval")))
        with self.assertRaises(ValueError):
            self.run_cache(None)

    def test_labels(self):
        f = self.root / "labels.json"
        data = dict(**self.label_context, schema="b1-final-v1", source="final_adjudication", training_allowed=True,
                    rows=[dict(r, stage="初发期", scratch="无", source="final_adjudication",
                               review_status="retained", joint_fields=["stage"])
                          for r in self.rows])
        def check():
            f.write_text(json.dumps(data))
            return prepare(f, sha256(f), self.scope, self.rows)
        self.assertEqual([r["stage"] for r in check()], [1, 1])
        data["training_allowed"] = False
        with self.assertRaises(ValueError):
            check()
        data["training_allowed"] = True
        data["rows"][0]["stage"] = "待复核"
        self.assertEqual(check()[0]["stage"], -1)
        data["rows"].append(data["rows"][0])
        with self.assertRaises(ValueError):
            check()
        with self.assertRaises(ValueError):
            prepare(f, "0"*64, self.scope, self.rows)

    def test_adapter_separates_holdout_and_never_passes_truth(self):
        file = self.root / "labels.json"
        held = dict(self.rows[0], fruit_id="7_93", role="eval", training_allowed=False, evaluation_allowed=True, normal_bank_allowed=False)
        doc = dict(**self.label_context, schema="b1-final-v1", source="final_adjudication", training_allowed=True,
                   rows=[dict(self.rows[0], source="original_agreement", review_status="original_agreement", joint_fields=[], stage="健康期")])
        file.write_text(json.dumps(doc))
        store = SimpleNamespace(fold=1, cutoff=3, config={"groups_sha256": "x"}, entries=self.rows,
                                training_allowed=True, index_verified=True)
        self.scope.check_config = lambda *args: None
        groups = [[7, 3], [9, 4], [8, 2], [10, 1], [5, 6]]

        def probe(rows, groups, **kwargs):
            self.assertEqual([r["stage"] for r in rows], [0, -1, -1])
            for r in rows:
                self.assertNotIn("stage", kwargs["load_features"](r))

        store.groups = tuple(map(tuple, groups))
        approval = self.root / "eval.json"
        approval.write_text(json.dumps(dict(schema="a2-eval-v1", evaluation_allowed=True,
            fold=1, cutoff=3, scope_sha256=self.scope.digest, entries=[held])))
        pin = sha256(approval)

        def run(keys, digest=pin):
            fit_reviewed(file, sha256(file), self.scope, store, groups, evaluation_keys=keys,
                         evaluation_index=approval, evaluation_sha256=digest,
                         evaluation_entries=[held], read_evaluation=dict, method="A2-1", seed=17)

        with patch("src.vision.a2_labels.fit_fold", side_effect=probe) as fit, \
                patch("src.vision.a2_bridge.feature_reader", return_value=dict):
            with self.assertRaises(ValueError):
                run([])
            keys = [("7_93", "week_03")]
            for field in ("training_allowed", "index_verified"):
                for bad in (False, None, 1):
                    with patch.object(store, field, bad), self.assertRaises(ValueError):
                        run(keys)
            groups[0], groups[1] = groups[1], groups[0]
            with self.assertRaisesRegex(ValueError, "树折"):
                run(keys)
            groups[0], groups[1] = groups[1], groups[0]
            with self.assertRaises(ValueError):
                run(keys, "0"*64)
            with patch.dict(held, path="different.npz"), self.assertRaises(ValueError):
                run(keys)
            approved = json.loads(approval.read_bytes())
            for bad in (dict(evaluation_allowed=False), dict(scope_sha256="d"*64),
                        dict(fold=3), dict(cutoff=4)):
                approval.write_text(json.dumps(dict(approved, **bad)))
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    run(keys, sha256(approval))
            approval.write_text(json.dumps(approved))
            fit.assert_not_called()
            run([("7_93", "week_03")])
            fit.assert_called_once()

    def test_prepare_rejects_context_before_rewriting(self):
        path = self.root / "final.json"
        path.write_text(json.dumps(dict(**self.label_context, schema="b1-final-v1", training_allowed=True,
            source="final_adjudication", rows=[dict(self.rows[0], stage="健康期",
                                                    source="original_agreement", review_status="original_agreement", joint_fields=[])])))
        held = dict(self.rows[0], fruit_id="7_93", role="eval", training_allowed=False, evaluation_allowed=True, normal_bank_allowed=False)
        for bad in (dict(fold=2), dict(cutoff=10), dict(fold=True), dict(cutoff=3.0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                prepare(path, sha256(path), self.scope, self.rows+[dict(held, **bad)],
                        evaluation_keys=[("7_93", "week_03")])

    def test_image_week_redirect(self):
        from src.vision.a2_plan import _image
        row = dict(path="附件1/week_03/1/1_91.jpg", week="week_03", fruit_id="1_91")
        path = self.root / row["path"]
        self.assertEqual(_image(self.root, row), path.resolve())
        future = self.root / "附件1/week_10/1/1_91.jpg"
        future.parent.mkdir(parents=True)
        future.touch()
        path.parent.mkdir(parents=True)
        try:
            path.symlink_to(future)
        except OSError:
            with patch.object(Path, "resolve", autospec=True,
                              side_effect=lambda p: future if p == path else p), self.assertRaises(ValueError):
                _image(self.root, row)
        else:
            with self.assertRaises(ValueError):
                _image(self.root, row)

    def test_resume_rejects_version_change(self):
        def writer(row, file):
            file.write(b"ok")
            return {}
        self.run_cache(writer)
        self.scope.digest = "d"*64
        with self.assertRaises(ValueError):
            self.run_cache(writer)
