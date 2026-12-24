"""Synthetic, temporary release fixtures. No private inputs or model calls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from src.vision.a2_allowlist import DevelopmentScope
from src.vision.a2_fold_release import publish, config, config_digest, digest, WEIGHT_SHA256
from src.vision.a2_labels import prepare


def save(path, value):
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return digest(raw)


def payload(cfg):
    xy = (np.indices((32, 32))[::-1].reshape(2, -1).T + .5) / 32
    boxes = np.array([[0, 0, 100, 100], [0, 0, 60, 60], [40, 0, 100, 60],
                      [0, 40, 60, 100], [40, 40, 100, 100]], np.int32)
    centres = boxes[:, None, :2] + xy * (boxes[:, None, 2:] - boxes[:, None, :2])
    valid = np.zeros((5, 1024), bool)
    valid[:, 0] = True
    x = np.zeros((5, 1024, 1024), np.float16)
    x[valid] = 1
    data = BytesIO()
    np.savez_compressed(data, fold=1, cutoff=10, config_sha256=config_digest(cfg),
                        weights_sha256=WEIGHT_SHA256, patches=x, valid=valid,
                        coords=centres.astype(np.float32), coverage=valid.astype(np.float32),
                        boxes=boxes, global_cls=np.ones(1024, np.float16), image_hw=np.array([100,100], np.int32))
    return data.getvalue()


class Release(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.version = "release-test"
        self.out = self.root / self.version / "fold_1"
        self.out.parent.mkdir()
        self.s = DevelopmentScope(1, 10, "a"*64, "b"*64, "c"*64,
            frozenset((f"1_{i+7000}", "week_02") for i in range(21)),
            frozenset({("2_8000", "week_01")}),
            frozenset((f"7_{i+9000}", f"week_{t:02}") for i in range(28) for t in (8,9,10)))
        self.plan = dict(groups_sha256=self.s.groups_sha256, frozen_sha256=self.s.frozen_sha256,
                         allowlist_sha256=self.s.digest)
        self.cfg = config(self.plan, "1"*40)
        self.raw = payload(self.cfg)

    def binding(self, role="train", *, mutate=None, excluded=False):
        root = self.root / role
        root.mkdir(exist_ok=True)
        train = role == "train"
        rows, checks, grants = [], [], []
        common = dict(fold=1, cutoff=10)
        source = dict(common, **self.plan, schema=1, config=self.cfg, config_sha256=config_digest(self.cfg),
                      training_allowed=False, weights_sha256=WEIGHT_SHA256, entries=rows)
        qa = dict(common, role=role, schema="a2-quality-v1", rows=checks)
        grant = dict(common, role=role, schema="a2-fold-grant-v1", approved=True, synthetic=False,
                     release=self.version, scope_sha256=self.s.digest, config_sha256=config_digest(self.cfg),
                     weights_sha256=WEIGHT_SHA256, publication_allowed=True, scoring_allowed=False,
                     training_allowed=train, evaluation_allowed=not train, normal_bank_allowed=train,
                     purpose="supervised_training" if train else "evaluation_history", rows=grants)
        for i,(f,w) in enumerate(sorted(self.s.permitted if train else self.s.held_candidates)):
            file = root / f"{w}__{f}.npz"
            key = BytesIO()
            np.save(key, file.stem)
            file.write_bytes(self.raw)
            with ZipFile(file, "a", ZIP_DEFLATED) as archive:
                archive.writestr("key.npy", key.getvalue())
            ref = [dict(fruit_id="2_8000", week="week_01")]
            ident = dict(fruit_id=f, week=w, role=role, sha256=digest(file.read_bytes()), image_sha256="d"*64)
            rows.append(dict(ident, valid_patches=5, status="review", is_pilot=False,
                             path=file.name, support=ref))
            proof = dict(ident, mask_sha256="e"*64, revised=True, support_sha256=config_digest(dict(refs=ref)),
                         inputs={name: dict(max_week=1, basis_sha256="f"*64, verified=True)
                                 for name in ("mask","support","revision")})
            checks.append(dict(fruit_id=f, week=w, sha256=ident["sha256"], evidence=proof,
                               mask_sha256="e"*64, revision_chain_sha256="f"*64, time_verified=True,
                               passed=not (excluded and i==0), reason="bad_mask", mask_passed=True,
                               patches_passed=True))
            grants.append(dict(fruit_id=f, week=w, include=True, normal_bank_allowed=train and i==1,
                               evidence_sha256=config_digest(proof)))
        if mutate:
            mutate(source, qa, grant)
        grant["source_sha256"] = qa["source_sha256"] = save(root/"candidates.json", source)
        grant["quality_sha256"] = save(root/"quality.json", qa)
        path = root/"grant.json"
        return root, path, save(path, grant)

    def test_joint(self):
        train = self.binding()
        before = (train[0]/"candidates.json").read_bytes()
        token = publish(self.s, self.out, self.version, train, self.binding("eval"))
        raw = (self.out/"index.json").read_bytes()
        self.assertEqual(digest(raw), token)
        rows = json.loads(raw)["entries"]
        self.assertEqual(len(rows), 105)
        self.assertEqual(sum(e["normal_bank_allowed"] for e in rows), 1)
        self.assertEqual(sum(e["training_allowed"] for e in rows), 21)
        self.assertTrue(all(e["status"]=="ready" for e in rows))
        self.assertEqual((train[0]/"candidates.json").read_bytes(), before)
        with self.assertRaises(ValueError):
            publish(self.s, self.out, self.version, train)

    def test_exclusion_and_no_cutoff_requirement(self):
        publish(self.s, self.out, self.version, self.binding(excluded=True))
        d = json.loads((self.out/"index.json").read_bytes())
        self.assertEqual(d["provenance"]["train"]["counts"], {"bad_mask":1})
        self.assertEqual(len(d["entries"]),20)
        self.assertEqual(len(list(self.out.glob("*.npz"))),20)

    def test_rejections(self):
        for edit in [lambda d,q,g:g.update(training_allowed=False),
                     lambda d,q,g:g.update(scoring_allowed=True),
                     lambda d,q,g:g.update(fold=2),
                     lambda d,q,g:g.update(synthetic=True),
                     lambda d,q,g:g["rows"].pop(),
                     lambda d,q,g:g.update(normal_bank_allowed=False),
                     lambda d,q,g:q["rows"][0].update(time_verified=False),
                     lambda d,q,g:q["rows"][0].update(revision_chain_sha256="0"*64),
                     lambda d,q,g:d["entries"][0].update(status="ready"),
                     lambda d,q,g:d["entries"][0].update(valid_patches=6),
                     lambda d,q,g:d["entries"][0].update(support=[]),
                     lambda d,q,g:d["entries"].pop()]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                publish(self.s, self.out, self.version, self.binding(mutate=edit))
            self.assertFalse(self.out.exists())

    def test_tamper(self):
        binding = self.binding()
        with self.assertRaises(ValueError):
            publish(self.s, self.out, self.version, (*binding[:2],"0"*64))
        (binding[0]/"week_02__1_7020.npz").write_bytes(b"broken")
        with self.assertRaises(ValueError):
            publish(self.s, self.out, self.version, binding)
        self.assertFalse(self.out.exists())

    def test_labels(self):
        path = self.root/"test.json"
        r = dict(fruit_id="1_7000", week="week_02", role="train", status="ready",
                 is_pilot=False, training_allowed=True)
        label = dict(r, source="single_primary", joint_fields=[], review_status="unflagged_primary",
                     stage="初发期", scratch="有")
        doc = dict(schema="b1-final-v1", version="train-mock", role="train", fold=1, cutoff=10,
                   source="final_adjudication", purpose="supervised_training", training_allowed=True,
                   scoring_allowed=False, rows=[label], scope_sha256=self.s.digest, source_sha256="9"*64)

        def run(d):
            return prepare(path, save(path,d), self.s, [r])[0]
        self.assertEqual(run(doc)["source"],"single_primary")
        self.assertEqual(run(doc)["stage"],1)
        for bad in [dict(source="unknown"),dict(training_allowed=1),dict(joint_fields=["stage"]),
                    dict(review_status="retained"),dict(role="eval")]:
            with self.assertRaises(ValueError):
                run(dict(doc,rows=[dict(label,**bad)]))
        for name in ("training_allowed","source","review_status","joint_fields"):
            with self.assertRaises(ValueError):
                run(dict(doc,rows=[{k:v for k,v in label.items() if k!=name}]))
        for bad in [dict(purpose="verification_only"),dict(version="B1-PT2-v1"),dict(fold=2),
                    dict(scope_sha256="1"*64),dict(scoring_allowed=True)]:
            with self.assertRaises(ValueError):
                run(dict(doc,**bad))
        joint = dict(label,source="final_adjudication",review_status="revised",joint_fields=["scratch"])
        self.assertEqual(run(dict(doc,rows=[joint]))["joint_fields"],["scratch"])

    def test_stage_fit_and_prediction_require_different_grants(self):
        from argparse import Namespace
        from src.vision import a2_supervised as stage
        from src.vision.a2_inner import canonical
        import torch
        torch.set_num_threads(1)
        index = publish(self.s, self.out, self.version, self.binding(), self.binding("eval"))
        labels = self.root/"labels.json"
        pin = save(labels, dict(schema="b1-final-v1", version="train-unit", role="train",
                    fold=1, cutoff=10, source="final_adjudication", purpose="supervised_training",
                    scope_sha256=self.s.digest, training_allowed=True, scoring_allowed=False,
                    source_sha256="1"*64, synthetic=False, rows=[
                        dict(fruit_id="1_7000", week="week_02", stage="健康期",
                             source="single_primary", review_status="unflagged_primary",
                             training_allowed=True, role="train", joint_fields=[])]))
        fit = dict(schema="a2-stage-v1", purpose="stage_training", approved=True,
                   synthetic=False, prediction_allowed=False, scoring_allowed=False,
                   training_allowed=True, labels_sha256=pin, batch_size=4, lr=.001, epochs=1,
                   fold=1, cutoff=10, method="A2-1", seed=17, scope_sha256=self.s.digest,
                   keys_sha256=digest(canonical([["1_7000", "week_02"]])), index_sha256=index)
        grant = self.root/"grant.json"
        cmd = Namespace(action="fit", approval=(grant, save(grant, fit)), policy=[],
                        labels=labels, model=None, device="cpu", check=False,
                        index=self.out/"index.json", out=self.root/"local"/"unit")
        with patch.object(stage, "ROOT", self.root), patch.object(stage, "load_scope", return_value=self.s):
            rec = stage.run(cmd)
            self.assertEqual(rec["count"], 1)
            self.assertFalse((cmd.out/"oof.json").exists())
            cmd.action, cmd.labels, cmd.model = "predict", None, cmd.out/"model.pt"
            cmd.out = self.root/"local"/"pred"
            with self.assertRaises(ValueError):
                stage.run(cmd)
            keys = sorted([list(k) for k in self.s.held_candidates if k[1] == "week_10"])
            pred = dict(fit, training_allowed=False, prediction_allowed=True,
                        purpose="stage_oof_prediction", model_sha256=rec["sha256"],
                        keys_sha256=digest(canonical(keys)))
            cmd.approval = (grant, save(grant, pred))
            self.assertEqual(stage.run(cmd)["count"], 28)
            result = json.loads((cmd.out/"oof.json").read_bytes())
            self.assertTrue(all(r["stage"] == -1 and r["week"] == "week_10" for r in result))
            self.assertEqual(len(result), 28)
            with self.assertRaises(ValueError):
                stage.run(cmd)
        for bad in (dict(synthetic=True), dict(training_allowed=True), dict(scoring_allowed=True)):
            with self.assertRaises(ValueError):
                stage.permission(dict(pred, **bad), "predict")
