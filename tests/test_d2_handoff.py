"""D2 handoff safety tests. No private data required."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.forecast.d2_a2 import A2Fold, ROOT, join_b2


class Handoff(unittest.TestCase):
    def test_exact_policy_pair(self):
        from src.forecast.d2_scope import development_keys
        groups = json.loads((ROOT/"protocol/folds.json").read_bytes())
        ids = [f"{i}_10000" for i in range(1, 4)]
        with tempfile.TemporaryDirectory() as tmp, patch("src.forecast.d2_scope.ROOT", Path(tmp)):
            protocol = Path(tmp) / "protocol"
            protocol.mkdir()
            (protocol / "folds.json").write_text(json.dumps(groups))
            (protocol / "labels_template.jsonl").write_text("\n".join(
                json.dumps(dict(fruit_id=f, week="week_01", co_review=None)) for f in ids))
            (protocol / "targets_11_14.jsonl").write_text("")
            policies = []
            for i in (1, 2, 3):
                p = Path(tmp)/str(i)
                raw = json.dumps(dict(version="B1-holdout-v1",groups=groups,
                                      allowed={f:["week_01"] for f in ids[:i]})).encode()
                p.write_bytes(raw)
                policies.append((p,hashlib.sha256(raw).hexdigest()))
            expected = {(ids[0],"week_01")}
            self.assertEqual(development_keys(iter(policies[:2]), None, 10),expected)
            self.assertEqual(development_keys(policies[1::-1], None, 10),expected)
            for bad in ([], policies[:1], policies[:1]*2, policies):
                with self.assertRaises(ValueError):
                    development_keys(bad, None, 10)

    def test_b2_identity_order_and_cutoff(self):
        keep = np.array([[True, False], [True, True]])
        xy = np.zeros((3, 2))
        data = dict(fold=1, origin="week_06", key="week_05__1_1", a2_sha256="abc",
                    normal_max_week=5, view_id=[0, 1, 1], cell=[0, 0, 1], xy=xy,
                    residual=np.ones((3, 1)))

        def check(**changes):
            f = BytesIO()
            np.savez(f, **{**data, **changes})
            return join_b2(f.getvalue(), 1, "week_06", "week_05__1_1", "abc", keep, xy)

        np.testing.assert_equal(check(), data["residual"])
        for change in [dict(fold=2), dict(normal_max_week=6), dict(cell=[0, 1, 0]),
                       dict(view_id=[1, 0, 1]), dict(xy=xy+1), dict(a2_sha256="changed"),
                       dict(residual=np.full((3, 1), np.nan))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(**change)

    def test_causal_support_and_digest(self):
        protocol = (ROOT/"protocol/folds.json").read_bytes().replace(b"\r\n", b"\n")
        held = json.loads(protocol)[0]
        tree = next(i for i in range(1,11) if i not in held)
        fid = f"{tree}_1"
        ref = dict(fruit_id=f"{tree}_2", week="week_03")
        cfg = dict(support_policy="training_tree_other_fruit_through_query_week")
        row = dict(fruit_id=fid, week="week_03", role="train", support=[ref],
                   status="ready", path=f"week_03__{fid}.npz", sha256="placeholder")
        index = dict(schema=1, fold=1, cutoff=10, entries=[row], config=cfg,
                     groups_sha256=hashlib.sha256(protocol).hexdigest(), weights_sha256="abc",
                     config_sha256=hashlib.sha256(json.dumps(cfg,separators=(",",":")).encode()).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            def load():
                data = json.dumps(index).encode()
                (Path(tmp)/"index.json").write_bytes(data)
                return A2Fold(Path(tmp), 1, hashlib.sha256(data).hexdigest())
            store = load()
            with self.assertRaises(KeyError):
                store.frame("week_03", fid, "week_02", False)
            (Path(tmp)/row["path"]).write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Digest"):
                store.frame("week_03", fid, "week_03", False)
            for change in [dict(week="week_04"), dict(fruit_id=fid), dict(fruit_id=f"{held[0]}_2")]:
                row["support"] = [{**ref, **change}]
                with self.assertRaises(ValueError):
                    load()

    def test_readable_mock_does_not_authorize_training(self):
        protocol = (ROOT / "protocol/folds.json").read_bytes().replace(b"\r\n", b"\n")
        held = json.loads(protocol)[0]
        dev = next(i for i in range(1, 11) if i not in held)
        def entry(t, role):
            return dict(fruit_id=f"{t}_1", week="week_08", role=role, is_pilot=False,
                        training_allowed=role == "train", normal_bank_allowed=False,
                        evaluation_allowed=role == "eval", status="ready", sha256="placeholder",
                        path=f"week_08__{t}_1.npz", support=[dict(fruit_id=f"{dev}_2", week="week_01")])
        train, heldout = entry(dev, "train"), entry(held[0], "eval")
        with tempfile.TemporaryDirectory() as tmp:
            def load(*, purpose="released", approved=True, synthetic=False, strict=True):
                cfg = dict(support_policy="training_tree_other_fruit_through_query_week",
                           synthetic=synthetic)
                raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
                idx = dict(schema=1, fold=1, cutoff=10, weights_sha256="abc", purpose=purpose,
                           training_allowed=approved, groups_sha256=hashlib.sha256(protocol).hexdigest(),
                           entries=[train, heldout], config=cfg, config_sha256=hashlib.sha256(raw).hexdigest())
                data = json.dumps(idx).encode()
                (Path(tmp) / "index.json").write_bytes(data)
                return A2Fold(Path(tmp), 1, hashlib.sha256(data).hexdigest(), for_training=strict)
            self.assertEqual(len(load().files), 2)
            self.assertEqual(len(load(purpose="synthetic", approved=False, synthetic=True,
                                      strict=False).files), 2)
            for kw in (dict(purpose="synthetic"), dict(approved=1), dict(approved=False),
                       dict(purpose="verification_only"), dict(synthetic=True)):
                with self.assertRaises(ValueError):
                    load(**kw)
            for row, key in [(heldout, "evaluation_allowed"), (heldout, "training_allowed"),
                             (heldout, "normal_bank_allowed"), (train, "training_allowed"),
                             (train, "is_pilot")]:
                row[key] = not row[key]
                with self.assertRaises(ValueError):
                    load()
                row[key] = not row[key]
