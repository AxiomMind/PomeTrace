"""仅用合成标签和图块，不读取照片、真实标签、模型权重或私有缓存。"""
import json
from pathlib import Path
import tempfile
import unittest

from src.vision.a2_train import check_rows, metrics, save_private

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from src.vision.a2_models import A2Model, METHODS, stage_loss
    from src.vision.a2_train import collate, fit_fold, simulate

GROUPS = [[7, 3], [9, 4], [8, 2], [10, 1], [5, 6]]


def metadata():
    return [dict(fruit_id=f"{tree}_1", week="week_01", fold=1, cutoff=10,
                 role="eval" if tree in GROUPS[0] else "train", stage=tree % 3,
                 is_pilot=tree == 3) for tree in range(1, 11)]


class Protocol(unittest.TestCase):
    def test_no_mixed_trees_duplicates_or_future_weeks(self):
        rows = metadata()
        check_rows(rows, GROUPS, 1, 10)
        for field, value in dict(role="eval", week="week_11", fold=2, cutoff=9,
                                 stage=3, is_pilot=1, fruit_id="7_2").items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_rows([dict(rows[0], **{field: value}), *rows[1:]], GROUPS, 1, 10)
        with self.assertRaises(ValueError):
            check_rows(rows + rows[:1], GROUPS, 1, 10)
        with self.assertRaises(ValueError):
            check_rows(rows, GROUPS[:4] + GROUPS[:1], 1, 10)
        with self.assertRaises(ValueError):
            check_rows([dict(r, stage=-1) for r in rows], GROUPS, 1, 10)
        with self.assertRaises(ValueError):
            check_rows([dict(r, cutoff=11) for r in rows], GROUPS, 1, 11)
        for invalid in ("1_0", "1_01"):
            with self.assertRaises(ValueError):
                check_rows([dict(rows[0], fruit_id=invalid), *rows[1:]], GROUPS, 1, 10)

    def test_known_denominators_and_na(self):
        rows = [dict(stage=y, pred=p) for y, p in ((0, 0), (1, 2), (1, 1), (2, 2), (-1, 1))]
        m = metrics(rows)
        self.assertEqual(m["confusion"], [[1, 0, 0], [0, 1, 1], [0, 0, 1]])
        self.assertEqual(m["support"], [1, 2, 1])
        self.assertEqual(m["n"], 4)
        self.assertEqual(m["unknown"], 1)
        self.assertAlmostEqual(m["macro_f1"], 7 / 9)
        self.assertEqual(m["initial_recall"], .5)
        self.assertEqual(m["mae"], .25)
        self.assertIsNone(metrics(rows[:1])["initial_recall"])
        self.assertIsNone(metrics(rows[:1])["macro_f1"])
        self.assertIsNone(metrics([])["mae"])

    def test_private_errors_exclude_unknowns_and_saved_results_are_immutable(self):
        rows = [dict(stage=y, pred=p) for y, p in ((0, 0), (1, 2), (-1, 0))]
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "run"
            save_private(path, rows)
            self.assertEqual(json.loads((path / "errors.jsonl").read_bytes()), rows[1])
            self.assertEqual(len((path / "oof.jsonl").read_text().splitlines()), 3)
            with self.assertRaises(FileExistsError):
                save_private(path, rows)


@unittest.skipIf(torch is None, "本机未安装 PyTorch")
class Models(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.rows = [dict(r, patches=torch.randn(k, 1024), valid=torch.arange(k) != 1,
                          view_id=torch.arange(k) % 5, global_cls=torch.randn(1024))
                     for r, k in zip(metadata(), [4, 6] * 5)]

    def test_masked_pooling_and_probabilities(self):
        batch = collate(self.rows[:2])
        self.assertEqual(batch["valid"].shape, (2, 6))
        self.assertFalse(batch["valid"][0, 4:].any())
        for name in METHODS:
            model = A2Model(name).eval()
            result = model(**batch)
            self.assertEqual(result["logits"].shape, (2, 2 if name == "A2-4" else 3))
            self.assertTrue((result["prob"] >= 0).all())
            torch.testing.assert_close(result["prob"].sum(-1), torch.ones(2))
            ignore = ~batch["valid"]
            if name == "A2-1":
                ignore = torch.ones_like(ignore)
                self.assertIsNone(result["attention"])
            else:
                if name == "A2-2":
                    ignore |= batch["view_id"] != 0
                weights = result["attention"]
                self.assertTrue((weights[ignore] == 0).all())
                self.assertTrue((weights[~ignore] > 0).all())
                torch.testing.assert_close(weights.sum(-1), torch.ones(2))
            changed = batch["patches"].masked_fill(ignore.unsqueeze(-1), float("nan"))
            other = model(**dict(batch, patches=changed))
            torch.testing.assert_close(result["logits"], other["logits"])
            stage_loss(result["logits"], torch.tensor([0, 2])).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))
        with self.assertRaises(ValueError):
            A2Model("A2-2")(**dict(batch, valid=batch["view_id"] > 0))

    def test_corn_conditional_risk_and_unknown_labels(self):
        for width in (2, 3):
            z = torch.zeros(4, width, requires_grad=True)
            loss = stage_loss(z, torch.tensor([0, 1, 2, -1]))
            loss.backward()
            self.assertTrue((z.grad[3] == 0).all())
            if width == 2:
                self.assertEqual(z.grad[0, 1], 0)
                self.assertGreater(z.grad[1, 1], 0)
                self.assertLess(z.grad[2, 1], 0)
            self.assertEqual(stage_loss(z, torch.full((4,), -1)).item(), 0)
            with self.assertRaises(ValueError):
                stage_loss(z, torch.tensor([0, -2, 1, 2]))

    def test_lazy_fit_and_private_oof(self):
        features = {r["fruit_id"]: r for r in self.rows}
        rows = metadata()
        rows[6]["stage"] = -1
        model, oof, report = fit_fold(rows, GROUPS, fold=1, cutoff=10, seed=17,
                                      method="A2-4", epochs=1,
                                      load_features=lambda r: features[r["fruit_id"]])
        self.assertFalse(model.training)
        self.assertEqual(len(oof), 2)
        self.assertEqual(report["pilot"]["n"], 1)
        self.assertEqual(report["non_pilot"]["unknown"], 1)
        self.assertNotIn("fruit_id", json.dumps(report))
        self.assertEqual({r["fruit_id"] for r in oof}, {"7_1", "3_1"})
        self.assertTrue(all(len(r["prob"]) == 3 for r in oof))

    def test_all_simulated_combinations(self):
        old = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            summary, oof = simulate(GROUPS, epochs=1)
        finally:
            torch.set_num_threads(old)
        self.assertTrue(summary["synthetic"])
        self.assertNotIn("fruit_id", json.dumps(summary, allow_nan=False))
        self.assertEqual(len({(r["method"], r["seed"], r["fold"]) for r in oof}), 60)
        self.assertEqual(len({(r["method"], r["seed"], r["fruit_id"], r["week"])
                              for r in oof}), len(oof))
