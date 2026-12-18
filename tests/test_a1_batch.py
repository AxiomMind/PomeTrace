"""批次控制只做离线模拟，不向正式结果目录写入测试值。"""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.vision import a1_batch
from src.vision.plan import new_json, read_json


class Batch(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name)
        self.frozen = self.batch / "frozen.json"
        self.calls = []

    def simulate(self, cmd, *, cwd, check):
        self.assertEqual(cmd[cmd.index("--batch")+1], self.batch.name)
        fold = int(cmd[cmd.index("--fold")+1])
        mode = "smoke" if "--smoke" in cmd else "evaluation"
        self.calls.append((mode, fold))
        run = self.batch / f"{mode}-{fold}"
        run.mkdir()
        new_json(run / "run.json", dict(mode=mode, fold=fold, status="completed",
                                        commit="code", environment={}, frozen_sha256="hash"))

    def test_preflight_skips_model(self):
        with patch.object(subprocess, "run", side_effect=self.simulate):
            a1_batch.evaluate(self.batch, [], self.frozen, "check")
        self.assertEqual(self.calls, [])

    def test_preprocessing_uses_only_training_trees(self):
        items = {i: dict(tree=i, role="support") for i in range(8)}
        items[8] = dict(tree=8, role="evaluation")
        split = dict(support=list(range(8)), evaluation=[8])
        plan = dict(items=items, folds=[split])
        self.assertEqual(a1_batch.training_inputs(plan), list(range(8)))
        items[8]["tree"] = 2
        with self.assertRaises(ValueError):
            a1_batch.training_inputs(plan)
        items[8]["tree"] = 8
        items[2]["role"] = "evaluation"
        with self.assertRaises(ValueError):
            a1_batch.training_inputs(plan)

    def test_warmup_must_succeed_before_evaluation(self):
        error = subprocess.CalledProcessError(1, "smoke")
        with (patch.object(subprocess, "run", side_effect=error) as call,
              self.assertRaises(subprocess.CalledProcessError)):
            a1_batch.evaluate(self.batch, [], self.frozen, "full")
        self.assertEqual(call.call_count, 1)
        self.assertIn("--smoke", call.call_args.args[0])
        self.assertFalse((self.batch / "summary.json").exists())

    def test_only_five_evaluations_summarized(self):
        with (patch.object(subprocess, "run", side_effect=self.simulate),
              patch.object(a1_batch, "aggregate", return_value={"test": True}) as collect):
            a1_batch.evaluate(self.batch, [], self.frozen, "full")
        self.assertEqual(self.calls, [("smoke", 1)] + [("evaluation", i) for i in range(1, 6)])
        self.assertEqual(collect.call_args.args[1],
                         [self.batch / f"evaluation-{i}" for i in range(1, 6)])
        self.assertTrue(read_json(self.batch / "summary.json")["test"])
