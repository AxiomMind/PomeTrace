"""用可计算的合成像素分割跑通 A1 文件接口，不产生公开实验记录。"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.vision.a1 import run_fold, main
from src.vision.plan import build_plan, prepare, freeze, verify, read_json


class RedPixels:
    """合成照片中红色像素为预测前景，真值含一个漏检样本。"""
    environment = {"device": "test-only"}
    last_stats = {"seconds": 0.25, "peak_allocated_mib": 0.0}

    def predict(self, supports, image):
        if len(supports) != 8 or not all(m.all() for _, m in supports):
            raise AssertionError("支持集不匹配")
        return np.asarray(image)[:, :, 0] > 127


class RunTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.out = self.root / "local" / "a1"
        self.runs = self.root / "local" / "runs" / "A1"
        photos = []
        for t in range(1, 11):
            for i in (1, 2):
                fid = f"{t}_{i}"
                photos.append(dict(fruit_id=fid, week="week_01", path=f"附件1/{fid}.png",
                                   co_review=None, width=9, height=6, readable=True,
                                   in_target_set=False))
        groups = [[7, 3], [9, 4], [8, 2], [10, 1], [5, 6]]
        selected = build_plan(photos, photos, groups, seed=17, per_tree=1)
        prepare(selected, self.out)
        (self.data / "附件1").mkdir(parents=True)
        for key, item in selected["items"].items():
            color = "blue" if item["tree"] == 3 else "red"
            Image.new("RGB", (9, 6), color).save(self.data / item["path"])
            Image.new("L", (9, 6), 255).save(self.out / "masks" / f"{key}.png")
        freeze(selected, self.out, self.data)
        self.plan = verify(self.out, self.data)

    def run_once(self, smoke=False, factory=RedPixels):
        return run_fold(self.plan, self.out, self.data, self.runs, 1, factory,
                        commit="a" * 40, command=["synthetic"], smoke=smoke)

    def test_scores_include_misses_and_predictions_are_aligned(self):
        run = self.run_once()
        log = read_json(run / "run.json")
        self.assertEqual(log["status"], "completed")
        self.assertEqual(log["commit"], "a" * 40)
        self.assertEqual(log["metrics"]["overall"]["iou"], 0.5)
        self.assertEqual(log["metrics"]["overall"]["miss_rate"], 0.5)
        self.assertEqual(log["metrics"]["overall"]["n"], 2)
        self.assertEqual(log["seed"], 17)
        keys = self.plan["folds"][0]["evaluation"]
        self.assertEqual({p.stem for p in (run / "predictions").glob("*.png")}, set(keys))
        rows = (run / "samples.jsonl").read_text(encoding="utf8").splitlines()
        self.assertEqual([json.loads(r)["key"] for r in rows], keys)
        self.assertNotEqual(run, self.run_once())
        self.assertFalse((self.root / "results").exists())

    def test_smoke_does_not_score_or_predict_the_held_out_set(self):
        run = self.run_once(smoke=True)
        log = read_json(run / "run.json")
        self.assertEqual(log["mode"], "smoke")
        self.assertNotIn("metrics", log)
        self.assertFalse((run / "predictions").exists())
        self.assertIn("seconds", log["warmup"])

    def test_backend_initialization_failure_is_recorded_and_propagated(self):
        def absent():
            raise FileNotFoundError("missing weights")

        with self.assertRaises(FileNotFoundError):
            self.run_once(factory=absent)
        log = read_json(next(self.runs.glob("*/run.json")))
        self.assertEqual(log["status"], "failed")
        self.assertIn("missing weights", log["error"])
        self.assertNotIn("metrics", log)

    def test_cli_plan_freeze_check_round_trip(self):
        root = self.root / "clone"
        (root / "protocol").mkdir(parents=True)
        (root / "local").mkdir()
        (root / "protocol/folds.json").write_text("[[7,3],[9,4],[8,2],[10,1],[5,6]]")
        rows = []
        for key, item in self.plan["items"].items():
            week, fid = key.split("__")
            rows.append(json.dumps(dict(item, fruit_id=fid, week=week, readable=True,
                                        in_target_set=False, co_review=None)))
        for name in ("local/attachment1_index.jsonl", "protocol/labels_template.jsonl"):
            (root / name).write_text("\n".join(rows), encoding="utf8")
        main(["plan", "--per-tree", "1"], root=root)
        import shutil
        shutil.copytree(self.out / "masks", root / "local/a1/masks", dirs_exist_ok=True)
        main(["freeze"], root=root)
        main(["check"], root=root)
        self.assertEqual(len(read_json(root / "local/a1/frozen.json")["items"]), 20)
        self.assertFalse((root / "local/runs").exists())
