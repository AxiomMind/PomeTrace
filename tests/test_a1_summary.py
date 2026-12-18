"""合成小图验证 A1 五折汇总，不依赖模型或真实数据。"""
from contextlib import redirect_stdout, redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.vision.a1_summary import aggregate, main
from src.vision.insid3_backend import DINOV3_COMMIT, INSID3_COMMIT, WEIGHT_SHA256
from src.vision.masks import save_mask, summarize
from src.vision.plan import build_plan, read_json


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf8")


class FiveFolds(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.frozen = root / "frozen.json"
        photos = [dict(fruit_id=f"{tree}_{n}", week="week_01", path="PRIVATE",
                       width=2, height=1, co_review=None, in_target_set=False, readable=True)
                  for tree in range(1, 11) for n in (1, 2)]
        groups = [[7, 3], [9, 4], [8, 2], [10, 1], [5, 6]]
        plan = build_plan(photos, photos, groups, seed=17, per_tree=1)
        for key, item in plan["items"].items():
            path = root / "masks" / f"{key}.png"
            save_mask(path, np.array([[True, True]]))
            item["mask_sha256"] = sha256(path.read_bytes()).hexdigest()
            item["tags"] = {3: ["高光", "转色"], 7: ["高光"]}.get(item["tree"], [])
        write(self.frozen, plan)
        env = dict(insid3_commit=INSID3_COMMIT, dinov3_commit=DINOV3_COMMIT,
                   weights="dinov3_vitl16_pretrain_lvd1689m", weights_sha256=WEIGHT_SHA256,
                   encoder_autocast="bfloat16", image_size=1024, gpu="PRIVATE", python="3.10")
        self.runs = []
        for i, split in enumerate(plan["folds"], 1):
            run = root / f"PRIVATE{i}"
            self.runs.append(run)
            rows = []
            for k in split["evaluation"]:
                tree = plan["items"][k]["tree"]
                count = {3: 0, 7: 1}.get(tree, 2)
                save_mask(run / "predictions" / f"{k}.png", np.arange(2)[None] < count)
                rows.append(dict(key=k, tags=plan["items"][k]["tags"], iou=count/2,
                                 dice=2*count/(2+count), miss=count == 0,
                                 seconds=tree, peak_allocated_mib=100+tree))
            (run / "samples.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
            write(run / "run.json", dict(
                task="A1", mode="evaluation", status="completed", commit="a"*40,
                command=["PRIVATE"], seed=17, fold=i, split=split, environment=env,
                frozen_sha256=sha256(self.frozen.read_bytes()).hexdigest(),
                metrics=summarize(rows)))

    def test_cli_aggregate_in_any_order_and_redact(self):
        out = StringIO()
        with redirect_stdout(out):
            main(["--frozen", str(self.frozen), *map(str, reversed(self.runs))])
        for private in ("PRIVATE", "week_", "command", "key", "path"):
            self.assertNotIn(private, out.getvalue())
        result = json.loads(out.getvalue())
        self.assertEqual(result["seed"], 17)
        metrics = result["metrics"]
        overall = metrics["overall"]
        self.assertEqual(overall["n"], 10)
        self.assertAlmostEqual(overall["iou"], .85)
        self.assertAlmostEqual(overall["dice"], (8+2/3)/10)
        self.assertEqual(overall["miss_rate"], .1)
        self.assertEqual(overall["mean_seconds"], 5.5)
        self.assertEqual(overall["max_peak_allocated_mib"], 110)
        self.assertEqual([r["fold"] for r in metrics["folds"]], list(range(1, 6)))
        self.assertEqual(metrics["folds"][0]["overall"]["misses"], 1)
        self.assertEqual(metrics["by_tag"]["高光"]["n"], 2)
        self.assertEqual(metrics["by_tag"]["转色"]["iou"], 0)
        self.assertEqual(metrics["by_tag"]["远景"]["n"], 0)
        self.assertIsNone(metrics["by_tag"]["远景"]["iou"])
        self.assertIsNone(metrics["folds"][1]["by_tag"]["高光"]["miss_rate"])

    def test_reject_incomplete_or_mixed_runs(self):
        for runs in (self.runs[:-1], self.runs[:-1] + self.runs[:1]):
            with self.assertRaises(ValueError):
                aggregate(self.frozen, runs)
        path = self.runs[-1] / "run.json"
        base = read_json(path)
        for field, value in dict(status="failed", mode="smoke", task="A2", fold=0, seed=29,
                                 commit="b"*40, frozen_sha256="a"*64, metrics={}, split={}).items():
            write(path, dict(base, **{field: value}))
            with self.subTest(field=field), self.assertRaises(ValueError):
                aggregate(self.frozen, self.runs)
        for field, value in dict(weights_sha256="b"*64, image_size=512,
                                 insid3_commit="b"*40, encoder_autocast="float16").items():
            write(path, dict(base, environment=dict(base["environment"], **{field: value})))
            with self.subTest(field=field), self.assertRaises(ValueError):
                aggregate(self.frozen, self.runs)

    def test_reject_same_unpinned_weight_across_all_folds(self):
        for run in self.runs:
            path = run / "run.json"
            record = read_json(path)
            record["environment"]["weights_sha256"] = "8aa4cbdd" + "0" * 56
            write(path, record)
        with self.assertRaises(ValueError):
            aggregate(self.frozen, self.runs)

    def test_reject_out_of_plan_or_falsified_samples_even_if_totals_match(self):
        run = self.runs[0]
        log = read_json(run / "run.json")
        a, b = map(json.loads, (run / "samples.jsonl").read_text(encoding="utf8").splitlines())
        for rows in ([a, a], [a], [a, dict(b, tags=[])],
                     [dict(a, iou=1, dice=1, miss=False), b]):
            write(run / "run.json", dict(log, metrics=summarize(rows)))
            (run / "samples.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
            with self.assertRaises(ValueError):
                aggregate(self.frozen, self.runs)

    def test_no_untimed_results_or_modified_predictions(self):
        run = self.runs[0]
        path = run / "samples.jsonl"
        original = path.read_bytes()
        log = read_json(run / "run.json")
        rows = [json.loads(line) for line in original.splitlines()]
        for row in rows:
            del row["seconds"], row["peak_allocated_mib"]
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
        write(run / "run.json", dict(log, metrics=summarize(rows)))
        with self.assertRaises(ValueError):
            aggregate(self.frozen, self.runs)
        path.write_bytes(original)
        write(run / "run.json", log)
        pred = run / "predictions" / f"{rows[0]['key']}.png"
        pred.write_bytes((self.frozen.parent / "masks" / pred.name).read_bytes())
        with self.assertRaises(ValueError):
            aggregate(self.frozen, self.runs)

    def test_reject_altered_reference_without_leaking_file_names(self):
        path = next((self.frozen.parent / "masks").glob("*.png"))
        path.write_bytes(b"changed")
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit):
            main(["--frozen", str(self.frozen), *map(str, self.runs)])
        self.assertEqual(out.getvalue(), "")
        self.assertNotIn("week_", err.getvalue())
        self.assertNotIn(str(path.parent), err.getvalue())
