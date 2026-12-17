"""A1 分割清单的独立性和文件完整性。只使用临时合成附件。"""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from src.vision.plan import build_plan, prepare, freeze, verify


def fixture():
    images, labels = [], []
    for tree in range(1, 11):
        for fruit in range(1, 7):
            for week in (1, 2, 11):
                fid = f"{tree}_{fruit}"
                w = f"week_{week:02d}"
                labels.append(dict(fruit_id=fid, week=w, co_review="A" if fruit == 1 else None))
                images.append(dict(fruit_id=fid, week=w, path=f"附件1/{w}/{fid}.jpg",
                                   width=7, height=5, readable=fruit != 2, in_target_set=False))
    return images, labels, [[7, 3], [9, 4], [8, 2], [10, 1], [5, 6]]


class PlanTest(unittest.TestCase):
    def test_disjoint_by_tree_and_fruit_with_reproducible_sampling(self):
        images, labels, groups = fixture()
        plan = build_plan(images, labels, groups, per_tree=3, seed=17)
        self.assertEqual(plan, build_plan(images[::-1], labels[::-1], groups, per_tree=3, seed=17))
        self.assertEqual(len(plan["items"]), 40)
        self.assertEqual(len({k.split("__")[1] for k in plan["items"]}), 40)
        for key in plan["items"]:
            week, fid = key.split("__")
            self.assertIn(week, {"week_01", "week_02"})
            self.assertGreater(int(fid.split("_")[1]), 2)
        self.assertEqual(len(plan["folds"]), 5)
        for fold, held in zip(plan["folds"], groups):
            self.assertEqual(len(fold["support"]), 8)
            self.assertEqual(len(fold["evaluation"]), 6)
            trees = lambda role: {int(k.split("__")[1].split("_")[0]) for k in fold[role]}
            self.assertEqual(trees("support"), set(range(1, 11)) - set(held))
            self.assertEqual(trees("evaluation"), set(held))

    def test_bad_fold_or_insufficient_pool_refused(self):
        images, labels, groups = fixture()
        with self.assertRaises(ValueError):
            build_plan(images, labels, groups, per_tree=4, seed=17)
        groups[0][0] = 1
        with self.assertRaises(ValueError):
            build_plan(images, labels, groups, per_tree=1, seed=17)

    def test_target_overlap_and_incomplete_labels_fail_closed(self):
        imgs, labels, groups = fixture()
        with self.assertRaises(ValueError):
            build_plan(imgs, [], groups, per_tree=1, seed=17)
        imgs[-1]["in_target_set"] = True
        with self.assertRaises(ValueError):
            build_plan(imgs, labels, groups, per_tree=1, seed=17)


class LocalFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.data = self.base / "data"
        self.out = self.base / "a1"
        self.plan = build_plan(*fixture(), per_tree=1, seed=17)
        prepare(self.plan, self.out)
        for key, item in self.plan["items"].items():
            path = self.data / item["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (7, 5), "red").save(path)
            Image.new("L", (7, 5), 255).save(self.out / "masks" / f"{key}.png")

    def test_freeze_verify_tags_and_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            prepare(self.plan, self.out)
        table = self.out / "queue.csv"
        with table.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        rows[1][rows[0].index("高光")] = "1"
        with table.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)
        freeze(self.plan, self.out, self.data)
        locked = verify(self.out, self.data)
        self.assertEqual(sum("高光" in r["tags"] for r in locked["items"].values()), 1)
        with self.assertRaises(FileExistsError):
            freeze(self.plan, self.out, self.data)
        mask = next((self.out / "masks").glob("*.png"))
        Image.new("L", (7, 5), 0).save(mask)
        with self.assertRaises(ValueError):
            verify(self.out, self.data)

    def test_tampered_source_and_swapped_plan_refused(self):
        freeze(self.plan, self.out, self.data)
        img = next(self.data.rglob("*.jpg"))
        Image.new("RGB", (7, 5), "blue").save(img)
        with self.assertRaises(ValueError):
            verify(self.out, self.data)

    def test_changed_fold_cannot_be_frozen(self):
        path = self.out / "plan.json"
        plan = json.loads(path.read_text(encoding="utf8"))
        plan["folds"][0]["support"] = plan["folds"][0]["evaluation"]
        path.write_text(json.dumps(plan), encoding="utf8")
        with self.assertRaises(ValueError):
            freeze(self.plan, self.out, self.data)

    def test_missing_mask_reports_errors_without_writing_lock(self):
        next((self.out / "masks").glob("*.png")).unlink()
        with self.assertRaises((FileNotFoundError, ValueError)):
            freeze(self.plan, self.out, self.data)
        self.assertFalse((self.out / "frozen.json").exists())
