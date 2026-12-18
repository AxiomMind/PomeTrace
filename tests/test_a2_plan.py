"""A2 试跑只使用临时合成索引和入选图像。"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from src.vision.a2_plan import load_plan, main, support_keys
from src.vision.plan import build_plan, new_json, read_json


class Pilot(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        self.groups = root / "protocol/folds.json"
        self.frozen = root / "local/a1/frozen.json"
        self.out = root / "local/a2-input/pilot.json"
        self.data = root / "data"
        self.groups.parent.mkdir()
        self.frozen.parent.mkdir(parents=True)
        groups = [[7, 3], [9, 4], [8, 2], [10, 1], [5, 6]]
        new_json(self.groups, groups)
        rows, labels, a1 = [], [], []
        for tree in range(1, 11):
            for fruit in range(1, 9):
                fid = f"{tree}_{fruit}"
                for w in (8, 9, 10, 11):
                    week = f"week_{w:02d}"
                    path = f"附件1/{week}/{tree}/{fid}.jpg"
                    row = dict(fruit_id=fid, week=week, path=path, readable=fruit != 8,
                               in_target_set=fruit == 7, width=4, height=3)
                    labels.append(dict(fruit_id=fid, week=week, co_review="A" if fruit == 5 else None))
                    rows.append(row)
                    if fruit <= 4 and w == 8:
                        a1.append(row)
                    if fruit == 6 and w <= 10 and tree not in groups[0]:
                        (self.data / path).parent.mkdir(parents=True, exist_ok=True)
                        Image.new("RGB", (4, 3), (tree, fruit, w)).save(self.data / path)
        new_json(self.frozen, build_plan(a1, labels, groups, per_tree=3, seed=17))
        for dest, records in [("local/attachment1_index.jsonl", rows),
                              ("protocol/labels_template.jsonl", labels)]:
            (root / dest).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")

    def generate(self):
        main(["--data", str(self.data), "--out", str(self.out),
              "--fold", "1", "--cutoff", "10", "--seed", "17"], root=self.root)
        return read_json(self.out)

    def load(self):
        return load_plan(self.out, self.data, self.frozen, self.groups)

    def test_selects_only_eligible_training_fruit_and_rechecks_without_index(self):
        plan = self.generate()
        self.assertEqual(len(plan["items"]), 20)
        counts = Counter(r["fruit_id"] for r in plan["items"])
        self.assertEqual(set(counts), {f"{i}_6" for i in (1, 2, 4, 5, 6, 8, 9, 10)})
        self.assertEqual(sorted(counts.values()), [1, 1] + [3] * 6)
        self.assertEqual(Counter(r["week"] for r in plan["items"]),
                         {"week_08": 6, "week_09": 6, "week_10": 8})
        self.assertEqual(plan["stats"], dict(readable=210, train=168, train_per_fold=[168]*5,
                                             train_all_folds=840))
        (self.root / "local/attachment1_index.jsonl").unlink()
        (self.root / "protocol/labels_template.jsonl").unlink()
        self.groups.write_bytes(self.groups.read_bytes().replace(b"\r\n", b"\n"))
        self.assertEqual(self.load(), (plan, read_json(self.frozen)))

    def test_support_excludes_same_fruit_later_weeks_and_held_trees(self):
        frozen = read_json(self.frozen)
        keys = frozen["folds"][0]["support"]
        fruit = keys[0].split("__")[1]
        self.assertEqual(support_keys(frozen, 1, 10, fruit, "week_08"), keys[1:])
        for week, cutoff in [("week_07", 10), ("week_10", 7)]:
            with self.assertRaises(ValueError):
                support_keys(frozen, 1, cutoff, fruit, week)
        for bad in ("1_0", "1_06", "01_6", "1_6a"):
            with self.assertRaises(ValueError):
                support_keys(frozen, 1, 10, bad, "week_08")
        keys.append(frozen["folds"][1]["support"][2])
        with self.assertRaises(ValueError):
            support_keys(frozen, 1, 10, fruit, "week_10")

    def test_rejects_changed_inputs_and_protocol(self):
        plan = self.generate()
        for file in [self.frozen, self.groups, self.data / plan["items"][0]["path"]]:
            original = file.read_bytes()
            file.write_bytes(original + b" ")
            with self.subTest(file=file), self.assertRaises(ValueError):
                self.load()
            file.write_bytes(original)

    def test_rejects_leakage_and_broken_time_windows(self):
        plan = self.generate()
        for field, value in [("fold", 2), ("cutoff", 11), ("seed", True), ("seed", None),
                             ("items", plan["items"][:-1]), ("items", [plan["items"][0]] * 20),
                             ("pilot_fruit_ids", plan["pilot_fruit_ids"] + ["1_6"])]:
            self.out.write_text(json.dumps(dict(plan, **{field: value})), encoding="utf8")
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.load()
        for field, value in [("path", "../private.jpg"), ("week", "week_11"),
                             ("fruit_id", "3_6"), ("fruit_id", "1_1")]:
            changed = deepcopy(plan)
            changed["items"][0][field] = value
            self.out.write_text(json.dumps(changed), encoding="utf8")
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.load()

    def test_rejects_invalid_frozen_split_and_does_not_replace_existing_plan(self):
        self.generate()
        with self.assertRaises(FileExistsError):
            self.generate()
        self.out.unlink()
        f = read_json(self.frozen)
        f["folds"][0]["support"] = f["folds"][1]["support"]
        self.frozen.write_text(json.dumps(f), encoding="utf8")
        with self.assertRaises(ValueError):
            self.generate()
        self.assertFalse(self.out.exists())
