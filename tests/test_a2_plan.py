"""A2 试跑只使用临时合成索引和入选图像。"""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from src.vision.a2_plan import load_plan, main, support_keys
from src.vision.plan import build_plan, new_json, read_json, sha256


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
        target = [dict(fruit_id="1_7", week=f"week_{n}") for n in range(11, 15)]
        for dest, records in [("local/attachment1_index.jsonl", rows),
                              ("protocol/targets_11_14.jsonl", target),
                              ("protocol/labels_template.jsonl", labels)]:
            (root / dest).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")
        allowed = {f"{t}_6": ["week_08", "week_09", "week_10"] for t in range(1, 11)}
        self.policies = []
        for name, drop in [("old", "7_6"), ("new", "3_6")]:
            path = root / "local" / (name + ".json")
            new_json(path, dict(version="B1-holdout-v1", groups=groups,
                                allowed={k: v for k, v in allowed.items() if k != drop}))
            self.policies.append((path, sha256(path)))

    def generate(self):
        main(["--data", str(self.data), "--out", str(self.out),
              "--fold", "1", "--cutoff", "10", "--seed", "17",
              *[v for p, digest in self.policies for v in ("--policy", str(p), digest)]],
             root=self.root)
        return read_json(self.out)

    def load(self):
        return load_plan(self.out, self.data, self.frozen, self.groups, policies=self.policies)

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
        self.groups.write_bytes(self.groups.read_bytes().replace(b"\r\n", b"\n"))
        self.assertEqual(self.load(), (plan, read_json(self.frozen)))

    def scope(self, cutoff=10, fold=1, policies=None):
        from src.vision.a2_allowlist import load_scope
        return load_scope(self.root, self.policies if policies is None else policies,
                          fold=fold, cutoff=cutoff)

    def change_policy(self, **edits):
        path = self.policies[1][0]
        path.write_text(json.dumps(dict(read_json(path), **edits)), encoding="utf8")
        self.policies[1] = (path, sha256(path))

    def test_old_or_duplicate_policy_never_starts_a_new_pilot(self):
        for policies in [[], self.policies[:1], self.policies[:1] * 2]:
            with self.subTest(n=len(policies)), self.assertRaises(ValueError):
                self.scope(policies=policies)
        self.assertFalse(self.out.exists())
        path = self.root / "local/third.json"
        new_json(path, dict(read_json(self.policies[0][0]), allowed={"8_6": ["week_08"]}))
        with self.assertRaises(ValueError):
            self.scope(policies=self.policies + [(path, sha256(path))])

    def test_intersection_by_week_whole_fruit_and_current_fold(self):
        allowed = read_json(self.policies[1][0])["allowed"]
        allowed.pop("2_6")
        allowed["1_6"] = ["week_08", "week_10"]
        self.change_policy(allowed=allowed)
        scope = self.scope(9, 2)
        self.assertEqual(scope.permitted,
                         {(f"{t}_6", "week_08") for t in (1, 5, 6, 8, 10)} |
                         {(f"{t}_6", "week_09") for t in (5, 6, 8, 10)})
        with self.assertRaises(ValueError):
            self.generate()
        self.assertFalse(self.out.exists())

    def test_bad_keys_rejected_even_outside_intersection(self):
        for fid, weeks in [("1_5", ["week_08"]), ("1_7", ["week_08"]), ("1_1", ["week_08"]),
                           ("2_999", ["week_08"]), ("1_6", ["week_11"]),
                           ("2_6", ["week_08"] * 2), ("2_6", ["week_8"]), ("1_6", [])]:
            self.change_policy(allowed={fid: weeks, "8_6": ["week_08"]})
            with self.subTest(fid=fid, weeks=weeks), self.assertRaises(ValueError):
                self.scope()

    def test_pin_and_group_mismatch(self):
        a, b = self.policies
        with self.assertRaises(ValueError):
            self.scope(policies=[a, (b[0], "0"*64)])
        groups = read_json(self.groups)
        groups[0], groups[1] = groups[1], groups[0]
        self.change_policy(groups=groups)
        with self.assertRaises(ValueError):
            self.scope()

    def test_stale_or_tampered_plan_blocked_before_reading_images(self):
        plan = self.generate()
        self.assertEqual(plan["allowlist_sha256"], self.scope().digest)
        (self.data / plan["items"][0]["path"]).unlink()
        self.change_policy(allowed={"1_6": ["week_08"]})
        with self.assertRaisesRegex(ValueError, "许可"):
            self.load()
        plan["allowlist_sha256"] = self.scope().digest
        self.out.write_text(json.dumps(plan), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "许可"):
            self.load()

    def test_filter_historical_index_without_opening_any_npz(self):
        from src.vision.a2_allowlist import main as filter_index
        from src.vision.a2_cache import FeatureStore, config_digest
        from src.vision.insid3_backend import WEIGHT_SHA256

        plan = self.generate()
        triples = [fid for fid, n in Counter(r["fruit_id"] for r in plan["items"]).items() if n == 3]
        for i, (path, _) in enumerate(self.policies):
            policy = read_json(path)
            del policy["allowed"][triples[i]]
            path.write_text(json.dumps(policy), encoding="utf8")
            self.policies[i] = (path, sha256(path))
        config = dict(frozen_sha256=sha256(self.frozen), groups_sha256=plan["groups_sha256"],
                      revision="visual-v2")
        cache = self.root / "local/v2"
        cache.mkdir()
        entries = []
        for row in plan["items"]:
            fid, w = row["fruit_id"], row["week"]
            keys = support_keys(read_json(self.frozen), 1, 10, fid, w)
            refs = [dict(fruit_id=k.split("__")[1], week=k.split("__")[0]) for k in keys]
            entries.append(dict(fruit_id=fid, week=w, role="train", status="ready", is_pilot=False,
                                path=f"{w}__{fid}.npz", sha256="a"*64, support=refs))
        index = cache / "index.json"
        new_json(index, dict(schema=1, fold=1, cutoff=10, groups_sha256=plan["groups_sha256"],
                             weights_sha256=WEIGHT_SHA256, config=config,
                             config_sha256=config_digest(config), entries=entries))
        out = self.root / "local/selection.json"
        args = ["--cache", str(cache), "--fold", "1", "--cutoff", "10", "--out", str(out),
                "--config-sha256", config_digest(config),
                *[v for p, d in self.policies for v in ("--policy", str(p), d)], "--index-sha256"]
        stdout = StringIO()
        with patch("src.vision.a2_cache._FOLDS", self.groups), redirect_stdout(stdout):
            with self.assertRaises(ValueError):
                filter_index(args + ["0"*64], root=self.root)
            self.assertFalse(out.exists())
            filter_index(args + [sha256(index)], root=self.root)
            with self.assertRaises(FileExistsError):
                filter_index(args + [sha256(index)], root=self.root)
            with self.assertRaises(ValueError):
                FeatureStore(cache, fold=1, cutoff=10, config_sha256=config_digest(config))
        expected = dict(fold=1, cutoff=10, fruits=6, frames=14, training_allowed=False)
        self.assertEqual(json.loads(stdout.getvalue()), expected)
        result = read_json(out)
        selected = [(r["fruit_id"], r["week"]) for r in result["rows"]]
        self.assertEqual(selected, [(r["fruit_id"], r["week"]) for r in entries
                                    if r["fruit_id"] not in triples[:2]])
        raw = json.dumps(selected, separators=(",", ":")).encode()
        self.assertEqual(result["permitted_keys_sha256"], hashlib.sha256(raw).hexdigest())
        # The same index cannot be handed to B2 if a remaining fruit loses its origin frame.
        partial = read_json(index)
        partial["entries"] = [r for r in entries
                              if not (r["fruit_id"] == triples[2] and r["week"] == "week_10")]
        index.write_text(json.dumps(partial), encoding="utf8")
        with patch("src.vision.a2_cache._FOLDS", self.groups), self.assertRaisesRegex(ValueError, "截止帧"):
            filter_index(args + [sha256(index)], root=self.root)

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
