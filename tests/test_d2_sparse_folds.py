"""Synthetic scope checks. No training, outer labels, or project datasets."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.forecast import d2_scope as scope
from src.forecast.protocol import split_fold, week


def window(t, origin):
    return dict(tree=t, fruit_id=f"{t}_{10000+t}", fold=(t+1)//2,
                origin=week(origin), history=[week(j) for j in range(origin-2, origin+1)],
                target_weeks=[week(j) for j in range(origin+1, origin+5)])


class SparseFolds(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "simulated"
        self.data.mkdir()
        files = self.data.parent / "protocol"
        files.mkdir()
        self.groups = [[n, n+1] for n in range(1, 11, 2)]
        self.train = [window(t, 6) for t in range(1, 11)]
        self.test = [window(t, 10) for t in range(1, 11)]
        self.all = {r["fruit_id"]: [week(j) for j in range(1, 11)] for r in self.train}
        (files / "folds.json").write_text(json.dumps(self.groups))
        (files / "targets_11_14.jsonl").write_text("")
        (files / "labels_template.jsonl").write_text("\n".join(
            json.dumps(dict(fruit_id=f, week=w, co_review=None))
            for f, weeks in self.all.items() for w in weeks))
        protocol = self.groups, self.train, self.test, []
        context = patch.multiple(scope, ROOT=self.data.parent, load_protocol=lambda: protocol)
        context.start()
        self.addCleanup(context.stop)

    def policies(self, excluded, held_back=()):
        pins = {}
        for name in ("original.json", "candidate.json"):
            allowed = {r["fruit_id"]: self.all[r["fruit_id"]] for r in self.train
                       if name == "original.json" or r["tree"] not in excluded}
            raw = json.dumps(dict(version="B1-holdout-v1", groups=self.groups, allowed=allowed)).encode()
            (self.data/name).write_bytes(raw)
            pins[name] = hashlib.sha256(raw).hexdigest()
        manifest = dict(policies=pins, version=self.data.name, reviewed=True, training_allowed=True,
                        fold_isolation_checked=True, synthetic_bank=False, policies_confirmed=True)
        selected = [f for f in allowed if int(f.split("_")[0]) not in held_back]
        manifest.update(training_fruits=selected, training_keys_sha256=scope.key_digest(
            [(f, w) for f in selected for w in allowed[f]]))
        (self.data/"manifest.json").write_text(json.dumps(manifest))

    def test_hold_affects_training_and_refit_only(self):
        self.policies({10}, {1})
        splits, counts = scope.plan_folds(range(1, 6), self.data)
        self.assertEqual(counts["1"]["1"]["n"], 1)
        self.assertEqual(counts["2"]["1"]["n"], 0)
        self.assertEqual(sum(len(te) for tr, te in splits.values()), 9)
        self.assertEqual(sum(len(tr) for tr, te in splits.values()), 32)
        self.assertEqual(scope.approved_rows(self.data, self.train, training=True), self.train[1:9])
        history, supervision = scope._approved_keys(self.data)
        with self.assertRaises(ValueError):
            scope.supervision_subset(history, supervision - {next(iter(supervision))})
        with self.assertRaises(ValueError):
            scope.supervision_subset(history, supervision | {("10_10010", week(1))})
        path = self.data/"manifest.json"
        meta = json.loads(path.read_bytes())
        meta["training_fruits"].append(self.train[0]["fruit_id"])
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "digest"):
            scope.plan_folds([1], self.data)

    def test_approval_and_quarantined_truth(self):
        from src.forecast import d2
        self.policies({10}, {1})
        _, supervision = scope._approved_keys(self.data)
        path = self.data/"train.jsonl"
        raw = [dict(fruit_id=f, week=w, reviewed=True, training_allowed=True, stage=0)
               for f,w in sorted(supervision)]
        def save(rows):
            path.write_text("\n".join(map(json.dumps, rows)))
            manifest = self.data/"manifest.json"
            meta = json.loads(manifest.read_bytes())
            manifest.write_text(json.dumps(dict(meta, train_sha256=d2.digest(path))))
        save(raw)
        self.assertEqual(d2.training_labels(self.data)[0].keys(), supervision)
        save(raw[:-1])
        with self.assertRaisesRegex(ValueError, "supervision"):
            d2.training_labels(self.data)
        save([dict(r, training_allowed=False) for r in raw])
        with self.assertRaisesRegex(ValueError, "permission"):
            d2.training_labels(self.data)
        frozen = self.data/"predictions.json"
        frozen.write_text("{}")
        permit = self.data/"scoring.json"
        permit.write_text("{}")
        with self.assertRaisesRegex(ValueError, "approval"):
            d2.scoring_labels(self.data, self.data, self.test)
        for i in (1, 0):
            f = self.test[i]["fruit_id"]
            truth = self.data/"outer.jsonl"
            truth.write_text(json.dumps(dict(fruit_id=f, week=week(11), stage=0,
                                             reviewed=True, scoring_allowed=True)))
            permit.write_text(json.dumps(dict(scoring_allowed=True, version=self.data.name,
                predictions_sha256=d2.digest(frozen), outer_sha256=d2.digest(truth),
                scoring_keys_sha256=scope.key_digest([(f, week(11))]))))
            if i:
                self.assertEqual(len(d2.scoring_labels(self.data, self.data, self.test)[0]), 1)
            else:
                with self.assertRaisesRegex(ValueError, "quarantined"):
                    d2.scoring_labels(self.data, self.data, self.test)

    def test_one_tree_excluded_in_any_fold(self):
        for missing in range(1, 11):
            self.policies({missing})
            splits, counts = scope.plan_folds(range(1, 6), self.data)
            for f, (tr, te) in splits.items():
                self.assertEqual({r["tree"] for r in te}, set(self.groups[f-1]) - {missing})
                self.assertEqual({r["tree"] for r in tr}, set(range(1, 11)) - set(self.groups[f-1]) - {missing})
                self.assertEqual(counts[str(f)][str(missing)]["n"], 0)
                self.assertEqual(te, [r for r in scope.approved_rows(self.data, self.test, training=False)
                                      if r["fold"] == f])

    def test_unfiltered_split_stays_strict(self):
        splits, _ = scope.plan_folds(range(1, 6), None)
        for f, pair in splits.items():
            self.assertEqual(pair, split_fold(self.train, self.test, f))
            self.assertEqual(tuple(map(len, pair)), (8, 2))
        with self.assertRaises(ValueError):
            split_fold(self.train, self.test[1:], 1)

    def test_missing_raw_tree_and_wrong_assignment_rejected(self):
        self.policies({1})
        for rows in (self.train, self.test):
            first = rows.pop(0)
            with self.assertRaises(ValueError):
                scope.plan_folds([1], self.data)
            rows.insert(0, dict(first, fold=2))
            with self.assertRaises(ValueError):
                scope.plan_folds([1], self.data)
            rows[0] = first

    def test_no_whole_partition_may_disappear(self):
        for excluded in ({1, 2}, set(range(3, 11))):
            self.policies(excluded)
            with self.assertRaisesRegex(ValueError, "No permitted windows"):
                scope.plan_folds([1], self.data)

    def test_pins_and_training_scope_still_required(self):
        self.policies({1})
        path = self.data/"candidate.json"
        path.write_bytes(path.read_bytes()+b" ")
        with self.assertRaises(ValueError):
            scope.plan_folds([1], self.data)
        self.policies({1})
        path = self.data/"manifest.json"
        path.write_text(json.dumps(dict(json.loads(path.read_bytes()), training_allowed=False)))
        with self.assertRaises(ValueError):
            scope.plan_folds([1], self.data)

    def test_training_target_and_held_history_masks_differ(self):
        # A partially licensed tree can still have an eligible held history.
        fid = self.train[0]["fruit_id"]
        self.all[fid].remove(week(7))
        self.policies({10})
        splits, counts = scope.plan_folds([1, 2], self.data)
        self.assertEqual(counts["1"]["1"], dict(role="test", n=1))
        self.assertEqual(counts["2"]["1"], dict(role="train", n=0))
        self.assertEqual(splits[1][1][0]["fruit_id"], fid)

    def test_invalid_requested_folds(self):
        for folds in ([], [True], [0], [6], [1, 1]):
            with self.assertRaises(ValueError):
                scope.plan_folds(folds, None)

    def test_preview_returns_only_counts_and_keeps_manifest_required(self):
        self.policies({1})
        manifest = self.data / "manifest.json"
        pins = json.loads(manifest.read_bytes())["policies"]
        policies = [(self.data / name, h) for name, h in pins.items()]
        expected = scope.plan_folds([1, 2], self.data)[1]
        manifest.unlink()
        counts = scope.preview_counts(iter([1, 2]), policies)
        self.assertEqual(counts, expected)
        self.assertEqual(counts["1"]["1"], {"role": "test", "n": 0})
        self.assertEqual(counts["2"]["1"], {"role": "train", "n": 0})
        with self.assertRaises(FileNotFoundError):
            scope.plan_folds([1, 2], self.data)
        with self.assertRaises(ValueError):
            scope.preview_counts([1], policies[:1])

    def test_invalid_raw_types_even_on_filtered_tree(self):
        self.policies({1})
        for key in ("fold", "tree"):
            self.train[0][key] = True
            with self.assertRaises(ValueError):
                scope.plan_folds([1], self.data)
            self.train[0][key] = 1
        self.groups[0][0] = True
        with self.assertRaises(ValueError):
            scope.plan_folds([1], None)

    def test_empty_later_fold_rejects_entire_plan(self):
        self.policies({3, 4})
        self.assertTrue(scope.plan_folds([1], self.data)[1])
        with self.assertRaisesRegex(ValueError, "No permitted windows"):
            scope.plan_folds([1, 2], self.data)

    def test_fit_rejects_empty_fold_before_reading_labels(self):
        from types import SimpleNamespace
        from src.forecast import d2
        self.policies({1, 2})
        base = self.data.parent
        (base / "inputs").mkdir()
        self.data.rename(base / "inputs" / self.data.name)
        args = SimpleNamespace(run="check", mode="real", version=self.data.name,
                               limit=0, folds=[1], device="cpu")
        with patch.object(d2, "BASE", base), patch.object(d2, "read_labels") as read:
            with self.assertRaisesRegex(ValueError, "No permitted windows"):
                d2.fit(args)
            read.assert_not_called()
            self.assertFalse((base / "runs").exists())

    def test_score_refuses_changed_counts_before_reading_truth(self):
        from src.forecast import d2
        self.policies({1})
        base = self.data.parent
        (base / "inputs").mkdir()
        self.data.rename(base / "inputs" / self.data.name)
        out = base / "runs" / "check"
        out.mkdir(parents=True)
        cfg = dict(mode="real", version=self.data.name, folds=[1], seeds=[17],
                   variants=["history"], hashes={}, tree_windows={"1": {}})
        lock = out / "config.json"
        lock.write_text(json.dumps(cfg))
        file = out / "fold1/seed17/history.npz"
        file.parent.mkdir(parents=True)
        file.write_bytes(b"not accessed")
        (out / "predictions.json").write_text(json.dumps(dict(
            config=d2.digest(lock), files={"fold1/seed17/history.npz": d2.digest(file)})))
        with patch.object(d2, "BASE", base), patch.object(d2, "read_labels") as read:
            with self.assertRaisesRegex(ValueError, "Fold coverage changed"):
                d2.score("check")
            read.assert_not_called()

    def test_analysis_entrypoint_imports(self):
        import runpy
        script = Path(__file__).resolve().parents[1] / "tools/d2_analysis.py"
        module = runpy.run_path(str(script))
        self.assertTrue(callable(module["analyze"]))
