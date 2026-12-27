"""Invented keys, in-memory workbooks. No real labels, outputs or approvals."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from openpyxl import Workbook

if __package__:
    from . import b3_preflight as p
else:
    import b3_preflight as p

GROUPS = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
PINS = dict(zip(p.FILES, ("a"*64, "b"*64, "c"*64)))
EXTRA = dict(fruit_id="6_99998", week="week_07")


def book(header, rows, title="Sheet"):
    wb = Workbook()
    wb.active.title = title
    wb.active.append(header)
    for row in rows:
        wb.active.append(row)
    buf = BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


class Synthetic(unittest.TestCase):
    def setUp(self):
        t = [dict(fruit_id=f"{g[0]}_99999", week="week_03", fold=i, stage=s, scratch=h,
                  reviewed=True, evaluation_allowed=True)
             for i, (g, (s, h)) in enumerate(zip(GROUPS, [(0,1), (1,1), (2,0), (0,0), (1,0)]), 1)]
        self.t = t
        self.scope = set(p.b3.index(t)), GROUPS, {p.b3.key(EXTRA)}, PINS
        self.docs, self.cards = {}, []
        for seed in p.SEEDS:
            predictions = {}
            for variant, (residual, scratch) in p.FLAGS.items():
                pred = [{k: r[k] for k in p.KEYS} for r in t]
                if not scratch:
                    for r in pred:
                        r["scratch"] = None
                if not residual:
                    pred[0]["stage"] = 1
                predictions[variant] = pred
                for row in pred:
                    f = row["fold"]
                    self.cards.append(dict(seed=seed, fold=f, variant=variant,
                        residual=residual, scratch_supervision=scratch, last_fit_week=9,
                        training_trees=sorted(set(range(1,11))-set(GROUPS[f-1])),
                        threshold_source="inner_train", a2_sha256="d"*64,
                        b2_sha256="e"*64 if residual else None, common_config_sha256="f"*64,
                        training_keys_sha256="1"*64, predictions_sha256=p.rows_sha([row])))
            self.docs[seed] = dict(seed=seed, truth=deepcopy(t), predictions=predictions,
                                   protocol_sha256="a"*64, folds_sha256="b"*64)
        self.a = [(r["week"], r["fruit_id"], p.b3.STAGES[r["stage"]]) for r in t]
        self.b = [row[:2] for row in self.a[:2]]

    def run_bundle(self):
        return p.bundle(self.cards, self.docs, p.rows_sha(self.t), self.scope)

    def compare(self, a, b, **overrides):
        raw = book((*p.b3.COLUMNS, "果实阶段"), a)
        d = dict(protocol_sha256="a"*64, result1_sha256=p.digest(raw), rows=self.t)
        d.update(overrides)
        return p.crosscheck(d, self.scope, raw, book(p.b3.COLUMNS, b))

    def test_pairs_not_pooled_across_seeds(self):
        self.docs[17]["truth"].reverse()
        self.docs[29]["predictions"]["no_scratch"].reverse()
        scores = self.run_bundle()
        self.assertEqual(len(scores), 3)
        for panels in scores.values():
            full = panels["pooled"]["metrics"]["full"]
            self.assertEqual((full["n"], full["macro_f1"], full["mae"]), (5,1,0))
            self.assertEqual(panels["pooled"]["full_minus"]["no_residual"]["disease_fp_on_pure"], -1)
            self.assertIsNone(panels["pooled"]["full_minus"]["no_scratch"]["scratch_f1"])
            self.assertIsNone(panels["tree_2"]["metrics"]["full"]["mae"])
            self.assertIsNone(panels["fold_1"]["metrics"]["full"]["macro_f1"])

    def test_paired_scratch_deltas_and_joint_miss(self):
        doc = self.docs[17]
        pred = doc["predictions"]["no_residual"]
        pred[1].update(stage=0, scratch=0)  # Both symptoms missed on one mixed case.
        pred[2]["scratch"] = 1
        view = p.score_seed(doc, *self.scope[:2])["pooled"]
        delta = view["full_minus"]["no_residual"]
        for metric in ("scratch_precision", "scratch_recall", "scratch_f1"):
            self.assertEqual(delta[metric], .5)
        for metric in ("disease_miss_on_mixed", "scratch_miss_on_mixed", "either_missed_on_mixed"):
            self.assertEqual(delta[metric], -1)
        joint = view["metrics"]["no_residual"]["scratch"]["either_missed_on_mixed"]
        self.assertEqual(joint, dict(numerator=1, denominator=1, value=1))

    def test_summary_uses_paired_deltas_and_keeps_one_sample_count(self):
        pred = self.docs[43]["predictions"]["no_residual"][0]
        pred["stage"] = 0
        for card in self.cards:
            if (card["seed"], card["variant"], card["fold"]) == (43, "no_residual", 1):
                card["predictions_sha256"] = p.rows_sha([pred])
        summary = p.paired_summary(self.run_bundle())
        self.assertEqual(len(summary), 16)
        pooled = summary["pooled"]
        self.assertEqual(pooled["n"], 5)
        delta = pooled["full_minus"]["no_residual"]["disease_fp_on_pure"]
        self.assertEqual(delta, dict(defined_seeds=3, mean=-2/3, minimum=-1, maximum=0))
        missing = dict(defined_seeds=0, mean=None, minimum=None, maximum=None)
        self.assertEqual(pooled["full_minus"]["no_scratch"]["scratch_f1"], missing)
        self.assertEqual(summary["tree_2"]["metrics"]["full"]["mae"], missing)

    def test_summary_does_not_drop_seed_with_no_positive_predictions(self):
        for row in self.docs[43]["predictions"]["full"]:
            row["scratch"] = 0
        scores = {s: p.score_seed(d, *self.scope[:2]) for s, d in self.docs.items()}
        pooled = p.paired_summary(scores)["pooled"]
        missing = dict(defined_seeds=2, mean=None, minimum=None, maximum=None)
        self.assertEqual(pooled["metrics"]["full"]["scratch_precision"], missing)
        self.assertEqual(pooled["full_minus"]["no_residual"]["scratch_precision"], missing)
        self.assertEqual(pooled["metrics"]["full"]["scratch_recall"]["mean"], 2/3)
        self.assertEqual(scores[43]["pooled"]["metrics"]["full"]["scratch"]["precision"],
                         dict(numerator=0, denominator=0, value=None))
        del scores[17]
        with self.assertRaisesRegex(ValueError, "种子"):
            p.paired_summary(scores)

    def test_missing_stratum_or_scratch_head(self):
        views = p.score_seed(self.docs[17], *self.scope[:2])
        for name in ("scratch_precision", "scratch_recall", "scratch_f1",
                     "scratch_miss_on_mixed", "either_missed_on_mixed"):
            self.assertIsNone(views["pooled"]["full_minus"]["no_scratch"][name])
            self.assertIsNone(views["tree_2"]["full_minus"]["no_residual"][name])
        empty = dict(numerator=0, denominator=0, value=None)
        self.assertEqual(views["tree_2"]["metrics"]["full"]["scratch"]["precision"], empty)
        self.assertEqual(views["tree_1"]["metrics"]["full"]["disease_miss_on_mixed"], empty)

    def test_missing_duplicated(self):
        for cards in (self.cards[:-1], self.cards + [self.cards[0]], self.cards[:-1] + self.cards[:1]):
            with self.assertRaises(ValueError):
                p.validate_cards(cards, self.docs, GROUPS)

    def test_empty_fold_with_matching_empty_digest(self):
        self.t.pop()
        for doc in self.docs.values():
            doc["truth"].pop()
            for rows in doc["predictions"].values():
                rows.pop()
        for card in self.cards:
            if card["fold"] == 5:
                card["predictions_sha256"] = p.rows_sha([])
        with self.assertRaisesRegex(ValueError, "空折"):
            self.run_bundle()

    def test_local_protocol_only(self):
        keys = [dict(fruit_id=f"{i % 10 + 1}_{90000 + i}", week=f"week_{week:02d}")
                for i in range(216) for week in range(1, 14 if i < 64 else 13)]
        failures = [dict(k, week="week_14", issue="解码失败") for k in keys[::1000]]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root / "protocol"
            directory.mkdir()
            for name, rows in [(p.FILES[0], keys), (p.FILES[2], failures)]:
                (directory / name).write_bytes(b"\n".join(json.dumps(r).encode() for r in rows))
            folds = directory / p.FILES[1]
            folds.write_bytes(json.dumps(GROUPS).encode())
            allowed, groups, damaged, pins = p.protocol(root)
            self.assertEqual((len(allowed), len(damaged), groups), (2656, 3, GROUPS))
            self.assertEqual(pins[p.FILES[1]], p.digest(folds.read_bytes()))
            folds.write_bytes(json.dumps([[True, 2], *GROUPS[1:]]).encode())
            with self.assertRaises(ValueError):
                p.protocol(root)

    def test_manifest_and_seed_files(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "paired.json"
            files = {}
            for seed, doc in self.docs.items():
                raw = json.dumps(dict(doc, schema="b3-v1", purpose="evaluation",
                                      approved=True, synthetic=False)).encode()
                path.with_name(f"evaluation-{seed}.json").write_bytes(raw)
                files[str(seed)] = p.digest(raw)
            raw = json.dumps(dict(schema="b3-paired-v1", purpose="evaluation", approved=True,
                                  synthetic=False, inputs_sha256=files, truth_sha256=p.rows_sha(self.t),
                                  runs=self.cards)).encode()
            path.write_bytes(raw)
            self.assertEqual(p.evaluate(path, p.digest(raw), self.scope), self.run_bundle())
            args = ["b3_preflight", "evaluation", str(path), p.digest(raw), "--summary"]
            with patch("sys.argv", args), patch.object(p, "protocol", return_value=self.scope):
                result = p.main()
                self.assertEqual(result["by_seed"], self.run_bundle())
                self.assertEqual(result["summary"], p.paired_summary(result["by_seed"]))
            with self.assertRaises(ValueError):
                p.evaluate(path, "0" * 64, self.scope)
            seed_path = path.with_name("evaluation-17.json")
            seed_path.write_bytes(seed_path.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                p.evaluate(path, p.digest(raw), self.scope)

    def test_single_seed_requires_declared_complete_panel(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "paired.json"
            raw = json.dumps(dict(self.docs[29], schema="b3-v1", purpose="evaluation",
                                  approved=True, synthetic=False)).encode()
            path.with_name("evaluation-29.json").write_bytes(raw)
            cards = [card for card in self.cards if card["seed"] == 29]
            manifest = dict(schema="b3-paired-v1", purpose="evaluation", approved=True,
                            synthetic=False, inputs_sha256={"29": p.digest(raw)},
                            truth_sha256=p.rows_sha(self.t), runs=cards)

            def run(**changes):
                payload = json.dumps(dict(manifest, **changes)).encode()
                path.write_bytes(payload)
                args = ["b3_preflight", "evaluation", str(path), p.digest(payload), "--summary"]
                with patch("sys.argv", args), patch.object(p, "protocol", return_value=self.scope):
                    return p.main()

            result = run(seeds=[29])
            self.assertEqual(result["by_seed"], {29: self.run_bundle()[29]})
            summary = result["summary"]
            self.assertEqual((summary["mode"], summary["seed"], summary["n"]), ("single_seed", 29, 5))
            self.assertEqual(summary["full_minus"]["no_residual"]["disease_fp_on_pure"], -1)
            self.assertEqual(summary["metrics"]["full"]["scratch_f1"], 1)
            for bad in ({}, {"seeds": [17]}, {"seeds": [29], "runs": cards[:-1]},
                        {"seeds": [29], "runs": cards[:-1]+cards[:1]},
                        {"seeds": [29], "runs": cards[:-1]+[dict(cards[-1], seed=17)]},
                        {"seeds": [29], "inputs_sha256": {"29": p.digest(raw), "43": "f"*64}}):
                with self.subTest(changes=bad), self.assertRaises(ValueError):
                    run(**bad)
            for seeds in (None, 29, [], [29.0], [True], [31], [17, 29], [29, 29, 43]):
                with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                    p.seed_plan(seeds)

    def test_stage_duplicate_outside_declared_sheet_size(self):
        header = (*p.b3.COLUMNS, "果实阶段")
        raw = book(header, self.a + self.a[:1])
        changed = BytesIO()
        with ZipFile(BytesIO(raw)) as source, ZipFile(changed, "w") as out:
            for name in source.namelist():
                data = source.read(name)
                if name == "xl/worksheets/sheet1.xml":
                    self.assertIn(b'A1:C7', data)
                    data = data.replace(b'A1:C7', b'A1:C6')
                out.writestr(name, data)
        with self.assertRaisesRegex(ValueError, "重复"):
            p.b3.build_workbook(self.t, self.scope[0], BytesIO(changed.getvalue()))
        with self.assertRaisesRegex(ValueError, "重复"):
            p.sheet(changed.getvalue(), header)

    def test_extra_sheet_or_formula(self):
        wb = Workbook()
        wb.active.append(p.b3.COLUMNS)
        wb.create_sheet("extra").sheet_state = "hidden"
        raw = BytesIO()
        wb.save(raw)
        wb.close()
        with self.assertRaises(ValueError):
            p.sheet(raw.getvalue(), p.b3.COLUMNS)
        with self.assertRaises(ValueError):
            self.compare([(*self.a[0][:2], '="健康期"'), *self.a[1:]], self.b)

    def test_mock_titles_allowed_for_rehearsal_only(self):
        for a_title, b_title in [("模拟数据_禁止交付", "result4"), ("模拟数据", "result4"),
                                 ("result1", "Mock-result4")]:
            a = book((*p.b3.COLUMNS, "果实阶段"), self.a, a_title)
            b, info = p.b3.build_workbook(self.t, self.scope[0], BytesIO(a))
            if b_title != "result4":
                b = book(p.b3.COLUMNS, self.b, b_title)
            data = dict(schema="b3-v1", purpose="delivery", approved=False, synthetic=True,
                        protocol_sha256="a"*64, result1_sha256=p.digest(a), rows=self.t)
            self.assertEqual(p.crosscheck(data, self.scope, a, b)["mixed"], info["mixed_with_a3"])
            with self.subTest(a=a_title, b=b_title), self.assertRaisesRegex(ValueError, "模拟"):
                p.crosscheck(dict(data, approved=True, synthetic=False), self.scope, a, b)

    def test_leak_and_config_drift(self):
        for field, value in [("fold", True), ("training_trees",[1]), ("last_fit_week",11),
                             ("threshold_source","outer"), ("a2_sha256","2"*64),
                             ("training_keys_sha256","2"*64), ("common_config_sha256","2"*64),
                             ("residual",True), ("b2_sha256","2"*64), ("scratch_supervision",False)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                p.validate_cards([dict(self.cards[0], **{field:value})]+self.cards[1:], self.docs, GROUPS)

    def test_residual_drift(self):
        self.cards[-1]["b2_sha256"] = "3"*64
        with self.assertRaises(ValueError):
            self.run_bundle()

    def test_both_residual_variants_drift_together_for_one_seed(self):
        for card in self.cards:
            if card["seed"] == 43 and card["fold"] == 2 and card["residual"]:
                card["b2_sha256"] = "6"*64
        with self.assertRaisesRegex(ValueError, "模型种子"):
            self.run_bundle()

    def test_fixed_bank_is_separate_from_model_seed(self):
        for card in self.cards:
            if card["residual"]:
                card.update(bank_seed=29, b2_sha256=str(card["fold"]) * 64)
        self.assertEqual(set(self.run_bundle()), {17, 29, 43})
        for invalid in (17, 43, 29.0, True, None):
            self.cards[-1]["bank_seed"] = invalid
            with self.subTest(seed=invalid), self.assertRaisesRegex(ValueError, "正常库种子"):
                self.run_bundle()

    def test_no_scoring_despite_general_approval(self):
        for schema in ("b3-v1", "b3-paired-v1"):
            for flag in ("scoring_allowed", "evaluation_allowed"):
                with self.assertRaisesRegex(ValueError, "禁止评分"):
                    p.approved(dict(schema=schema, purpose="evaluation", approved=True,
                                    synthetic=False, **{flag: False}), schema, "evaluation")

    def test_nested_restrictions_survive_matching_row_hashes(self):
        doc = self.docs[29]
        for item in (self.cards[-1], doc, doc["truth"][0], doc["predictions"]["no_scratch"][0]):
            for flag, value in (("approved", False), ("synthetic", True), ("scoring_allowed", False),
                                ("evaluation_allowed", False), ("scoring_allowed", 1), ("synthetic", 0)):
                original = item.copy()
                item[flag] = value
                with self.subTest(flag=flag, value=value), self.assertRaisesRegex(ValueError, "禁止评分"):
                    self.run_bundle()
                item.clear()
                item.update(original)

    def test_prediction_cannot_declare_future_inputs(self):
        row = self.docs[17]["predictions"]["full"][0]
        row["input_max_week"] = 3
        self.run_bundle()
        for week in (4, 0, True, 3.0, None):
            row["input_max_week"] = week
            with self.subTest(week=week), self.assertRaisesRegex(ValueError, "依据周"):
                self.run_bundle()

    def test_seed_drift(self):
        self.docs[43]["seed"] = 17
        with self.assertRaises(ValueError):
            self.run_bundle()

    def test_truth_or_scope_drift(self):
        self.docs[29]["truth"].pop()
        with self.assertRaises(ValueError):
            self.run_bundle()

    def test_wrong_prediction_binding(self):
        self.docs[17]["predictions"]["full"][0]["scratch"] = 0
        with self.assertRaises(ValueError):
            self.run_bundle()

    def test_truth_without_approval(self):
        self.docs[17]["truth"][0]["reviewed"] = False
        with self.assertRaises(ValueError):
            self.run_bundle()

    def test_untrusted_bytes(self):
        with self.assertRaises(ValueError):
            p.checked(b'{}',"0"*64)
        for payload in (b'{"x":1,"x":2}', b'{"x":NaN}'):
            with self.assertRaises(ValueError):
                p.checked(payload, p.digest(payload))
        with self.assertRaises(ValueError):
            p.approved(dict(schema="b3-v1", purpose="delivery", approved=False, synthetic=True),
                       "b3-v1","delivery")

    def test_mixed_retained(self):
        result = self.compare(self.a, self.b[::-1])
        self.assertFalse(result["a3_scratch_checked"])
        self.assertEqual([result[k] for k in ("coverage","positive","mixed","pure")], [5,2,1,1])
        self.assertEqual(result["by_stage"], {
            "健康期": dict(positive=1, negative=1),
            "初发期": dict(positive=1, negative=1),
            "发病期": dict(positive=0, negative=1),
        })

    def test_a3_digest_detects_equal_count_swap_in_both_b_sources(self):
        ordered = sorted([r["week"], r["fruit_id"], r["scratch"]] for r in self.t)
        expected = p.digest(json.dumps(ordered, separators=(",", ":")).encode())
        status = self.compare(self.a, self.b, rows=self.t[::-1], a3_scratch_sha256=expected)
        self.assertTrue(status["a3_scratch_checked"])
        swapped = deepcopy(self.t)
        swapped[0]["scratch"], swapped[3]["scratch"] = 0, 1
        b = [self.a[i][:2] for i in (1, 3)]
        self.assertEqual(self.compare(self.a, b, rows=swapped)["by_stage"], status["by_stage"])
        with self.assertRaisesRegex(ValueError, "划痕逐键摘要"):
            self.compare(self.a, b, rows=swapped, a3_scratch_sha256=expected)

    def test_a3_scratch_digest_requires_approved_complete_decisions(self):
        rows = [dict(r, approved=True, synthetic=False, input_max_week=3, auto=r["stage"],
                     review=None) for r in self.t]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "approval.json"
            source = path.with_name("decisions.json")

            def extract(data, *, b2=None, **changes):
                payload = json.dumps(data).encode()
                source.write_bytes(payload)
                grant = dict(schema="a3-delivery-v1", purpose="task1_delivery", approved=True,
                             synthetic=False, a2_sha256="d"*64, b2_sha256="e"*64,
                             decisions_sha256=p.digest(payload), **PINS)
                raw = json.dumps(dict(grant, **changes)).encode()
                path.write_bytes(raw)
                return p.a3_scratch(path, p.digest(raw), source, self.scope, b2=b2)

            proof = extract(rows[::-1])
            self.assertEqual(proof, dict(coverage=5, a3_scratch_sha256=self.compare(
                self.a, self.b)["scratch_sha256"]))
            for change in (dict(approved=False), dict(synthetic=True), dict(input_max_week=4),
                           dict(input_max_week=True), dict(scratch=True), dict(scratch=None),
                           dict(status="review"), dict(delivery_allowed=False), dict(time_verified=False)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    extract([dict(rows[0], **change), *rows[1:]])
            for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], **EXTRA), *rows[1:]]):
                with self.assertRaises(ValueError):
                    extract(invalid)
            for grant in (dict(approved=False), dict(synthetic=True), dict(purpose="other"),
                          dict(delivery_allowed=False), dict(example_only=True),
                          dict(decisions_sha256="0"*64), {"issues.jsonl": "0"*64}):
                with self.subTest(grant=grant), self.assertRaises(ValueError):
                    extract(rows, **grant)

            upstream = path.with_name("b2.json")
            entries = [dict(week=r["week"], fruit_id=r["fruit_id"], scratch=r["scratch"],
                            input_max_week=3, status="ready", synthetic=False, time_verified=True,
                            delivery_allowed=True) for r in self.t]
            upstream.write_bytes(json.dumps(entries).encode())
            pin = p.digest(upstream.read_bytes())
            self.assertEqual(extract(rows[::-1], b2=upstream, b2_sha256=pin), dict(proof, b2_sha256=pin))
            for change in (dict(input_max_week=2), dict(scratch=0)):
                with self.assertRaisesRegex(ValueError, "A3 与 B2"):
                    extract([dict(rows[0], **change), *rows[1:]], b2=upstream, b2_sha256=pin)
            for change in (dict(status="review"), dict(example_only=True), dict(time_verified=1),
                           dict(delivery_allowed=False), dict(input_max_week=4)):
                upstream.write_bytes(json.dumps([dict(entries[0], **change), *entries[1:]]).encode())
                with self.assertRaises(ValueError):
                    p.b2_scratch(upstream, p.digest(upstream.read_bytes()), self.scope)
            with self.assertRaisesRegex(ValueError, "摘要"):
                extract(rows, b2=upstream, b2_sha256=pin)

    def test_pending_handoff_binds_source_decisions_and_actual_workbook(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)

            def store(name, data):
                path = root / name
                raw = json.dumps(data, ensure_ascii=False).encode() + b"\n"
                path.write_bytes(raw)
                return path, p.digest(raw)

            inputs = [dict(week=r["week"], fruit_id=r["fruit_id"], scratch=r["scratch"],
                           status="ready", synthetic=False, input_max_week=3, time_verified=True,
                           delivery_allowed=True) for r in self.t]
            b2 = store("input.json", inputs)
            decisions = [dict(r, approved=True, synthetic=False, input_max_week=3,
                              auto=r["stage"], review=None) for r in self.t]
            decisions[0].update(auto=2, review=0, reason="fixture")
            source, source_pin = store("decisions.json", decisions)
            grant, grant_pin = store("grant.json", dict(PINS, schema="a3-delivery-v1",
                purpose="task1_delivery", approved=True, synthetic=False, a2_sha256="d"*64,
                b2_sha256=b2[1], decisions_sha256=source_pin))
            result1 = root / "result1.xlsx"
            header = (*p.b3.COLUMNS, "果实阶段")
            result1.write_bytes(book(header, [(*self.a[0][:2], p.b3.STAGES[2]), *self.a[1:]]))
            with self.assertRaisesRegex(ValueError, "审定阶段"):
                p.a3_scratch(grant, grant_pin, source, self.scope, b2=b2[0], result1=result1)
            a_raw, b_raw = book(header, self.a), book(p.b3.COLUMNS, self.b)
            result1.write_bytes(a_raw)
            proof = store("proof.json", p.a3_scratch(grant, grant_pin, source, self.scope,
                                                     b2=b2[0], result1=result1))
            receipt = dict(rows=5, corrections=1, sha256=p.digest(a_raw), decisions_sha256=source_pin,
                           approval_sha256=grant_pin, a2_sha256="d"*64, b2_sha256=b2[1])
            out = root / "pending.json"
            with self.assertRaises(ValueError):
                p.prepare_delivery(b2, store("a.json", dict(receipt, corrections=0)),
                                   proof, result1, out, self.scope)
            self.assertFalse(out.exists())
            info = p.prepare_delivery(b2, store("a.json", receipt), proof, result1, out, self.scope)
            pending = p.checked(out.read_bytes(), info["sha256"])
            self.assertIs(pending["approved"], False)
            with self.assertRaisesRegex(ValueError, "经核准"):
                p.b3.run(root, out, info["sha256"], deliver=True, stage_file=result1)
            self.assertFalse((root/"final").exists())
            data = dict(pending, approved=True)
            self.assertTrue(p.crosscheck(data, self.scope, a_raw, b_raw)["a3_scratch_checked"])
            for field in ("sources", "a3_scratch_sha256", "b2_sha256", "a3_check_sha256",
                          "a3_receipt_sha256", "issues_sha256"):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    p.crosscheck({k:v for k,v in data.items() if k != field}, self.scope, a_raw, b_raw)
            altered = dict(data["sources"], b2=data["sources"]["b2"]+" ")
            for change in (dict(schema="b3-v1", rows=inputs), dict(sources=altered),
                           dict(sources=altered, b2_sha256=p.digest(altered["b2"].encode()))):
                with self.assertRaises(ValueError):
                    p.crosscheck(dict(data, **change), self.scope, a_raw, b_raw)

    def test_mixed_missing_or_extra_or_dupe(self):
        for bad in (self.b[:1], self.b+[self.a[2][:2]], self.b*2, self.b+[("week_07","1_99",1)]):
            with self.assertRaises(ValueError):
                self.compare(self.a, bad)

    def test_wrong_a_version_or_keys_or_stage(self):
        with self.assertRaises(ValueError):
            self.compare(self.a, self.b, result1_sha256="0"*64)
        with self.assertRaises(ValueError):
            self.compare(self.a[:-1], self.b)
        with self.assertRaises(ValueError):
            self.compare([self.a[0][:2]+("待定",)] + self.a[1:], self.b)

    def test_formal_handoff_honors_explicit_delivery_limits(self):
        self.compare(self.a, self.b, approved=True)
        for name in ("delivery_allowed", "reviewed", "time_verified"):
            for value in (False, 0, 1, None, "yes"):
                bad = {name: value}
                with self.subTest(name=name, value=value, source="manifest"), self.assertRaises(ValueError):
                    self.compare(self.a, self.b, approved=True, **bad)
                with self.subTest(name=name, value=value, source="decision"), self.assertRaises(ValueError):
                    self.compare(self.a, self.b, approved=True, rows=[dict(self.t[0], **bad), *self.t[1:]])

    def test_explicitly_denied_recovery_is_not_included(self):
        more = self.a + [(EXTRA["week"], EXTRA["fruit_id"], p.b3.STAGES[1])]
        with self.assertRaisesRegex(ValueError, "禁止交付"):
            self.compare(more, self.b + [more[-1][:2]], approved=True,
                         rows=self.t + [dict(EXTRA, scratch=1)], issues_sha256="c"*64,
                         recovered=[dict(EXTRA, delivery_allowed=False)])

    def test_verified_recovery_only(self):
        more = self.a + [(EXTRA["week"], EXTRA["fruit_id"], p.b3.STAGES[1])]
        payload = dict(rows=self.t + [dict(EXTRA, scratch=1)], issues_sha256="c"*64)
        b = self.b + [more[-1][:2]]
        self.assertEqual(self.compare(more, b, recovered=[EXTRA], **payload)["mixed"], 2)
        with self.assertRaises(ValueError):
            self.compare(more,b,recovered=[dict(EXTRA,week="week_08")],**payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)
