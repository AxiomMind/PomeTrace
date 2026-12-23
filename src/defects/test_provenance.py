"""来源、分工与防误用回归，只使用合成首轮数据。"""
import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from src.defects.pilot import render, summarize
from src.defects.provenance import classify
from src.defects.test_pilot import fixture, plan_for
from tools.merge import merge


class SourceTest(unittest.TestCase):
    def setUp(self):
        self.rows = fixture()
        self.plan = plan_for(self.rows)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def save(self, data, name="test.json"):
        path = self.root / name
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8-sig")
        return path

    def test_private_source_history_and_unknown(self):
        records = [self.rows[i]["primary"] for i in range(3)]
        records[0].update(ai_seen=True, peer_seen=True, first_independent=None)
        records[1].update(peer_seen=False)
        records[2].update(first_independent=None)
        meta = dict(member="A", review_version="私有版本", source="independent_manual",
                    ai_viewed=["mock0@week_01"], peer_viewed=["mock0@week_01", "mock0@week_02"])
        path = self.save(dict(meta, rows=records))
        out = self.root / "private"
        with redirect_stdout(StringIO()):
            merge([path], out, self.plan)
        source = json.loads((out / "sources.json").read_text(encoding="utf8"))["A"]
        self.assertEqual(source["metadata"], meta)
        self.assertEqual(source["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        pilot = [json.loads(s) for s in (out / "pilot.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual([r["primary"] for r in pilot[:3]], records)
        self.assertEqual(pilot[0]["provenance"]["primary"]["kind"], "ai_and_peer")
        self.assertTrue(pilot[1]["provenance"]["primary"]["peer_viewed"])
        self.assertFalse(pilot[1]["provenance"]["primary"]["peer_seen"])
        stats = summarize(pilot, self.plan)
        self.assertEqual(stats["provenance"]["peer_viewed"], 2)
        self.assertEqual(stats["provenance"]["peer_seen"], 1)
        self.assertEqual(stats["provenance"]["kinds"]["unknown"], 2)
        self.assertEqual(stats["independent"]["pairs"], 0)
        for private in ("私有版本", "私有备注", "mock", "week_", source["sha256"]):
            self.assertNotIn(private, render(stats) + json.dumps(stats, ensure_ascii=False))
        with self.assertRaises(FileExistsError):
            merge([path], out, self.plan)

    def test_independent_subset_requires_both_declarations(self):
        for row in self.rows[:5]:
            for side in ("primary", "secondary"):
                row[side]["source"] = "independent_manual"
        self.rows[1]["primary"].update(stage="待复核", scratch="有")
        self.rows[2]["secondary"].update(ai_seen=True)
        self.rows[3]["primary"].update(peer_seen=True)
        self.rows[4]["secondary"].update(peer_viewed=True)
        stats = summarize(self.rows, self.plan)
        self.assertEqual(stats["stage"]["valid"], 279)
        self.assertEqual(stats["scratch"]["valid"], 280)
        strict = stats["independent"]
        self.assertEqual(strict["pairs"], 2)
        self.assertEqual(strict["stage"]["valid"], 1)
        self.assertEqual(strict["scratch"]["valid"], 2)
        self.assertEqual(strict["scratch"]["rate"], .5)
        kinds = stats["provenance"]["kinds"]
        self.assertEqual(kinds["ai_assisted"], 1)
        self.assertEqual(kinds["peer_referenced"], 1)
        self.assertEqual(kinds["unknown"], 551)
        self.assertEqual(classify({"source": "manual"}, {}), "unknown")

    def test_document_and_row_claims_are_checked_together(self):
        files = {}
        for m in "ABCD":
            records = [r[side] for r in self.rows for field, side in
                       (("owner", "primary"), ("co_review", "secondary")) if r[field] == m]
            files[m] = self.save(dict(member=m, rows=records, source="independent_manual"), m + ".json")
        base = json.loads(files["A"].read_bytes())
        conflicts = [dict(kind="ai_assisted"), dict(record_type="peer_referenced"),
                     dict(source_type="unknown"), dict(first_independent=False), dict(first_independent=None)]
        for i, field in enumerate(conflicts):
            for level in ("file", "record"):
                doc = dict(base)
                if level == "file":
                    doc.update(field)
                else:
                    doc["rows"] = [dict(r, **field) for r in base["rows"]]
                out = self.root / f"{level}-{i}"
                self.save(doc, "A.json")
                with redirect_stdout(StringIO()):
                    merge(files.values(), out, self.plan)
                pilot = [json.loads(line) for line in (out / "pilot.jsonl").read_bytes().splitlines()]
                stats = summarize(pilot, self.plan)
                self.assertEqual(stats["independent"]["pairs"], 140)
                if i in (0, 1):
                    self.assertEqual(stats["provenance"]["kinds"][next(iter(field.values()))], 140)
        for field in ("source", "source_type", "kind", "record_type"):
            self.assertEqual(classify({field: "independent_manual"}, {}), "independent_manual")
        self.assertEqual(classify({"source": "independent_manual"}, {"kind": "peer_referenced"}),
                         "peer_referenced")

    def test_invalid_viewed_keys_stop_collection(self):
        valid = "mock0@week_01"
        for field in ("ai_viewed", "peer_viewed"):
            for tokens in ([valid + " "], ["wrong@week_01"], ["mock0@week_15"], [valid, valid],
                           ["mock0"], [valid + "@1"], [None], [1], valid, False, None):
                file = self.save(dict(member="A", rows=[], **{field: tokens}))
                with self.subTest(field=field, tokens=tokens), self.assertRaisesRegex(ValueError, "查看历史"):
                    merge([file], self.root / "bad", self.plan)
        self.assertFalse((self.root / "bad").exists())
        file.write_text('{"member":"A","rows":[],"ai_viewed":["bad"],"ai_viewed":[]}', encoding="utf8")
        with self.assertRaisesRegex(ValueError, "重复 JSON"):
            merge([file], self.root / "bad", self.plan)

    def test_reject_derived_file_or_repackaged_row(self):
        row = self.rows[0]["primary"]
        for marker in (dict(source="人工与两份 AI 逐项合并"), dict(source_type="ai_consensus"),
                       dict(source="final_adjudication"), dict(source="最终裁决"), dict(source="AI-2"),
                       dict(source="Codex AI 初判，未经人工审定"), dict(kind="AI初判"),
                       dict(record_type="ＡＩ初判"), dict(schema="b1-review-v1")):
            for export in (dict(member="A", rows=[row], **marker),
                           dict(member="A", rows=[dict(row, **marker)])):
                with self.subTest(marker=marker), self.assertRaises(ValueError):
                    merge([self.save(export)], self.root / "bad", self.plan)
                self.assertFalse((self.root / "bad").exists())

    def test_reject_unplanned_keys_and_role_swaps(self):
        row = self.rows[0]["primary"]
        for records in ([row, row], [dict(row, fruit_id="outside")], [dict(row, week="week_99")],
                        [dict(row, role="复标")], [dict(row, member="B")], [dict(row, ai_seen="无")]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                merge([self.save(dict(member="A", rows=records))], self.root / "bad", self.plan)
        file = self.save(dict(member="A", rows=[row]))
        with self.assertRaises(ValueError):
            merge([file, file], self.root / "bad", self.plan)
        with self.assertRaises(ValueError):
            merge([file], self.root / "bad", self.plan + self.plan[:1])

    def test_batch_shape_cannot_replace_frozen_keys(self):
        # 每颗仍有 14 周、每人仍有 70+70，仅改果实或整体轮换成员。
        replaced = fixture()
        for r in replaced[:14]:
            for rec in (r, r["primary"], r["secondary"]):
                rec["fruit_id"] = "outside"
        with self.assertRaises(ValueError):
            summarize(replaced, self.plan)
        for r in self.rows:
            r["owner"], r["co_review"] = r["co_review"], r["owner"]
        with self.assertRaises(ValueError):
            summarize(self.rows, self.plan)

    def test_reject_changed_source_after_merge(self):
        self.rows[0]["provenance"] = {"primary": {"kind": "independent_manual"}}
        with self.assertRaises(ValueError):
            summarize(self.rows, self.plan)
        self.rows[0]["provenance"] = {"primary": {"member": "B"}}
        with self.assertRaises(ValueError):
            summarize(self.rows, self.plan)
        for i in range(2):
            self.rows[i]["provenance"] = {"primary": {"sha256": str(i) * 64}}
        with self.assertRaises(ValueError):
            summarize(self.rows, self.plan)
        self.rows[1].pop("provenance")
        self.rows[0]["primary"]["source"] = "ai_consensus"
        with self.assertRaises(ValueError):
            summarize(self.rows, self.plan)


if __name__ == "__main__":
    unittest.main()
