"""用合成原件和模拟工作台提交测试回收流程，不读取真实标注。"""
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path

from src.defects.adjudicate import batch_id, check_submission, collect, decode, scratch_focus
from src.defects.review import prepare
from src.defects.test_pilot import fixture, plan_for
from tools.merge import merge


def stamp(n):
    return f"2026-01-01T00:00:0{n}.000Z"


def mock_record(task):
    first = dict(stage="健康期", scratch="无", reason="合成首判", at=stamp(1))
    final = dict(stage="初发期", scratch="有", reason="合成裁决", at=stamp(3))
    return dict(id=task["id"], seen=False, first=first, revealed_at=stamp(2), final=final)


class ReturnTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        rows = fixture()
        index = root / "images.jsonl"
        with index.open("w", encoding="utf8") as stream:
            for i, row in enumerate(rows):
                fruit = f"99_{1 + i // 14}"
                for item in (row, row["primary"], row["secondary"]):
                    item["fruit_id"] = fruit
                if i < 176:
                    if i < 175:
                        row["secondary"]["scratch"] = "有"
                    if i >= 173:
                        row["primary"]["stage"] = "待复核"
                    path = f"附件1/{row['week']}_test/99/{fruit}.jpg"
                    (root / path).parent.mkdir(parents=True, exist_ok=True)
                    (root / path).write_bytes(bytes([i]))
                    stream.write(json.dumps(dict(fruit_id=fruit, week=row["week"],
                                                 path=path, readable=True)) + "\n")
        cls.plan = plan_for(rows)
        exports = []
        for m in "ABCD":
            items = [r[side] for r in rows for field, side in
                     (("owner", "primary"), ("co_review", "secondary")) if r[field] == m]
            file = root / f"{m}.json"
            file.write_text(json.dumps(dict(member=m, rows=items)), encoding="utf8")
            exports.append(file)
        with redirect_stdout(StringIO()):
            merge(exports, root / "merged", cls.plan)
        cls.pilot = root / "merged/pilot.jsonl"
        cls.frozen = cls.pilot.read_bytes()
        cls.manifest = root / "tasks/manifest.json"
        cls.data = prepare(cls.pilot, index, root, cls.manifest.parent, plan=cls.plan, archive=False)
        cls.tasks = {m: [t for t in cls.data["assignments"] if t["reviewer"] == m] for m in "ABCD"}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.inbox = self.root / "inbox"
        self.inbox.mkdir()
        self.submissions = {m: dict(schema="b1-review-v1", batch=self.data["batch"], reviewer=m,
                                    kind="submission", exported_at=stamp(4),
                                    rows=[mock_record(t) for t in tasks])
                            for m, tasks in self.tasks.items()}

    def submit(self, members):
        for m in members:
            (self.inbox / f"{m}.json").write_text(json.dumps(self.submissions[m]), encoding="utf8")

    def collect(self, dest="out"):
        return collect(self.manifest, self.pilot, self.inbox, self.root / dest, self.plan)

    def test_empty_partial_then_complete(self):
        self.assertEqual(self.collect("empty")["awaiting"], 176)
        self.assertFalse((self.root / "empty/final.json").exists())
        self.submit("A")
        partial = self.collect("partial")
        self.assertEqual(partial["received_reviewers"], ["A"])
        self.assertEqual(partial["awaiting"], 132)
        self.assertFalse((self.root / "partial/final.json").exists())
        self.submit("BCD")
        state = self.collect()
        self.assertTrue(state["ready"])
        self.assertEqual(state["resolved"], 176)
        final = decode((self.root / "out/final.json").read_bytes())
        self.assertFalse(final["training_allowed"] or final["independent_agreement"])
        self.assertEqual(Counter(r["source"] for r in final["rows"]),
                         {"final_adjudication": 176, "original_agreement": 104})
        self.assertEqual([r["original"] for r in final["rows"]],
                         [decode(line) for line in self.frozen.splitlines()])
        record = final["rows"][0]
        self.assertEqual(record["review"]["first"]["stage"], "健康期")
        self.assertEqual(record["stage"], "初发期")
        self.assertIsNone(final["rows"][-1]["review"])
        self.assertEqual(self.pilot.read_bytes(), self.frozen)
        with self.assertRaises(FileExistsError):
            self.collect()

    def test_pending_and_reassignment_block_final(self):
        rows = self.submissions["A"]["rows"]
        rows[0] = dict(id=rows[0]["id"], seen=True, reassign_reason="已见参考", at=stamp(1))
        rows[1]["final"]["scratch"] = "待复核"
        self.submit("ABCD")
        state = self.collect()
        self.assertEqual((state["pending"], state["reassign"], state["resolved"]), (1, 1, 174))
        self.assertFalse(state["ready"])
        self.assertFalse((self.root / "out/final.json").exists())
        self.assertEqual(decode((self.root / "out/unresolved.jsonl").read_bytes())["fields"], ["scratch"])
        self.assertEqual(decode((self.root / "out/reassign.jsonl").read_bytes())["id"], rows[0]["id"])

    def create_supplement(self):
        rows = self.submissions["A"]["rows"]
        rows[0] = dict(id=rows[0]["id"], seen=True, reassign_reason="已见参考", at=stamp(1))
        rows[1]["final"]["scratch"] = "待复核"
        self.submit("ABCD")
        sha = hashlib.sha256((self.inbox / "A.json").read_bytes()).hexdigest()
        blocked = self.tasks["A"][0]["excluded"]
        replacement = sorted(set("BCD") - set(blocked))
        self.assertEqual(len(replacement), 1)
        first = dict(stage="健康期", scratch="无", reason="新审查员合成首判", at=stamp(5))
        final = dict(stage="健康期", scratch="有", reason="合成比对", at=stamp(7))
        reassigned = dict(id=rows[0]["id"], kind="reassigned", participants=replacement,
                          submission_sha256=sha, seen=False, first=first, revealed_at=stamp(6), decision=final)
        discussion = dict(id=rows[1]["id"], kind="discussion", participants=["A", "D"],
                          submission_sha256=sha, decision=dict(scratch="无", reason="合成讨论", at=stamp(5)))
        return dict(schema="b1-resolutions-v1", batch=self.data["batch"], rows=[reassigned, discussion])

    def apply_supplement(self, doc, output="out"):
        path = self.root / "supplement.json"
        path.write_text(json.dumps(doc), encoding="utf8")
        return collect(self.manifest, self.pilot, self.inbox, self.root / output, self.plan, resolutions=path)

    def test_supplements_retain_original_decisions(self):
        doc = self.create_supplement()
        partial = self.apply_supplement(dict(doc, rows=doc["rows"][:1]), "partial")
        self.assertEqual((partial["reassign"], partial["pending"], partial["ready"]), (0, 1, False))
        self.assertFalse((self.root / "partial/final.json").exists())
        state = self.apply_supplement(doc)
        self.assertEqual((state["ready"], state["resolved"], state["supplemented"]), (True, 176, 2))
        final = decode((self.root / "out/final.json").read_bytes())
        changed = {r["review"]["id"]: r for r in final["rows"] if "resolution" in r}
        rerated, discussed = [changed[item["id"]] for item in doc["rows"]]
        self.assertEqual(rerated["review"]["reassign_reason"], "已见参考")
        self.assertEqual(rerated["resolution"], doc["rows"][0])
        self.assertEqual(discussed["review"]["final"]["scratch"], "待复核")
        self.assertEqual((discussed["stage"], discussed["scratch"]), ("初发期", "无"))
        self.assertFalse(final["training_allowed"] or final["independent_agreement"])

    def test_reject_ineligible_or_overwriting_supplements(self):
        doc = self.create_supplement()
        bad = [(0, dict(participants=[m])) for m in ["A", *self.tasks["A"][0]["excluded"]]]
        bad.extend([(0, dict(seen=True)), (0, dict(revealed_at=stamp(4))),
                    (1, dict(participants=["B", "B"])), (1, dict(submission_sha256="bad")),
                    (1, dict(id=self.tasks["A"][2]["id"]))])
        for fields in (dict(stage="健康期"), dict(scratch="待复核"), dict(reason=""), dict(at=stamp(1))):
            bad.append((1, dict(decision=dict(doc["rows"][1]["decision"], **fields))))
        for index, update in bad:
            invalid = deepcopy(doc)
            invalid["rows"][index].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.apply_supplement(invalid)
        for invalid in (dict(doc, batch="wrong"), dict(doc, rows=doc["rows"] * 2)):
            with self.assertRaises(ValueError):
                self.apply_supplement(invalid)
        (self.inbox / "A.json").rename(self.root / "held-back.json")
        with self.assertRaisesRegex(ValueError, "尚未收到"):
            self.apply_supplement(doc)
        self.assertFalse((self.root / "out").exists())

    def test_receipt_metrics_separate_sources_and_supplements(self):
        doc = self.create_supplement()
        self.submissions["A"]["rows"][2]["final"]["reason"] = "[AI辅助·测试] 1"
        self.submit("ABCD")
        doc["rows"][0]["submission_sha256"] = doc["rows"][1]["submission_sha256"] = hashlib.sha256(
            (self.inbox / "A.json").read_bytes()).hexdigest()
        self.collect("before")
        self.apply_supplement(doc)
        file = self.root / "out/review_metrics.json"
        self.assertEqual(file.read_bytes(), (self.root / "before/review_metrics.json").read_bytes())
        stats = decode(file.read_bytes())
        self.assertEqual(stats["votes"], 175)
        self.assertEqual(stats["final"]["numeric_only"], 1)
        self.assertEqual(stats["final"]["ai_prefix"], 1)
        self.assertEqual(stats["final"]["scratch"]["待复核"], 1)
        self.assertEqual(stats["changes"]["both"], 175)
        self.assertEqual(stats["stage_revised_from_agreement"], 172)
        self.assertNotIn("fruit_id", file.read_text())

    def test_supplement_requires_evidence(self):
        doc = self.create_supplement()
        self.submit("ABCD")
        for text in ("1", "初发期", "…", "[AI辅助] 1", "无。", "初发期，无", "划痕：有，阶段：健康期",
                     "【AI辅助】[同伴参考] 初 发 期 / 无", "发\u200b病期，无", "１２（３）"):
            invalid = deepcopy(doc)
            invalid["rows"][0]["first"]["reason"] = text
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "可见依据"):
                self.apply_supplement(invalid)
            doc["rows"][1]["decision"]["reason"] = text
            with self.assertRaisesRegex(ValueError, "可见依据"):
                self.apply_supplement(doc)

        self.assertFalse((self.root / "out").exists())

    def test_scratch_subset_includes_both_roles_and_distinguishes_missing(self):
        rows, records = [], {}
        for n, outcome in enumerate(("有", "无", "待复核", None, "改派", "无")):
            fid, w = "1_99", f"week_{n+1:02d}"
            a, b = ("有", "无") if n % 2 == 0 else ("无", "有")
            rows.append(dict(fruit_id=fid, week=w, owner="B" if n % 2 else "A",
                             co_review="A" if n % 2 else "D", primary={"scratch": a},
                             secondary={"scratch": b}))
            if outcome:
                records[fid, w] = dict(seen=outcome == "改派", final={"scratch": outcome})
        rows[-1]["primary"]["scratch"] = "有"
        self.assertEqual(scratch_focus(records, rows), dict(
            total=5, by_role={"primary": 3, "secondary": 2}, after_review={"有": 1, "无": 1},
            pending=1, missing=1, reassign=1))

    def test_invalid_returns(self):
        data = self.submissions["A"]
        def invalid(doc):
            with self.assertRaises(ValueError):
                check_submission(doc, self.data["batch"], self.tasks)

        for changes in (dict(reviewer="B"), dict(batch="other"), dict(kind="progress"),
                        dict(rows=data["rows"][1:]), dict(rows=data["rows"][::-1]), dict(extra="x"),
                        dict(exported_at=stamp(1)), dict(exported_at="2026-02-30T00:00:00.000Z")):
            invalid(dict(data, **changes))
        for changes in (dict(seen=0), dict(id=data["rows"][1]["id"]), dict(revealed_at=stamp(0)),
                        dict(revealed_at=stamp(4)), dict(draft={}), dict(final=None),
                        dict(seen=True, reassign_reason="已见参考", at=stamp(1))):
            doc = deepcopy(data)
            doc["rows"][0].update(changes)
            invalid(doc)
        for field in ("first", "final"):
            for changes in (dict(stage="可疑"), dict(scratch=True), dict(reason=" \t"),
                            dict(reason="\u200b"), dict(at="not a timestamp")):
                doc = deepcopy(data)
                doc["rows"][0][field].update(changes)
                invalid(doc)
        with self.assertRaises(ValueError):
            decode(b'{"seen":true,"seen":false}')

    def test_duplicate_return_and_tampered_inputs(self):
        self.submit("A")
        (self.inbox / "copy.json").write_bytes((self.inbox / "A.json").read_bytes())
        with self.assertRaises(ValueError):
            self.collect()
        self.assertFalse((self.root / "out").exists())
        alt = self.root / "changed.jsonl"
        alt.write_bytes(self.frozen + b" ")
        with self.assertRaisesRegex(ValueError, "版本"):
            collect(self.manifest, alt, self.inbox, self.root / "bad", self.plan)
        changed = deepcopy(self.data)
        item = changed["assignments"][0]
        item["reviewer"] = item["excluded"][0]
        fake = self.root / "changed.json"
        fake.write_text(json.dumps(changed), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "批次"):
            collect(fake, self.pilot, self.inbox, self.root / "bad", self.plan)
        changed["batch"] = batch_id(changed["pilot_sha256"], changed["assignments"])
        fake.write_text(json.dumps(changed), encoding="utf8")
        (self.root / "dispatch.json").write_text(json.dumps(dict(batch=changed["batch"], extra_exclusions=[])))
        with self.assertRaisesRegex(ValueError, "复核人冲突"):
            collect(fake, self.pilot, self.inbox, self.root / "bad", self.plan)


if __name__ == "__main__":
    unittest.main()
