"""使用合成记录检查分配、历史排除与个人离线包，不创建实际裁决。"""
import base64
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from src.defects.review import assign, prepare, category, exclusions
from src.defects.test_pilot import fixture, plan_for
from tools.merge import merge


class ReviewTest(unittest.TestCase):
    def test_balanced_matching(self):
        blocked = {i: set("ABCD"[i % 4] + "BCDA"[i % 4]) for i in range(176)}
        blocked[0].add("C")
        assigned = assign(blocked, blocked, 17)
        self.assertEqual(Counter(assigned.values()), dict.fromkeys("ABCD", 44))
        self.assertEqual(assigned[0], "D")
        self.assertEqual(assigned, assign(reversed(list(blocked)), blocked, 17))
        for k, m in assigned.items():
            self.assertNotIn(m, blocked[k])
        blocked[0].add("D")
        with self.assertRaises(ValueError):
            assign(blocked, blocked, 17)

    def test_unbalanced_fallback(self):
        blocked = {k: set("ABC") for k in range(5)}
        self.assertEqual(set(assign(blocked, blocked, 17).values()), {"D"})
        self.assertEqual(category(dict(stage="pending", scratch="disagree")), "阶段待复核、划痕分歧")

    def test_pack_and_history(self):
        rows = fixture()
        for i, row in enumerate(rows):
            for item in (row, row["primary"], row["secondary"]):
                item["fruit_id"] = f"90_{1+i//14}"
        rows[0]["primary"].update(stage="待复核", scratch="有")
        rows[1]["primary"].update(stage="待复核")
        rows[14]["secondary"]["stage"] = "发病期"
        rows[28]["secondary"]["scratch"] = "有"
        rows[42]["primary"].update(stage="发病期", scratch="有")
        plan = plan_for(rows)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exports = []
            for m in "ABCD":
                records = [r[side] for r in rows for field, side in
                           (("owner", "primary"), ("co_review", "secondary")) if r[field] == m]
                file = root / f"{m}.json"
                data = dict(member=m, rows=records)
                if m == "C":
                    data["peer_viewed"] = ["90_1@week_01"]
                file.write_text(json.dumps(data), encoding="utf8")
                exports.append(file)
            merge(exports, root / "merged", plan)
            pilot = root / "merged/pilot.jsonl"
            frozen = pilot.read_bytes()
            index = root / "index.jsonl"
            with index.open("w", encoding="utf8") as stream:
                for i in (0, 1, 14, 28, 42):
                    r = plan[i]
                    path = f"附件1/{r['week']}_test/90/{r['fruit_id']}.jpg"
                    (root / path).parent.mkdir(parents=True, exist_ok=True)
                    (root / path).write_bytes(bytes([i]))
                    stream.write(json.dumps(dict(**r, path=path, readable=True)) + "\n")
            extra = [dict(member="D", fruit_id="90_1", week="week_02")]
            out = root / "tasks"
            manifest = prepare(pilot, index, root, out, extra=extra, plan=plan)
            tasks = manifest["assignments"]
            self.assertEqual(len(tasks), 5)
            self.assertEqual(len({t["id"] for t in tasks}), 5)
            self.assertEqual(next(t["reviewer"] for t in tasks if t["week"] == "week_02"), "C")
            self.assertEqual(next(t["reviewer"] for t in tasks if
                                  t["fruit_id"] == "90_1" and t["week"] == "week_01"), "D")
            for t in tasks:
                self.assertNotIn(t["reviewer"], t["excluded"])
                self.assertTrue((out / t["path"]).is_file())
            for m in "ABCD":
                own = [t for t in tasks if t["reviewer"] == m]
                with ZipFile(out / f"B1-{m}.zip") as z:
                    self.assertIsNone(z.testzip())
                    self.assertEqual(len(z.namelist()), 2 + len(own))
                    html = z.read(f"B1-{m}/index.html").decode()
                for private in ("私有备注", "90_1", "week_", "/*DATA*/", "fruit_id"):
                    self.assertNotIn(private, html)
                data = json.loads(html.split("const {batch,reviewer,cases} = ")[1].split(";")[0])
                self.assertEqual(data["batch"], manifest["batch"])
                self.assertEqual(data["reviewer"], m)
                self.assertEqual([c["id"] for c in data["cases"]], [t["id"] for t in own])
                for entry in data["cases"]:
                    self.assertEqual(len(json.loads(base64.b64decode(entry["votes"]))), 2)
            self.assertEqual(frozen, pilot.read_bytes())
            with self.assertRaises(FileExistsError):
                prepare(pilot, index, root, out, plan=plan)
            with self.assertRaises(ValueError):
                prepare(pilot, index, root, root / "test", plan=plan, extra=[dict(extra[0], week="week_13X")])

    def test_viewer_on_unassigned_photo_remains_excluded(self):
        rows = fixture()[:1]
        plan = plan_for(rows) + [dict(fruit_id="outside", week="week_02", owner="A", co_review=None)]
        sources = {m: dict(metadata=dict(member=m), sha256=m) for m in "ABCD"}
        rows[0]["provenance"] = dict(primary=dict(sha256="A"), secondary=dict(sha256="B"))
        sources["C"]["metadata"]["ai_viewed"] = ["mock0@week_01 "]
        sources["D"]["metadata"]["peer_viewed"] = ["mock0@week_01", "outside@week_02"]
        with self.assertRaisesRegex(ValueError, "查看历史"):
            exclusions(rows, sources, [], plan=plan)
        sources["C"]["metadata"]["ai_viewed"] = ["mock0@week_01"]
        blocked = exclusions(rows, sources, [], plan=plan)
        self.assertEqual(blocked, {("mock0", "week_01"): set("ABCD")})
        with self.assertRaisesRegex(ValueError, "找不到"):
            assign(blocked, blocked, 17)

    def test_incomplete_sources(self):
        with self.assertRaises(ValueError):
            exclusions([], {}, [])


if __name__ == "__main__":
    unittest.main()
