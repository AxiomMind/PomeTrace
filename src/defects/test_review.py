"""使用合成记录验证复核目录和补标隔离。"""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from .review import build
from .test_pilot import fixture


class ReviewTest(unittest.TestCase):
    def test_review(self):
        rows = fixture()
        for r in rows:
            for item in (r, r["primary"], r["secondary"]):
                item["fruit_id"] = item["fruit_id"].replace("mock", "99_")
        rows[0]["secondary"] = {}
        rows[1]["primary"]["stage"] = "待复核"
        rows[2]["secondary"]["scratch"] = "有"
        rows[3]["primary"].update(stage="发病期", scratch="有")
        rows[4]["primary"].update(stage="初发期")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "review"
            (root / "附件1").mkdir()
            images = []
            for i, r in enumerate(rows[:5]):
                path = f"附件1/{i}.jpg"
                (root / path).write_bytes(bytes([i]))
                images.append(dict(fruit_id=r["fruit_id"], week=r["week"], readable=True, path=path))
            build(rows, images, root, out)
            with self.assertRaises(FileExistsError):
                build(rows, images, root, out)
            for who in "AB":
                folder = out / "待补或重判" / who
                content = (folder / "清单.csv").read_text(encoding="utf-8-sig")
                self.assertNotIn("健康期", content)
                self.assertNotIn("私有备注", content)
                self.assertEqual(len(list(folder.glob("*.jpg"))), 1)
            with (out / "分歧清单.csv").open(encoding="utf-8-sig") as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), 3)
            self.assertEqual(records[0]["阶段跨两级"], "是")
            self.assertEqual((out / records[0]["照片"]).read_bytes(), bytes([3]))
            page = (out / "首轮验收.html").read_text(encoding="utf8")
            self.assertNotIn("私有备注", page)
            self.assertNotIn("/*DATA*/", page)
            self.assertNotIn("week_01", page)
            data = json.loads(page.split("const {stats,cases} = ")[1].split(";")[0])
            self.assertEqual(len(data["cases"]), 3)
            self.assertEqual(data["stats"]["joint"]["pending"], 1)


if __name__ == "__main__":
    unittest.main()
