"""Only generated fixture keys; never read the competition input."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.vision.a3_delivery import decisions, release, sha


class DeliveryTests(unittest.TestCase):
    def test_time_and_review(self):
        row = dict(week="week_09", fruit_id="2_8000", auto=1, review=0, reason="verified",
                   approved=True, scratch=1, synthetic=False, input_max_week=9)
        keys = {("week_09", "2_8000")}
        self.assertEqual(decisions([row], keys)[0][-1], "健康期")
        for patch in (dict(input_max_week=10), dict(reason=" "), dict(auto=True),
                      dict(approved=False), dict(scratch=None), dict(synthetic=True)):
            with self.assertRaises(ValueError):
                decisions([dict(row, **patch)], keys)
        for bad in ([], [row,row]):
            with self.assertRaises(ValueError):
                decisions(bad, keys)

    def test_temporary_delivery(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "protocol"
            folder.mkdir()
            rows = [dict(week=f"week_{i%14+1:02}", fruit_id=f"1_{90000+i}",
                         auto=i%3, review=None, approved=True, synthetic=False,
                         scratch=i%2, input_max_week=1, issue="解码失败") for i in range(2659)]
            grant = dict(schema="a3-delivery-v1", purpose="task1_delivery",
                         synthetic=False, approved=True, a2_sha256="a"*64, b2_sha256="b"*64)
            for name, items in [("labels_template.jsonl", rows[:-3]), ("issues.jsonl", rows[-3:])]:
                raw = "\n".join(json.dumps(r) for r in items).encode()
                (folder / name).write_bytes(raw)
                grant[name] = sha(raw)
            src = root / "decisions.json"
            src.write_bytes(json.dumps(rows[:-3]).encode())
            grant["decisions_sha256"] = sha(src.read_bytes())
            approval = root / "grant.json"
            approval.write_bytes(json.dumps(grant).encode())
            with self.assertRaises(ValueError):
                release(root, approval, "0"*64, src)
            pin = sha(approval.read_bytes())
            result = release(root, approval, pin, src)
            self.assertEqual(result["rows"], 2656)
            with self.assertRaises(FileExistsError):
                release(root, approval, pin, src)
            self.assertEqual(result["sha256"], sha((root/"final/result1.xlsx").read_bytes()))
