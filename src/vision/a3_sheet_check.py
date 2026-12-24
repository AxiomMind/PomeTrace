"""In-memory workbook compatibility check. No inference or scoring."""
import json
import re
from io import BytesIO

from openpyxl import Workbook, load_workbook

from .a3 import ROOT, STAGES

HEADER = ("周数", "果实编号", "果实阶段")


def scope(directory):
    def keys(name, damaged=False):
        seen = set()
        for line in (directory / name).read_bytes().splitlines():
            row = json.loads(line)
            if damaged and not row["issue"].startswith("解码失败"):
                continue
            k = row["week"], row["fruit_id"]
            if (not re.fullmatch(r"week_(0[1-9]|1[0-4])", k[0])
                    or not re.fullmatch(r"(10|[1-9])_[1-9][0-9]*", k[1]) or k in seen):
                raise ValueError("invalid or duplicate key")
            seen.add(k)
        return seen

    valid = keys("labels_template.jsonl")
    excluded = keys("issues.jsonl", True)
    if len(valid) != 2656 or len(excluded) != 3 or valid & excluded:
        raise ValueError("source scope changed; verify recovery before updating")
    return valid


def mock_bytes(keys):
    book = Workbook()
    sheet = book.active
    sheet.title = "模拟数据_禁止交付"
    sheet.append(HEADER)
    for i, key in enumerate(sorted(keys)):
        sheet.append((*key, STAGES[i % 3]))
    stream = BytesIO()
    book.save(stream)
    return stream.getvalue()


def verify(raw, expected):
    book = load_workbook(BytesIO(raw), read_only=True, data_only=False)
    try:
        if len(book.sheetnames) != 1 or not book.active or book.active.sheet_state != "visible":
            raise ValueError("expected one visible sheet")
        book.active.reset_dimensions()
        rows = book.active.values
        if next(rows, None) != HEADER:
            raise ValueError("incorrect header")
        remaining = set(expected)
        for row in rows:
            if len(row) != 3 or row[:2] not in remaining or row[2] not in STAGES:
                raise ValueError("unexpected key, duplicate or invalid stage")
            remaining.remove(row[:2])
        if remaining:
            raise ValueError("missing rows")
        return len(expected)
    finally:
        book.close()


if __name__ == "__main__":
    valid = scope(ROOT / "protocol")
    print("Mock stages, verified rows:", verify(mock_bytes(valid), valid))
