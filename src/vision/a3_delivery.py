"""Task 1 workbook from separately approved decisions. No inference or scoring."""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from openpyxl import Workbook

from .a3_sheet_check import HEADER, ROOT, STAGES, scope, verify


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON field")
    return dict(items)


def decisions(rows, expected):
    remaining = set(expected)
    result = []
    for row in rows:
        key = row["week"], row["fruit_id"]
        week = int(key[0][-2:])
        if (key not in remaining or row["approved"] is not True or row["synthetic"] is not False
                or type(row["input_max_week"]) is not int or not 1 <= row["input_max_week"] <= week
                or type(row["scratch"]) is not int or row["scratch"] not in (0, 1)):
            raise ValueError("unexpected, unapproved or future input")
        remaining.remove(key)
        auto, review = row["auto"], row["review"]
        if type(auto) is not int or auto not in range(3):
            raise ValueError("invalid automatic stage")
        if review is not None and (type(review) is not int or review not in range(3)
                                   or not isinstance(row["reason"], str) or not row["reason"].strip()):
            raise ValueError("invalid or undocumented correction")
        result.append((*key, STAGES[auto if review is None else review]))
    if remaining:
        raise ValueError("missing decisions")
    return sorted(result)


def release(root, manifest, independent_sha256, source):
    raw = manifest.read_bytes()
    if sha(raw) != independent_sha256:
        raise ValueError("approval digest mismatch")
    grant = json.loads(raw, object_pairs_hook=unique)
    if (grant["schema"] != "a3-delivery-v1" or grant["purpose"] != "task1_delivery"
            or grant["approved"] is not True or grant["synthetic"] is not False):
        raise ValueError("no approved delivery")
    folder = root / "protocol"
    for name in ("labels_template.jsonl", "issues.jsonl"):
        if sha((folder / name).read_bytes()) != grant[name]:
            raise ValueError("protocol changed")
    for field in ("a2_sha256", "b2_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", grant[field]):
            raise ValueError("missing upstream identity")
    payload = source.read_bytes()
    if sha(payload) != grant["decisions_sha256"]:
        raise ValueError("decision digest mismatch")
    keys = scope(folder)
    rows = decisions(json.loads(payload, object_pairs_hook=unique), keys)
    book = Workbook()
    book.active.title = "result1"
    book.active.append(HEADER)
    for row in rows:
        book.active.append(row)
    stream = BytesIO()
    book.save(stream)
    output = stream.getvalue()
    verify(output, keys)
    final = root / "final"
    if final.is_symlink() or final.resolve() != final.absolute():
        raise ValueError("redirected output")
    final.mkdir(exist_ok=True)
    target = final / "result1.xlsx"
    with TemporaryDirectory(dir=final) as tmp:
        stage = Path(tmp) / "result1.xlsx"
        stage.write_bytes(output)
        if sha(stage.read_bytes()) != sha(output):
            raise OSError("readback failed")
        if os.name == "nt":
            stage.rename(target)  # Windows refuses replacement
        else:
            target.hardlink_to(stage)  # exclusive creation on POSIX
    return dict(rows=len(rows), sha256=sha(output), decisions_sha256=sha(payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--decisions", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(release(ROOT, args.approval, args.sha256, args.decisions)))
