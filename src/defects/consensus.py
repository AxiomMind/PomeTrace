"""合并 B 的人工判读与两份 AI 判读。只输出人工已覆盖的第一批照片。"""
import argparse
import json
from collections import Counter
from pathlib import Path

from .pilot import LABELS

ROOT = Path(__file__).resolve().parents[2]


def key(row):
    return row["fruit_id"], row["week"]


def assignments(plan):
    roles = {}
    for row in plan:
        if not row["co_review"] or "B" not in (row["owner"], row["co_review"]):
            continue
        k = key(row)
        if k in roles or row["owner"] == row["co_review"]:
            raise ValueError("首轮协议主键重复或分工冲突")
        roles[k] = "主标" if row["owner"] == "B" else "复标"
    if Counter(roles.values()) != {"主标": 70, "复标": 70}:
        raise ValueError("请核对 B 第一批的主标、复标分工")
    return roles


def index(data, roles):
    if data["member"] != "B" or not data["rows"]:
        raise ValueError("请提供成员 B 的非空判读文件")
    items = {}
    for row in data["rows"]:
        k = key(row)
        if k in items or k not in roles or row.get("role") != roles[k]:
            raise ValueError(f"主键重复、超出首轮或角色不符 {k}")
        for field, labels in LABELS.items():
            if row.get(field) not in (*labels, "待复核"):
                raise ValueError(f"缺失或无效的 {field} 标签 {k}")
        items[k] = row
    return items


def combine(human, ai1, ai2, roles):
    h, left, right = (index(data, roles) for data in (human, ai1, ai2))
    if not h.keys() <= left.keys() & right.keys():
        raise ValueError("人工记录未被两份 AI 文件完整覆盖")
    audit = []
    counts = {field: Counter() for field in LABELS}
    changed = Counter()
    for k, original in h.items():
        result = dict(original)
        edits = []
        for field in LABELS:
            a, b = left[k][field], right[k][field]
            if a == b:
                counts[field]["ai_equal"] += 1
                if a != original[field]:
                    result[field] = a
                    edits.append(field)
            counts[field][result[field]] += 1
        if edits:
            changed.update(edits)
            changed["images"] += 1
            changed["both"] += int(len(edits) == 2)
        audit.append(dict(human=original, ai1=left[k], ai2=right[k], merged=result, changed=edits))

    output = {"member": "B", "source": "人工与两份 AI 逐项合并", "rows": [r["merged"] for r in audit]}
    summary = {
        "images": len(h),
        "primary": sum(roles[k] == "主标" for k in h),
        "secondary": sum(roles[k] == "复标" for k in h),
        "without_human": len(roles) - len(h),
        "changed_images": changed["images"],
        "changed_both": changed["both"],
    }
    for field, labels in LABELS.items():
        summary[field] = {
            "ai_equal": counts[field]["ai_equal"],
            "changed": changed[field],
            "distribution": {label: counts[field][label] for label in (*labels, "待复核")},
        }
    return output, audit, summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("human", "ai1", "ai2"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--out", required=True, type=Path, help="新的本地私有目录")
    args = cli.parse_args()
    if args.ai1.samefile(args.ai2):
        cli.error("两份 AI 判读不能指向同一文件")
    plan = (ROOT / "protocol/labels_template.jsonl").read_text(encoding="utf8")
    roles = assignments(json.loads(line) for line in plan.splitlines())
    inputs = [json.loads(p.read_text(encoding="utf-8-sig")) for p in (args.human, args.ai1, args.ai2)]
    output, audit, summary = combine(*inputs, roles)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("B.json", output), ("audit.json", audit), ("summary.json", summary)):
        (args.out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
