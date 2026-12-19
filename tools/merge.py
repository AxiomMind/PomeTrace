"""python tools/merge.py A.json B.json C.json D.json --out local/review_01
单人进度也能核对。每位成员使用一份确认过的完整导出，所有输出仅供组内核查。
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.defects.provenance import (LABELS, check_record, evidence, key, protocol,
                                    read_export)


def state(pair):
    if not all(t.get(field) for t in pair for field in LABELS):
        return "缺标"
    if any(t[field] == "待复核" for t in pair for field in LABELS):
        return "待复核"
    if len(pair) == 1:
        return "已填"
    return "分歧" if any(pair[0][field] != pair[1][field] for field in LABELS) else "双人一致"


def merge(files, out, plan=None):
    lookup = protocol(plan)
    entries, sources, origins = {}, {}, {}
    for path in files:
        records, source, history = read_export(path, lookup, with_history=True)
        member = source["metadata"]["member"]
        if member in sources:
            raise ValueError(f"成员 {member} 重复，请只提交一份原始导出")
        sources[member] = source
        for record in records:
            k = key(record)
            if k not in lookup or member not in lookup[k] or (member, k) in entries:
                raise ValueError(f"协议外主键、分工或重复项错误 {member} {k}")
            check_record(record, member, "主标" if lookup[k][0] == member else "复标")
            origins[member, k] = evidence(record, source, history)
            entries[member, k] = record

    rows = []
    for k, (owner, reviewer) in lookup.items():
        a = entries.get((owner, k), {})
        b = entries.get((reviewer, k), {})
        provenance = {"primary": origins.get((owner, k), {}),
                      "secondary": origins.get((reviewer, k), {})}
        rows.append(dict(fruit_id=k[0], week=k[1], owner=owner, co_review=reviewer,
                         primary=a, secondary=b, provenance=provenance,
                         status=state([a, b] if reviewer else [a])))
    subsets = {"all": rows, "pilot": [r for r in rows if r["co_review"]],
               "review": [r for r in rows if r["status"] in ("待复核", "分歧")],
               "missing": [r for r in rows if r["status"] == "缺标"]}
    out.mkdir(parents=True, exist_ok=False)
    (out / "sources.json").write_text(json.dumps(sources, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf8")
    for name, records in subsets.items():
        with (out / (name + ".jsonl")).open("x", encoding="utf8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(records), dict(Counter(r["status"] for r in records)))
    print("原件摘要与文件级元数据保存在私有 sources.json。分歧及疑难项需复核。")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", type=Path, nargs="+")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    merge(args.files, args.out)


if __name__ == "__main__":
    main()
