"""合并 B 的人工判读与两份 AI 判读。只输出人工已覆盖的第一批照片。"""
import argparse
import json
from collections import Counter
from pathlib import Path

from .provenance import (LABELS, check_original, check_underived, declarations,
                         key, marker, prediction, protocol, unique_fields)


def assignments(plan=None):
    roles = {}
    for k, (owner, reviewer) in protocol(plan).items():
        if reviewer and "B" in (owner, reviewer):
            roles[k] = "主标" if owner == "B" else "复标"
    if Counter(roles.values()) != {"主标": 70, "复标": 70}:
        raise ValueError("请核对 B 第一批的主标、复标分工")
    return roles


def index(data, roles):
    if data["member"] != "B" or not data["rows"]:
        raise ValueError("请提供成员 B 的非空判读文件")
    items = {}
    for row in data["rows"]:
        k = key(row)
        if k in items or k not in roles or row.get("role") != roles[k] or row.get("member", "B") != "B":
            raise ValueError(f"主键重复、超出首轮或角色不符 {k}")
        for field, labels in LABELS.items():
            if row.get(field) not in (*labels, "待复核"):
                raise ValueError(f"缺失或无效的 {field} 标签 {k}")
        items[k] = row
    return items


def ai_identity(data):
    """拒绝派生物和无法区分的来源。来源声明不能证明两次预测真正独立。"""
    check_underived(data)
    declarations_seen = declarations(data)
    if not any(prediction(v) for v in declarations_seen):
        raise ValueError("AI 文件缺少明确预测声明")
    for row in data["rows"]:
        check_underived(row)
        declarations_seen.extend(declarations(row))
    if any(v in ("independentmanual", "人工独立", "manual", "aiassisted",
                 "ai辅助", "peerreferenced", "同伴参考", "aiandpeer") for v in declarations_seen):
        raise ValueError("AI 原件缺少明确预测声明或混入人工来源")
    # 支持早期带有具体来源的 AI 初判文件和新版显式 ai_id。
    identity = marker(data.get("ai_id", data.get("source", "")))
    if identity in ("", "ai", "ai初判", "ai预测", "aiprediction", "aionly"):
        raise ValueError("请核实 AI 来源并提供可区分的 ai_id")
    return identity


def same_predictions(left, right, keys):
    """按人工所覆盖的任务比较判断与备注，拦截改名、重排、另加元数据的复制件。"""
    def vote(row):
        return row["stage"], row["scratch"], str(row.get("note", "")).strip()
    return all(vote(left[k]) == vote(right[k]) for k in keys)


def combine(human, ai1, ai2, roles):
    check_original(human)
    for row in human["rows"]:
        check_original(row)
    h, left, right = (index(data, roles) for data in (human, ai1, ai2))
    if not h.keys() <= left.keys() & right.keys():
        raise ValueError("人工记录未被两份 AI 文件完整覆盖")
    if ai_identity(ai1) == ai_identity(ai2) or same_predictions(left, right, h):
        raise ValueError("两份 AI 来源相同或判读内容重复，请核实独立原件")
    audit = []
    counts = {field: Counter() for field in LABELS}
    changed = Counter()
    for k, original in h.items():
        # 文件级与逐行都标记，拆出单行或重包后仍能识别。完整原件另存审计记录。
        result = dict(original, source="ai_consensus", source_type="ai_consensus")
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

    output = {"member": "B", "source": "人工与两份 AI 逐项合并", "source_type": "ai_consensus",
              "rows": [r["merged"] for r in audit]}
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
    if args.ai1.samefile(args.ai2) or any(args.human.samefile(ai) for ai in (args.ai1, args.ai2)):
        cli.error("人工与两份 AI 判读不能指向同一文件")
    roles = assignments()
    inputs = [json.loads(p.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)
              for p in (args.human, args.ai1, args.ai2)]
    output, audit, summary = combine(*inputs, roles)
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {name: {k: v for k, v in data.items() if k != "rows"}
                for name, data in zip(("human", "ai1", "ai2"), inputs)}
    for name, data in (("B.json", output), ("audit.json", audit), ("sources.json", metadata),
                       ("summary.json", summary)):
        (args.out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
