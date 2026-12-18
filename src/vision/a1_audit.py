"""首轮 A 成员标注和冻结清单的离线核对。标准输出只列汇总计数。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from .plan import TAGS, from_protocol, read_json, verify

ROOT = Path(__file__).resolve().parents[2]


def pilot_counts(protocol, labels):
    def key(row):
        return row["fruit_id"] + "@" + row["week"]

    expected = {key(r): "主标" if r["owner"] == "A" else "复标"
                for r in protocol if r["co_review"] and "A" in (r["owner"], r["co_review"])}
    rows = labels["rows"]
    if (labels["member"] != "A" or not expected or len(rows) != len(expected)
            or {key(r) for r in rows} != expected.keys()):
        raise ValueError("请提供 A 首轮的完整导出，检查重复、遗漏和额外记录")
    stages = ("健康期", "初发期", "发病期", "待复核")
    scratches = ("有", "无", "待复核")
    for r in rows:
        if (r["role"] != expected[key(r)] or r["stage"] not in stages
                or r["scratch"] not in scratches):
            raise ValueError("分工或标签值与协议不符")

    def viewed(field):
        # 顶层查看历史包含确认后查看的情况。不能用它改写原判来源。
        if field not in labels:
            return None
        keys = labels[field]
        if not isinstance(keys, list) or not set(keys) <= expected.keys():
            raise ValueError("查看历史含非首轮记录")
        return len(set(keys))

    roles = Counter(expected.values())
    stage = Counter(r["stage"] for r in rows)
    scratch = Counter(r["scratch"] for r in rows)
    return dict(
        total=len(rows), primary=roles["主标"], secondary=roles["复标"],
        resolved=sum(r["stage"] != "待复核" and r["scratch"] != "待复核" for r in rows),
        stage={k: stage[k] for k in stages}, scratch={k: scratch[k] for k in scratches},
        ai_seen_true=sum(r.get("ai_seen") is True for r in rows),
        peer_seen_true=sum(r.get("peer_seen") is True for r in rows),
        ai_viewed=viewed("ai_viewed"), peer_viewed=viewed("peer_viewed"),
        first_independent_recorded=sum(bool(r.get("first_independent")) for r in rows),
    )


def mask_counts(frozen):
    items = frozen["items"]
    support = {k for k, v in items.items() if v["role"] == "support"}
    evaluation = {k for k, v in items.items() if v["role"] == "evaluation"}

    def coverage(keys):
        return dict(n=len(keys), tags={t: sum(t in items[k]["tags"] for k in keys) for t in TAGS})

    folds, seen = [], Counter()
    for i, split in enumerate(frozen["folds"], 1):
        refs, queries = split["support"], split["evaluation"]
        if (not refs or not queries or not set(refs) <= support or not set(queries) <= evaluation
                or len(set(refs)) != len(refs)
                or {items[k]["tree"] for k in refs} & {items[k]["tree"] for k in queries}):
            raise ValueError("支持集或验收集角色错误、重复或有树交叉")
        seen.update(queries)
        folds.append(dict(fold=i, support=len(refs), evaluation=len(queries),
                          tags=coverage(queries)["tags"]))
    if seen != Counter(evaluation):
        raise ValueError("每张验收图必须且只能计入一次")
    return dict(total=len(items), support=coverage(support),
                evaluation=coverage(evaluation), folds=folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--labels", type=Path, default=ROOT / "local/annotations/A_pilot.json")
    parser.add_argument("--version", default="a1")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.version):
        parser.error("--version 必须是 local 下的单个目录名")
    out = ROOT / "local" / args.version
    protocol = (ROOT / "protocol/labels_template.jsonl").read_text(encoding="utf8")
    with args.labels.open(encoding="utf-8-sig") as stream:
        pilot = pilot_counts(map(json.loads, protocol.splitlines()), json.load(stream))
    plan = read_json(out / "plan.json")
    if plan != from_protocol(ROOT, seed=plan["seed"], per_tree=plan["per_tree"]):
        raise ValueError("抽样与本地协议不一致")
    masks = mask_counts(verify(out, args.data))
    print(json.dumps(dict(pilot=pilot, masks=masks), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
