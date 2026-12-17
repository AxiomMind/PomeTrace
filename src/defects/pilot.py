"""只分析 tools/merge.py 生成的首轮 pilot.jsonl，保留两个独立判读维度。"""
import argparse
import json
from collections import Counter
from pathlib import Path

LABELS = {"stage": ("健康期", "初发期", "发病期"), "scratch": ("无", "有")}
MEMBERS = tuple("ABCD")
ROLES = {"primary": ("owner", "主标"), "secondary": ("co_review", "复标")}


def validate(rows):
    """拒绝误用全量清单、配对错位、重号和协议不符的导出。允许缺标。"""
    pairs = {}
    keys = set()
    for row in rows:
        fruit, week = row["fruit_id"], row["week"]
        key = fruit, week
        pair = row["owner"], row["co_review"]
        if (key in keys or pairs.setdefault(fruit, pair) != pair or
                pair[0] == pair[1] or not set(pair) <= set(MEMBERS)):
            raise ValueError("首轮主键重复或分工错误，请检查 pilot.jsonl")
        keys.add(key)
        for side, (_, role) in ROLES.items():
            record = row[side]
            if record == {}:
                continue
            if (record["fruit_id"], record["week"], record["role"]) != (*key, role):
                raise ValueError("主标或复标记录错位")
            for field, labels in LABELS.items():
                if record.get(field) not in (*labels, "待复核", None):
                    raise ValueError(f"{field} 标签无效")
    expected = {(fruit, f"week_{i:02d}") for fruit in pairs for i in range(1, 15)}
    if keys != expected or any(Counter(p[i] for p in pairs.values()) !=
                               dict.fromkeys(MEMBERS, 5) for i in range(2)):
        raise ValueError("第一批应有 20 颗果实、每颗 14 周，每人主标和复标各 5 颗")


def agreement(rows, field):
    labels = LABELS[field]
    matrix = {a: dict.fromkeys(labels, 0) for a in labels}
    missing = pending = 0
    for row in rows:
        a, b = (row[side].get(field) for side in ROLES)
        if a is None or b is None:
            missing += 1
        elif "待复核" in (a, b):
            pending += 1
        else:
            matrix[a][b] += 1
    valid = len(rows) - missing - pending
    same = sum(matrix[a][a] for a in labels)
    return dict(valid=valid, missing=missing, pending=pending, agree=same,
                disagree=valid - same, rate=same / valid if valid else None, matrix=matrix)


def summarize(rows):
    validate(rows)
    progress = {m: dict.fromkeys(ROLES, 0) for m in MEMBERS}
    for row in rows:
        for side, (member, _) in ROLES.items():
            if all(row[side].get(f) for f in LABELS):
                progress[row[member]][side] += 1
    return {"images": len(rows), "progress": progress,
            **{f: agreement(rows, f) for f in LABELS}}


def render(stats):
    lines = ["# B1 首轮双人判读", "", "两项均填写才计入进度，待复核也算已填。",
             "", "|成员|主标|复标|", "|---|---:|---:|"]
    for member, p in stats["progress"].items():
        lines.append(f"|{member}|{p['primary']}/70|{p['secondary']}/70|")
    if any(s["missing"] for s in (stats["stage"], stats["scratch"])):
        lines += ["", "**仍有缺标，以下仅用于进度核对。**"]
    lines += ["", "两项独立统计。任一方未填计缺标，其余含待复核的配对单列。"
              "一致率为一致数除以双方均明确判断的配对数。行是主标，列是复标，双方地位相同。"]
    for field, title in (("stage", "病害阶段"), ("scratch", "浅层划痕")):
        s = stats[field]
        rate = "NA" if s["rate"] is None else f"{s['rate']:.2%}"
        labels = LABELS[field]
        matrix = s["matrix"]
        lines += ["", f"## {title}", "",
                  f"一致率 {rate}（{s['agree']}/{s['valid']}），分歧 {s['disagree']} 对，"
                  f"待复核 {s['pending']} 对，缺标 {s['missing']} 对。", "",
                  "|主标 / 复标|" + "|".join(labels) + "|主标有效数|",
                  "|---|" + "---:|" * (len(labels) + 1)]
        for a, counts in matrix.items():
            cells = "|".join(str(n) for n in counts.values())
            lines.append(f"|{a}|{cells}|{sum(counts.values())}|")
        totals = "|".join(str(sum(matrix[a][b] for a in labels)) for b in labels)
        lines.append(f"|复标有效数|{totals}|{s['valid']}|")
    return "\n".join(lines) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot", type=Path, help="合并目录中的 pilot.jsonl")
    args = cli.parse_args()
    rows = [json.loads(line) for line in args.pilot.read_text(encoding="utf-8-sig").splitlines()]
    stats = summarize(rows)
    report = render(stats)
    out = args.pilot.parent / "b1"
    out.mkdir(exist_ok=False)
    (out / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (out / "summary.md").write_text(report, encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
