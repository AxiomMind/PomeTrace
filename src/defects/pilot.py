"""分析 tools/merge.py 生成的首轮 pilot.jsonl，分别统计阶段和划痕。"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.defects.provenance import (KINDS, LABELS, MEMBERS, ROLES, check_original,
                                    check_record, key, protocol, reclassify)

TITLES = {"stage": "病害阶段", "scratch": "浅层划痕"}


def validate(rows, plan=None):
    """逐键匹配冻结首轮。记录可缺，分工清单不能缺或被等量替换。"""
    expected = {k: pair for k, pair in protocol(plan).items() if pair[1]}
    pairs, keys, digests = {}, set(), {}
    for row in rows:
        k = key(row)
        check_original(row)
        pair = row.get("owner"), row.get("co_review")
        if (k in keys or expected.get(k) != pair or pairs.setdefault(k[0], pair) != pair):
            raise ValueError("首轮主键重复、协议外照片或分工错误")
        keys.add(k)
        provenance = row.get("provenance", {})
        if not isinstance(provenance, dict):
            raise ValueError("来源信息格式错误")
        for side, (field, role) in ROLES.items():
            record = row.get(side)
            if record == {}:
                continue
            if key(record) != k:
                raise ValueError("主标或复标记录错位")
            member = row[field]
            check_record(record, member, role)
            info = provenance.get(side, {})
            if not isinstance(info, dict) or info.get("member", member) != member:
                raise ValueError("原件成员与分工不一致")
            kind = reclassify(record, info)
            if info.get("kind", kind) != kind:
                raise ValueError("来源分类与原始证据不一致")
            if "sha256" in info and digests.setdefault(member, info["sha256"]) != info["sha256"]:
                raise ValueError("同一成员混用多个原始版本")
    full = {(fruit, f"week_{i:02d}") for fruit in pairs for i in range(1, 15)}
    if keys != expected.keys() or keys != full or any(
            Counter(p[i] for p in pairs.values()) != dict.fromkeys(MEMBERS, 5) for i in range(2)):
        raise ValueError("第一批应有 20 颗果实、每颗 14 周，每人主标和复标各 5 颗")


def status(row, field):
    a, b = (row[side].get(field) for side in ROLES)
    if a is None or b is None:
        return "missing"
    if "待复核" in (a, b):
        return "pending"
    return "agree" if a == b else "disagree"


def agreement(rows, field):
    """按主标、复标顺序统计，使用整数边际积计算未加权 Cohen's kappa。"""
    labels = LABELS[field]
    matrix = {a: dict.fromkeys(labels, 0) for a in labels}
    counts = Counter()
    for row in rows:
        state = status(row, field)
        counts[state] += 1
        if state in ("agree", "disagree"):
            matrix[row["primary"][field]][row["secondary"][field]] += 1
    valid = counts["agree"] + counts["disagree"]
    same = counts["agree"]
    products = sum(sum(matrix[k].values()) * sum(matrix[j][k] for j in labels) for k in labels)
    denominator = valid**2 - products
    return dict(valid=valid, missing=counts["missing"], pending=counts["pending"], agree=same,
                disagree=counts["disagree"], rate=same / valid if valid else None,
                expected=products / valid**2 if valid else None,
                kappa=(valid * same - products) / denominator if denominator else None,
                matrix=matrix)


def summarize(rows, plan=None):
    validate(rows, plan)
    strict = []
    kinds = dict.fromkeys(KINDS, 0)
    flags = dict.fromkeys(("ai_seen", "peer_seen", "ai_viewed", "peer_viewed"), 0)
    progress = {m: dict.fromkeys(ROLES, 0) for m in MEMBERS}
    groups = defaultdict(list)
    cross = Counter()
    for row in rows:
        groups[row["owner"] + row["co_review"]].append(row)
        eligible = True
        for side, (member, _) in ROLES.items():
            info = row.get("provenance", {}).get(side, {})
            kind = reclassify(row[side], info)
            if row[side]:
                kinds[kind] += 1
                for flag in flags:
                    if info.get(flag) or row[side].get(flag):
                        flags[flag] += 1
            if kind != "independent_manual":
                eligible = False
            if all(row[side].get(f) for f in LABELS):
                progress[row[member]][side] += 1
        if eligible:
            strict.append(row)
        cross[status(row, "stage"), status(row, "scratch")] += 1
    # 同一张图可能一项缺标、另一项有分歧。总分歧必须按图片去重。
    complete = sum(n for states, n in cross.items() if set(states) <= {"agree", "disagree"})
    joint = dict(complete=complete, agree_both=cross["agree", "agree"],
                 stage_only=cross["disagree", "agree"], scratch_only=cross["agree", "disagree"],
                 disagree_both=cross["disagree", "disagree"],
                 any_disagreement=sum(n for states, n in cross.items() if "disagree" in states),
                 disagree_pending=cross["disagree", "pending"] + cross["pending", "disagree"],
                 review=sum(n for states, n in cross.items() if {"disagree", "pending"}.intersection(states)),
                 missing=sum(n for states, n in cross.items() if "missing" in states),
                 pending=sum(n for states, n in cross.items() if "pending" in states))
    by_pair = {k: {f: agreement(group, f) for f in LABELS} for k, group in sorted(groups.items())}
    independent = {"pairs": len(strict), **{f: agreement(strict, f) for f in LABELS}}
    return {"provenance": {"kinds": kinds, **flags}, "independent": independent,
            "images": len(rows), "progress": progress, "joint": joint, "by_pair": by_pair,
            **{f: agreement(rows, f) for f in LABELS}}


def percent(value):
    return "NA" if value is None else f"{value:.2%}"


def kappa(value):
    return "NA" if value is None else f"{value:.4f}"


def render(stats):
    joint = stats["joint"]
    lines = ["# B1 首轮双人判读", "",
             f"共 {stats['images']} 张，两项均可比较 {joint['complete']} 张。"
             f"至少一项明确分歧 {joint['any_disagreement']} 张，"
             f"含缺标 {joint['missing']} 张，含待复核 {joint['pending']} 张。"
             f"分歧与待复核重叠 {joint['disagree_pending']} 张，合计需讨论 {joint['review']} 张。",
             "", f"两项均可比较的照片中，两项一致 {joint['agree_both']} 张，"
             f"只在阶段上不同 {joint['stage_only']} 张，只在划痕上不同 {joint['scratch_only']} 张，"
             f"两项都不同 {joint['disagree_both']} 张。", "",
             "两项均填写才计入进度，待复核也算已填。", "",
             "|成员|主标|复标|", "|---|---:|---:|"]
    for member, p in stats["progress"].items():
        lines.append(f"|{member}|{p['primary']}/70|{p['secondary']}/70|")
    origin, independent = stats["provenance"], stats["independent"]
    counts = origin["kinds"]
    lines += ["", "## 原始来源与独立子集", "",
              f"已收 {sum(counts.values())} 条。明确独立人工 {counts['independent_manual']}，"
              f"仅标记 AI 辅助 {counts['ai_assisted']}，仅标记同伴参考 {counts['peer_referenced']}，"
              f"两者均标记 {counts['ai_and_peer']}，来源或独立性未确认 {counts['unknown']}。",
              f"AI 查看历史覆盖 {origin['ai_viewed']} 条，同伴查看历史覆盖 {origin['peer_viewed']} 条。"
              "历史可能包含提交后的查看，不能证明作答顺序。",
              "", f"双方都明确声明独立且没有参考记录的配对共 {independent['pairs']} 张。"]
    for field, title in TITLES.items():
        s = independent[field]
        lines.append(f"- {title}有效 {s['valid']} 对，一致率 {percent(s['rate'])}，κ = {kappa(s['kappa'])}。")
    lines += ["", "以下各项为现有导出的描述性统计，包含辅助判读及来源未确认记录。"
              "两项独立统计。任一方未填计缺标，其余含待复核的配对单列。"
              "一致率仅使用双方都明确的配对。混淆矩阵行是主标，列是复标，双方地位相同。"
              "κ 为未加权 Cohen’s κ。无有效配对或期望一致率为 1 时，κ 记为 NA。"]
    for field, title in TITLES.items():
        s = stats[field]
        labels = LABELS[field]
        matrix = s["matrix"]
        lines += ["", f"## {title}", "",
                  f"一致率 {percent(s['rate'])}（{s['agree']}/{s['valid']}），"
                  f"期望一致率 {percent(s['expected'])}，κ = {kappa(s['kappa'])}。"
                  f"分歧 {s['disagree']} 对，待复核 {s['pending']} 对，缺标 {s['missing']} 对。", "",
                  "|主标 / 复标|" + "|".join(labels) + "|主标有效数|",
                  "|---|" + "---:|" * (len(labels) + 1)]
        for a, counts in matrix.items():
            cells = "|".join(str(n) for n in counts.values())
            lines.append(f"|{a}|{cells}|{sum(counts.values())}|")
        totals = "|".join(str(sum(matrix[a][b] for a in labels)) for b in labels)
        lines.append(f"|复标有效数|{totals}|{s['valid']}|")
    lines += ["", "## 固定成员组合", "", "总体按主标和复标两个角色合并计数。各组合判读不同果实，不据此给成员排名。", "",
              "|主标 → 复标|阶段一致 / 有效|阶段一致率|阶段 κ|划痕一致 / 有效|划痕一致率|划痕 κ|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for pair, scores in stats["by_pair"].items():
        row = [f"{pair[0]} → {pair[1]}"]
        for field in LABELS:
            s = scores[field]
            row.extend([f"{s['agree']}/{s['valid']}", percent(s["rate"]), kappa(s["kappa"])])
        lines.append("|" + "|".join(row) + "|")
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
