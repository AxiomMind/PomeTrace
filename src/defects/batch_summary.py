"""核对已冻结的第二批主标快照，只输出不含样本键的汇总。"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .provenance import KINDS, LABELS, MEMBERS, TEMPLATE, check_record, key, protocol


def require(condition, why):
    if not condition:
        raise ValueError(why)


def pinned(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, "输入摘要不符")
    return data


def unique(pairs):
    item = dict(pairs)
    require(len(item) == len(pairs), "JSON 重复字段")
    return item


def digest(items):
    raw = json.dumps(items, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def assignments(manifest, plan):
    require(manifest["training_allowed"] is False and set(manifest["members"]) == set(MEMBERS),
            "必须使用四人主标专用清单")
    jobs, photos = {}, set()
    for member, task in manifest["members"].items():
        items = task["items"]
        require(items and task["member"] == member and task["batch"] == manifest["batch"]
                and digest(items) == task["task_sha256"] == manifest["task_hashes"][member],
                "任务清单不一致")
        for item in items:
            k = key(item)
            require(k not in jobs and plan.get(k) == (member, None)
                    and re.fullmatch(r"week_(0[1-9]|10)", k[1]), "重复、试标或超出分工范围")
            photo = item["sha256"]
            require(re.fullmatch("[a-f0-9]{64}", photo) and photo not in photos, "照片摘要无效或重复")
            photos.add(photo)
            jobs[k] = member, item
    return jobs


def flags(row, old):
    source, note = row["source_type"], row["note"]
    require(source in KINDS and isinstance(note, str), "来源或备注无效")
    require(all(row[f] is not None for f in LABELS), "缺少标签")
    changed = [f for f in LABELS if old is not None and old[f] != row[f]]
    action = "new" if old is None else ("changed" if changed else "kept")
    require(row["prior_action"] == action, "历史更改声明不符")
    pending = [f for f in LABELS if row[f] == "待复核"]
    issues = pending.copy()
    if source == "unknown":
        issues.append("source_type")
    if changed:
        issues.append("prior_change")
    if "[AI辅助" in note and source not in ("ai_assisted", "ai_and_peer"):
        issues.append("ai_marker")
    if "[对照他人标注]" in note and source not in ("peer_referenced", "ai_and_peer"):
        issues.append("peer_marker")
    return pending, changed, issues


def summarize(manifest, records, plan):
    jobs = assignments(manifest, plan)
    submissions, fruits = {}, set()
    counts = {k: Counter() for k in ("stage", "scratch", "source_type", "pending",
                                     "prior_changes", "screened_by_source")}
    flagged = screened = 0
    for record in records:
        row = record["primary"]
        k = key(row)
        require(k in jobs, "重复或未分发的回件")
        member, item = jobs.pop(k)
        check_record(row, member, "主标")
        require(record["member"] == member and record["batch"] == manifest["batch"]
                and record["training_allowed"] is False and record["image_sha256"] == item["sha256"]
                and record["task_sha256"] == manifest["task_hashes"][member], "回件与分发不符")
        receipt = record["submission_sha256"]
        require(re.fullmatch("[a-f0-9]{64}", receipt)
                and submissions.setdefault(member, receipt) == receipt, "混入其他版本")
        old = item["prior"]
        old_hash = manifest["c_previous_export_sha256"] if old is not None else None
        require(record["prior"] == old and record["prior_sha256"] == old_hash, "历史来源不符")
        pending, changed, issues = flags(row, old)
        require(issues == record["flags"], "待核项不符")
        fruits.add(k[0])
        for name in ("stage", "scratch", "source_type"):
            counts[name][row[name]] += 1
        if pending:
            counts["pending"]["+".join(pending)] += 1
        if changed:
            counts["prior_changes"]["+".join(changed)] += 1
        if issues:
            flagged += 1
        elif row["stage"] == "健康期" and row["scratch"] == "无":
            screened += 1
            counts["screened_by_source"][row["source_type"]] += 1
    require(not jobs and len(set(submissions.values())) == len(MEMBERS), "缺交或多人共用交卷")
    received = sum(counts["stage"].values())
    return dict(received=received, fruits=len(fruits), flagged=flagged, unflagged=received - flagged,
                screened=screened, source_self_reported=True, adjudicated=False,
                normal_bank_created=False, training_allowed=False, **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "records"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    args = parser.parse_args()
    manifest = json.loads(pinned(args.manifest, args.manifest_sha256), object_pairs_hook=unique)
    pinned(TEMPLATE, manifest["protocol_sha256"])
    raw = pinned(args.records, args.records_sha256)
    rows = (json.loads(line, object_pairs_hook=unique) for line in raw.splitlines())
    print(json.dumps(summarize(manifest, rows, protocol()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
