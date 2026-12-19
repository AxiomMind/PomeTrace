"""仅在组内核验第 2 版复核提交。审核合格且全员裁决明确后才另存 final.json。

摘要核对批次和内容，不能证明操作者身份。收件时仍需经私有渠道确认提交人。
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from .pilot import status, summarize
from .provenance import LABELS, MEMBERS, key


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def batch_id(pilot_sha256, assignments):
    """绑定原件摘要、任务顺序、复核人、排除信息和图片摘要。"""
    raw = json.dumps([pilot_sha256, assignments], ensure_ascii=False, sort_keys=True,
                     separators=(",", ":")).encode()
    return "B1-" + digest(raw)[:20]


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "JSON 存在重复字段")
    return result


def decode(raw):
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)


def fields(obj, names):
    require(isinstance(obj, dict) and obj.keys() == set(names.split()), "缺少必需字段或存在未授权字段")


def check_manifest(manifest, pilot, plan=None):
    from .review import exclusions

    raw = pilot.read_bytes()
    data = decode(manifest.read_bytes())
    fields(data, "schema batch pilot_sha256 assignments")
    tasks = data["assignments"]
    require(data["schema"] == "b1-assign-v1" and isinstance(tasks, list), "任务清单格式错误")
    require(digest(raw) == data["pilot_sha256"], "汇总文件与任务清单不属同一版本")
    require(data["batch"] == batch_id(data["pilot_sha256"], tasks), "批次号与任务清单不符")
    rows = [decode(line) for line in raw.splitlines()]
    counts = summarize(rows, plan)["joint"]
    require((counts["missing"], counts["review"], counts["agree_both"]) == (0, 176, 104),
            "只接受第 2 版完整的 280 张首轮记录和 176 张复核任务")
    expected = {key(r): r for r in rows if any(status(r, f) in ("pending", "disagree") for f in LABELS)}
    sources = decode(pilot.with_name("sources.json").read_bytes())
    dispatch = decode(manifest.with_name("dispatch.json").read_bytes())
    require(dispatch["batch"] == data["batch"], "分发记录批次不符")
    blocked = exclusions(rows, sources, dispatch["extra_exclusions"])
    by_member = {m: [] for m in MEMBERS}
    ids = set()
    root = manifest.parent.resolve()
    for task in tasks:
        fields(task, "id fruit_id week reviewer excluded path sha256")
        k = key(task)
        row = expected.pop(k, None)
        require(row is not None, "任务主键重复或不在本轮待复核清单中")
        rid, member, excluded = task["id"], task["reviewer"], task["excluded"]
        require(isinstance(rid, str) and re.fullmatch(r"R-[A-F0-9]{12}", rid) and rid not in ids,
                "任务编号无效或重复")
        ids.add(rid)
        require(excluded == sorted(blocked[k]) and member in MEMBERS and member not in excluded,
                "复核人冲突或排除清单无效")
        require(task["path"] in [f"{member}/photos/{rid}{ext}" for ext in (".jpg", ".jpeg", ".png")],
                "任务图片路径与编号不符")
        file = (root / task["path"]).resolve()
        require(file.is_relative_to(root) and file.is_file() and digest(file.read_bytes()) == task["sha256"],
                f"{rid} 图片丢失、越界或摘要不符")
        by_member[member].append(task)
    require(not expected and all(by_member.values()), "清单缺少任务或参与成员")
    return data, rows, by_member


def timestamp(value):
    """与工作台 Date.toISOString() 一致，禁止无时区或无效日历日期。"""
    require(isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", value),
            "时间必须为毫秒精度 UTC")
    return datetime.fromisoformat(value[:-1] + "+00:00")


def reason(text):
    require(isinstance(text, str) and 0 < len(text.encode("utf-16-le")) <= 4000
            and any(c.isprintable() and not c.isspace() for c in text), "复核依据或改派原因无效")


def vote(item):
    fields(item, "stage scratch reason at")
    for name, labels in LABELS.items():
        require(item[name] in (*labels, "待复核"), "判读标签无效")
    reason(item["reason"])
    return timestamp(item["at"])


def check_submission(doc, batch, by_member):
    fields(doc, "schema batch reviewer kind exported_at rows")
    member = doc["reviewer"]
    require(doc["schema"] == "b1-review-v1" and doc["kind"] == "submission",
            "仅接收工作台导出的提交文件，进度备份不能交卷")
    require(doc["batch"] == batch and member in MEMBERS, "提交批次或复核人不符")
    exported = timestamp(doc["exported_at"])
    tasks = by_member[member]
    require(isinstance(doc["rows"], list) and len(doc["rows"]) == len(tasks), "提交任务数量不符")
    for task, row in zip(tasks, doc["rows"]):
        require(isinstance(row, dict) and row.get("id") == task["id"], "任务编号、顺序或复核人不符")
        if row.get("seen") is True:
            fields(row, "id seen reassign_reason at")
            reason(row["reassign_reason"])
            require(timestamp(row["at"]) <= exported, "改派晚于提交时间")
        else:
            fields(row, "id seen first revealed_at final")
            require(row["seen"] is False, "缺少复核员本人未见参考声明")
            require(vote(row["first"]) <= timestamp(row["revealed_at"]) <= vote(row["final"]) <= exported,
                    "首判、查看、裁决和提交的时间顺序错误")


def evidence(text):
    """忽略工作台的来源前缀，仅检测明显占位，不能自动认定证据充分。"""
    return re.sub(r"^\s*\[AI辅助[^\]]*\]\s*", "", text).strip()


def placeholder(text):
    value = evidence(text)
    return not any(c.isalpha() for c in value) or value in {
        "健康", "健康期", "初发", "初发期", "发病", "发病期", "有", "无", "待复核"
    }


def receipt_metrics(submissions, rows):
    """按原提交统计，补件不追改本次快照。只输出可汇总的计数。"""
    original = {key(row): row for row in rows}
    votes = [(k, v) for k, v in submissions.items() if not v["seen"]]
    changes = Counter()
    for k, vote_row in votes:
        changed = [name for name in LABELS if vote_row["first"][name] != vote_row["final"][name]]
        changes.update(changed)
        changes["both"] += len(changed) == 2
        changes["any"] += bool(changed)
    summary = dict(votes=len(votes), changes={k: changes[k] for k in (*LABELS, "both", "any")})
    for phase in ("first", "final"):
        reasons = [r[phase]["reason"] for _, r in votes]
        summary[phase] = dict(
            numeric_only=sum(evidence(t).isdecimal() for t in reasons),
            ai_prefix=sum(t.lstrip().startswith("[AI辅助") for t in reasons))
        for field, choices in LABELS.items():
            counts = Counter(r[phase][field] for _, r in votes)
            summary[phase][field] = {v: counts[v] for v in (*choices, "待复核")}
    # 两项分别裁决。统计首轮该字段一致、但复核者给出另一明确值的数量。
    for field, choices in LABELS.items():
        summary[field + "_revised_from_agreement"] = sum(
            original[k]["primary"][field] == original[k]["secondary"][field] in choices
            and r["final"][field] in choices and original[k]["primary"][field] != r["final"][field]
            for k, r in votes)
    return summary


def check_resolutions(doc, data, submissions, files):
    """补件绑定真人原始提交，仅接收原裁决待定字段或已申请改派的整张图。"""
    fields(doc, "schema batch rows")
    require(doc["schema"] == "b1-resolutions-v1" and doc["batch"] == data["batch"]
            and isinstance(doc["rows"], list) and doc["rows"], "补件批次、类型或记录数错误")
    tasks = {t["id"]: t for t in data["assignments"]}
    accepted = {}
    for item in doc["rows"]:
        require(isinstance(item, dict) and isinstance(item.get("id"), str)
                and item["id"] in tasks, "补件编号无效")
        task = tasks[item["id"]]
        k = key(task)
        require(k not in accepted and k in submissions, "补件重复或尚未收到原复核员提交")
        review = submissions[k]
        reassigned = review["seen"]
        fields(item, "id kind participants submission_sha256 decision" +
               (" seen first revealed_at" if reassigned else ""))
        receipt = files[task["reviewer"]]
        require(item["submission_sha256"] == receipt["sha256"], "补件与收件版本不匹配")
        people = item["participants"]
        require(isinstance(people, list) and all(p in MEMBERS for p in people)
                and len(people) == len(set(people)), "参与成员重复或无效")
        earliest = timestamp(receipt["exported_at"])
        if reassigned:
            require(item["kind"] == "reassigned" and len(people) == 1 and item["seen"] is False
                    and people[0] != task["reviewer"] and people[0] not in task["excluded"],
                    "改派复核员已参与原判、见过参考或未声明独立")
            revealed = timestamp(item["revealed_at"])
            require(earliest <= vote(item["first"]) <= revealed, "改派首判或展开时间错误")
            earliest = revealed
            needed = list(LABELS)
        else:
            require(item["kind"] == "discussion" and len(people) >= 2, "小组讨论须记录至少两名参与人")
            needed = [f for f in LABELS if review["final"][f] == "待复核"]
            require(needed, "已明确的裁决不能通过补件改写")
        decision = item["decision"]
        fields(decision, "at reason " + " ".join(needed))
        require(all(decision[f] in LABELS[f] for f in needed), "补充裁决只接受待定项的明确取值")
        reason(decision["reason"])
        require(not placeholder(decision["reason"]), "补件须记录可见依据，不能只填数字或标签")
        require(timestamp(decision["at"]) >= earliest, "补充裁决时间早于原提交或展开时间")
        accepted[k] = item
    return accepted


def collect(manifest, pilot, inbox, out, plan=None, *, resolutions=None):
    """允许零至四份提交，不接收部分交卷，任何错误均在创建输出目录前报告。"""
    data, rows, by_member = check_manifest(manifest, pilot, plan)
    tasks = data["assignments"]
    submissions, files = {}, {}
    for path in sorted(inbox.iterdir()):
        if path.suffix.lower() != ".json" or path.name.startswith("._"):
            continue
        require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 4 * 1024 * 1024,
                "回收文件类型或大小无效")
        raw = path.read_bytes()
        doc = decode(raw)
        check_submission(doc, data["batch"], by_member)
        member = doc["reviewer"]
        require(member not in files, "同一成员重复提交，请先私下确认版本")
        files[member] = {"sha256": digest(raw), "exported_at": doc["exported_at"]}
        for task, record in zip(by_member[member], doc["rows"]):
            submissions[key(task)] = dict(record, reviewer=member)

    supplements = {}
    if resolutions is not None:
        raw = resolutions.read_bytes()
        supplements = check_resolutions(decode(raw), data, submissions, files)
        supplement_sha = digest(raw)
    reassign, pending, waiting = [], [], []
    for task in tasks:
        if key(task) in supplements:
            continue
        item = submissions.get(key(task))
        if item is None:
            waiting.append(task["id"])
        elif item["seen"]:
            reassign.append(dict(task, request=item))
        else:
            unclear = [f for f in LABELS if item["final"][f] == "待复核"]
            if unclear:
                pending.append(dict(task, fields=unclear, review=item))
    ready = not (reassign or pending or waiting)
    state = dict(batch=data["batch"], assigned=len(tasks), received=len(submissions),
                 received_reviewers=sorted(files), missing_reviewers=sorted(set(MEMBERS) - files.keys()),
                 resolved=len(submissions) - len(reassign) - len(pending), pending=len(pending),
                 reassign=len(reassign), awaiting=len(waiting), ready=ready, receipts=files)
    if supplements:
        state.update(supplemented=len(supplements), resolutions_sha256=supplement_sha)
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, items in (("reassign", reassign), ("unresolved", pending)):
        with (out / f"{name}.jsonl").open("x", encoding="utf8") as stream:
            for item in items:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    if ready:
        final = []
        for row in rows:
            review = submissions.get(key(row))
            decision = review.get("final", {}) if review else row["primary"]
            extra = supplements.get(key(row))
            if extra:
                decision = {**decision, **extra["decision"]}
            final.append(dict(fruit_id=row["fruit_id"], week=row["week"],
                              stage=decision["stage"], scratch=decision["scratch"],
                              source="final_adjudication" if review else "original_agreement",
                              original=row, review=review))
            if extra:
                final[-1]["resolution"] = extra
        result = dict(schema="b1-final-v1", source="final_adjudication", batch=data["batch"],
                      pilot_sha256=data["pilot_sha256"], receipts=files, training_allowed=False,
                      independent_agreement=False, rows=final)
        if supplements:
            result["resolutions_sha256"] = supplement_sha
        write(out / "final.json", result)
    write(out / "review_metrics.json", receipt_metrics(submissions, rows))
    write(out / "status.json", state)
    return state


def write(path, doc):
    with path.open("x", encoding="utf8") as stream:
        json.dump(doc, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "pilot", "inbox"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--out", required=True, type=Path, help="新建私有目录")
    cli.add_argument("--resolutions", type=Path, help="私有补充裁决文件，须保存在回收目录外")
    args = cli.parse_args()
    try:
        state = collect(args.manifest, args.pilot, args.inbox, args.out, resolutions=args.resolutions)
    except (OSError, ValueError, KeyError, TypeError) as error:
        cli.error(str(error))
    print(f"收到 {state['received']}/{state['assigned']} 张，待交 {state['awaiting']} 张，"
          f"改派 {state['reassign']} 张，待讨论 {state['pending']} 张。")
    print("已生成 final.json，仅供组内确认。" if state["ready"] else "尚未形成最终标注。")


if __name__ == "__main__":
    main()
