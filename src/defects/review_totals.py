"""Reconcile a pinned second-batch label snapshot with its frozen primary returns.

Read-only counts. The reviewer confirmation and supporting observations stay private.
This check neither authenticates participants nor grants permission for model use.
"""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .batch_summary import pinned, require, summarize, unique
from .provenance import LABELS, TEMPLATE, key, protocol


def totals(records, result):
    # JSON booleans and floats can compare equal to integer counts in Python.
    for field in ("pending", "unflagged_primary_count"):
        count = result.get(field)
        require(type(count) is int and count >= 0, f"{field} 必须为非负整数")
    require(result["schema"] == "pt2-consolidated-v1" and result["review_complete"] is True
            and result["pending"] == 0 and all(result[k] is False for k in (
                "training_allowed", "tuning_allowed", "normal_bank_allowed", "prediction_allowed",
                "scoring_allowed", "all_labels_approved_for_model_use")), "需要完整且未放行的标注快照")
    source = {key(x["primary"]): x for x in records}
    require(len(records) == len(source) > 0, "原始主标重复或缺失")
    states, resolved, revisions = Counter(), Counter(), Counter()
    labels = {k: Counter() for k in LABELS}
    screened = 0
    for row in result["rows"]:
        k = key(row)
        require(k in source, "出现重复或范围外记录")
        src = source.pop(k)
        old, flags = src["primary"], src["flags"]
        require(src["batch"] == result["batch"] and src["member"] == row["primary_member"]
                and row["primary_source"] == old["source_type"]
                and row["training_allowed"] is row["scoring_allowed"] is False
                and all(row[f] == src[f] for f in ("task_sha256", "submission_sha256", "image_sha256")),
                "样本来源或用途变化")
        changes = [f for f in LABELS if row[f] != old[f]]
        if flags == ["prior_change"]:
            fields = [f for f in LABELS if src["prior"][f] != old[f]]
            require(fields and set(changes) <= set(fields), "复审越过历史变更字段")
            mode = "revised" if changes else "retained"
            revisions.update(changes)
        elif flags:
            fields = [f for f in LABELS if old[f] == "待复核"]
            require(changes == fields == flags, "待定字段或来源未解决")
            mode = "resolved_pending"
            resolved.update(changes)
        else:
            fields = []
            require(not changes, "未分配的主标发生变化")
            mode = "unflagged_primary"
        review_id = "-".join((src["member"], *k)) if flags else None
        require(row["review_id"] == review_id and row["joint_fields"] == fields
                and row["annotation_status"] == mode, "核对记录不匹配")
        states[mode] += 1
        for f in LABELS:
            require(row[f] in LABELS[f], "标签仍待定或无效")
            labels[f][row[f]] += 1
        screened += row["stage"] == "健康期" and row["scratch"] == "无"
    require(not source and result["unflagged_primary_count"] == states["unflagged_primary"],
            "缺少果周或原判数量变化")
    return dict(frames=len(records), outcomes=states, resolved_fields=resolved, revised_fields=revisions,
                **labels, pending=0, healthy_without_scratch=screened, training_allowed=False,
                scoring_allowed=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "records", "labels"):
        cli.add_argument("--" + name, type=Path, required=True)
        cli.add_argument("--" + name + "-sha256", required=True)
    args = cli.parse_args()
    manifest = json.loads(pinned(args.manifest, args.manifest_sha256), object_pairs_hook=unique)
    pinned(TEMPLATE, manifest["protocol_sha256"])
    data = pinned(args.records, args.records_sha256)
    records = [json.loads(line, object_pairs_hook=unique) for line in data.splitlines()]
    summarize(manifest, records, protocol())
    result = json.loads(pinned(args.labels, args.labels_sha256), object_pairs_hook=unique)
    require(result["manifest_sha256"] == args.manifest_sha256
            and result["records_sha256"] == sha256(data).hexdigest(), "绑定的主标版本错误")
    print(json.dumps(totals(records, result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
