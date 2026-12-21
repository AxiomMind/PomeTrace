"""Deterministic, verification-only projection of an adjudicated second batch.

The caller pins the private source snapshot and the recipient's expected key CSV.
No new decisions, signatures or model permissions are generated here.
"""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path

from .batch_summary import pinned, require, summarize, unique
from .provenance import TEMPLATE, key, protocol
from .review_totals import totals


def expected_keys(data):
    rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    require(next(rows, None) == ["fruit_id", "week"], "预期键表头错误")
    keys = set()
    for row in rows:
        require(len(row) == 2 and all(row) and tuple(row) not in keys, "无效或重复的预期键")
        keys.add(tuple(row))
    require(keys, "没有预期键")
    return keys


def project(records, snapshot, expected):
    """Export only labels, key and review coverage. Preserve detailed attribution privately."""
    summary = totals(records, snapshot)
    require(snapshot.get("blind_replacement_approved") is False, "隔离策略变更，须重新核对")
    require({key(x) for x in snapshot["rows"]} == expected, "预期键与审定记录范围不同")
    rows = []
    for x in sorted(snapshot["rows"], key=key):
        fields = x["joint_fields"]
        rows.append(dict(fruit_id=x["fruit_id"], week=x["week"], stage=x["stage"], scratch=x["scratch"],
                         source="final_adjudication" if fields else "single_primary",
                         review_status=x["annotation_status"], joint_fields=fields,
                         training_allowed=False))
    output = dict(schema="b1-final-v1", source="final_adjudication", purpose="verification_only",
                  version="B1-PT2-v1", batch=snapshot["batch"], independent_agreement=False,
                  training_allowed=False, scoring_allowed=False, normal_bank_allowed=False,
                  tuning_allowed=False, prediction_allowed=False, rows=rows)
    summary["stage_by_scratch"] = {s: Counter(r["scratch"] for r in rows if r["stage"] == s)
                                   for s in summary["stage"]}
    return output, summary


def prepare(manifest, records, labels, expected, pins):
    def parse(raw):
        return json.loads(raw, object_pairs_hook=unique)

    plan = parse(pinned(manifest, pins["manifest"]))
    pinned(TEMPLATE, plan["protocol_sha256"])
    primary = [parse(line) for line in pinned(records, pins["records"]).splitlines()]
    summarize(plan, primary, protocol())
    snapshot = parse(pinned(labels, pins["labels"]))
    require(snapshot["manifest_sha256"] == pins["manifest"]
            and snapshot["records_sha256"] == pins["records"], "原始任务批次摘要不符")
    return project(primary, snapshot, expected_keys(pinned(expected, pins["expected"])))


def serialize(doc):
    return (json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "records", "labels", "expected", "pins", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    pins = json.loads(args.pins.read_bytes(), object_pairs_hook=unique)
    doc, summary = prepare(args.manifest, args.records, args.labels, args.expected, pins)
    with args.out.open("xb") as out:
        out.write(serialize(doc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
