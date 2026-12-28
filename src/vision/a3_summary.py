"""Summarize original task-one predictions. No image access, scoring or workbook release."""
import argparse
from collections import Counter
import json
from pathlib import Path


def collect(path, field, weeks, count):
    result = {}
    for row in json.loads(path.read_bytes()):
        key = row["week"], row["fruit_id"]
        week = int(key[0][-2:])
        value = row[field]
        if (key in result or week not in weeks or key[0] != f"week_{week:02}"
                or type(row["fold"]) is not int or not 1 <= row["fold"] <= 5
                or row.get("synthetic", False) is not False or row.get("example_only", False) is not False
                or type(value) is not int or value not in range(3 if field == "pred" else 2)):
            raise ValueError("Invalid or duplicate prediction")
        result[key] = row
    if len(result) != count:
        raise ValueError("Incomplete input")
    return result


def summarize(early, scratch, late):
    first = collect(early, "pred", range(1, 11), 1939)
    marks = collect(scratch, "scratch", range(1, 11), 1939)
    if first.keys() != marks.keys():
        raise ValueError("Unpaired early predictions")
    last = collect(late, "pred", range(11, 15), 717)
    groups = {"all": Counter()}
    for key, row in (first | last).items():
        other = marks.get(key, row)
        if (other["fold"] != row["fold"] or type(other["scratch"]) is not int
                or other["scratch"] not in (0, 1)):
            raise ValueError("Invalid pairing")
        for label in ("all", key[0], f"fold_{row['fold']}", "early" if key in first else "late"):
            counts = groups.setdefault(label, Counter())
            counts[row["pred"], other["scratch"]] += 1
    return {label: dict(n=sum(c.values()),
                        stage=[c[i, 0] + c[i, 1] for i in range(3)],
                        scratch_positive_by_stage=[c[i, 1] for i in range(3)])
            for label, c in sorted(groups.items())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("early", "scratch", "late"):
        parser.add_argument("--" + name, required=True, type=Path)
    print(json.dumps(summarize(**vars(parser.parse_args())), indent=2))
