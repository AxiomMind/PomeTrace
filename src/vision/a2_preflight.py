"""Offline W10 request reconciliation. Never reads images or starts extraction."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

from .a2_allowlist import _unique
from .a2_archive_plan import BASE, COUNTS, GIB, WEIGHT_SHA256
from .a2_fold import check_approval
from .a2_schedule import check_space, schedule


def reconcile(request, pin, plan):
    raw = request.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Request digest mismatch")
    req = json.loads(raw, object_pairs_hook=_unique)
    ref = json.loads(plan.read_bytes(), object_pairs_hook=_unique)
    expected = schedule()
    groups = json.loads((Path(__file__).resolve().parents[2] / "protocol/folds.json").read_bytes())
    for item, held in zip(expected["evaluation"], groups, strict=True):
        item.update(held=held, weeks=[8, 9, 10], evaluation_allowed=False,
                    training_allowed=False, normal_bank_allowed=False)
    if (ref["schema"] != "A2-plan-only-v1" or ref["baseline"] != BASE
            or ref["weights_sha256"] != WEIGHT_SHA256 or req["weights_sha256"] != WEIGHT_SHA256
            or req["eval_granted"] is not False):
        raise ValueError("Unexpected baseline, weights or evaluation scope")
    for key, value in expected.items():
        if key != "train" and json.dumps(req[key], sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"Schedule mismatch: {key}")
    result = {}
    for row, task, budget in zip(req["train"], ref["folds"], expected["train"], strict=True):
        fold = budget["fold"]
        n = COUNTS[fold]
        if (json.dumps(row, sort_keys=True) != json.dumps({**budget, **task}, sort_keys=True)
                or any(json.dumps(row[k]) != json.dumps(v) for k, v in budget.items())
                or row["held"] != groups[fold-1]
                or task["cutoff"] != 10 or task["status"] != "review"
                or task["extraction_allowed"] is not False or task["training_allowed"] is not False
                or task["estimated_npz_bytes"] != budget["npz_bytes"]):
            raise ValueError(f"Plan mismatch in fold {fold}")
        for key in ("scope_sha256", "config_sha256", "support_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", row[key]) or any(
                    prev[key] == row[key] for prev in result.values()):
                raise ValueError(f"Invalid or reused {key}")
        worst = check_space(fold, 100 * GIB, revised_frames=n)
        result[fold] = dict(row, worst_work_bytes=worst)
    return result


def inspect_permit(rows, fold, path, pin):
    if type(fold) is not int or fold not in COUNTS:
        raise ValueError("Only development folds 2 through 5")
    row = rows[fold]
    check_approval(path, pin, SimpleNamespace(digest=row["scope_sha256"]))
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Permit changed")
    record = json.loads(raw, object_pairs_hook=_unique)
    for key in ("fold", "cutoff", "role", "frames", "config_sha256", "support_sha256"):
        if key in record and json.dumps(record[key]) != json.dumps(row[key]):
            raise ValueError(f"Conflicting permit field: {key}")
    for key in ("training_allowed", "scoring_allowed", "eval_granted", "tuning_allowed",
                "evaluation_allowed", "normal_bank_allowed"):
        if record.get(key, False) is not False:
            raise ValueError(f"Unexpected permission: {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("pin")
    parser.add_argument("plan", type=Path)
    parser.add_argument("--permit", nargs=3, metavar=("FOLD", "FILE", "SHA256"))
    args = parser.parse_args()
    rows = reconcile(args.request, args.pin, args.plan)
    for f, row in rows.items():
        print(f"F{f} {row['frames']} frames, worst working space {row['worst_work_bytes']/GIB:.3f} GiB")
    if args.permit:
        number, file, digest = args.permit
        inspect_permit(rows, int(number), Path(file), digest)
        print(f"F{number} permit matches offline request only")
    print("Offline only. Recheck live scope, quota and GPU before execution.")
