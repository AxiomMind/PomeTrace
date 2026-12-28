"""Read-only F2–F5 planning. No feature reads, reservation or release."""
import argparse
import json
import math

from .a2_fold import (ROOT, add_policy_args, config, config_digest, load_scope,
                      plan_rows, read_json, sha256, support_keys, WEIGHT_SHA256)

BASE = "dd0dee1c897e5406f4d2bbad091d09bf92849be8"
COUNTS = {2: 909, 3: 922, 4: 915, 5: 829}
BYTES = 10558020
GIB = 2**30


def capacity(counts):
    if counts != COUNTS or any(type(k) is not int or type(v) is not int
                               for k, v in counts.items()):
        raise ValueError("Unexpected W10 scope")
    retained = sum(counts.values()) * BYTES
    peak = max(counts.values()) * BYTES
    return dict(npz_bytes=retained, largest_bytes=peak,
                same_disk_gib=math.ceil((retained + peak) / GIB) + 3,
                work_gib=math.ceil(2 * peak / GIB) + 3,
                archive_gib=math.ceil(retained / GIB) + 3)


def plan(policies):
    path = ROOT / "local/a1/frozen.json"
    frozen = read_json(path)
    groups = read_json(ROOT / "protocol/folds.json")
    tasks = []
    for fold, count in COUNTS.items():
        scope = load_scope(ROOT, policies, fold=fold, cutoff=10)
        if sha256(path) != scope.frozen_sha256:
            raise ValueError("A1 snapshot changed")
        rows = plan_rows(scope, frozen)
        if len(rows) != count:
            raise ValueError("Reconcile permission keys before re-planning")
        refs = []
        for row in rows:
            fid, week = row["fruit_id"], row["week"]
            support = support_keys(frozen, fold, 10, fid, week)
            if not support or any(frozen["items"][k]["tree"] in groups[fold-1]
                                  or k.split("__")[0] > week
                                  or k.split("__")[1] == fid for k in support):
                raise ValueError("Support boundary violation")
            refs.append([fid, week, support])
        cfg = config(dict(frozen_sha256=scope.frozen_sha256, groups_sha256=scope.groups_sha256,
                          allowlist_sha256=scope.digest), BASE)
        digest = config_digest(cfg)
        tasks.append(dict(fold=fold, cutoff=10, held=groups[fold-1], frames=count,
                          scope_sha256=scope.digest, config_sha256=digest,
                          support_sha256=config_digest(dict(refs=refs)),
                          support_references=sum(len(x[2]) for x in refs),
                          cache=f"local/runs/A2/folds/f{fold}-w10/{digest}",
                          archive=f"w10/fold_{fold}/{digest}/candidate-v1",
                          checkpoint="state.json", index="candidates.json",
                          estimated_npz_bytes=count * BYTES, status="review",
                          extraction_allowed=False, training_allowed=False))
    return dict(schema="A2-plan-only-v1", baseline=BASE, weights_sha256=WEIGHT_SHA256,
                quota_confirmed=False, d2_layout=None, d3_reuse=False,
                capacity=capacity(COUNTS), folds=tasks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_args(parser)
    print(json.dumps(plan(parser.parse_args().policy), indent=2))
