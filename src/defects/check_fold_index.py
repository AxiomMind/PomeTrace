"""Offline inspection of A2 candidate-v1 metadata. No feature or label access."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

from .bridge import WEIGHT_SHA256, _check_support, _check_versions
from .check_candidates import _manifest, _pinned
from .subspace import Scope, fingerprint, parse_json, require, valid_sha


NAMES = {"candidates.json", "checks.json", "state.json", "FEATURES.sha256",
         "support.json", "summary.json", "README.txt"}
MAX_BYTES = 32 * 1024 * 1024


def documents(path, expected):
    require(valid_sha(expected) and path.stat().st_size <= MAX_BYTES, "索引包大小或独立摘要无效")
    with ZipFile(BytesIO(_pinned(path, expected))) as z:
        require(len(z.infolist()) == len(NAMES)+1 and set(z.namelist()) == NAMES | {"META.sha256"}
                and sum(i.file_size for i in z.infolist()) <= MAX_BYTES, "索引包条目重复、缺失、越界或多余")
        hashes = _manifest(z.read("META.sha256"))
        require(hashes.keys() == NAMES, "元数据摘要覆盖不完整")
        raw = {name: z.read(name) for name in NAMES}
        require(all(sha256(raw[n]).hexdigest() == h for n, h in hashes.items()), "元数据摘要错误")
    docs = {k[:-5]: parse_json(v) for k,v in raw.items() if k.endswith(".json")}
    return docs, hashes["candidates.json"], _manifest(raw["FEATURES.sha256"])


def _num(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _review_only(record):
    # Older receipts omit some flags. Any declared permission must be a JSON false.
    flags = {"allowed", "approved", "released", "issued", "granted"}
    require(record.get("synthetic", False) is False and
            all(value is False for key, value in record.items()
                if key.rsplit("_", 1)[-1] in flags),
            "只接收未放行的真实候选")


def reconcile_increment(docs, source_pin, request, review, *, readback=None):
    """Compare separately pinned request and changes to an already verified outer index.

    Optional v2 mask-review metadata must also pass check_candidates.inspect.
    No NPZ, mask or grant is produced. A current-frame human declaration cannot
    establish the time coverage of an upstream AI pass.
    """
    index = docs["candidates"]
    _review_only(request)
    _review_only(review)
    require(valid_sha(source_pin) and source_pin == request["source_sha256"] == docs["checks"]["index_sha256"]
            and valid_sha(review["source"]) and review["source"] == request["review_zip_sha256"]
            and request["baseline"] == index["config"]["commit"]
            and request["config_sha256"] == index["config_sha256"]
            and all(type(request[k]) is int and request[k] == index[k] for k in ("fold", "cutoff"))
            and request["approved"] is False and request["status"] == "review"
            and request["time_verified"] is False, "增量申请来源、折、时点或状态错误")
    original = {r["path"]: r for r in index["entries"]}
    qc = {r["key"]: r for r in docs["checks"]["rows"]}
    updates = {r["key"]: r for r in review["rows"]}
    require(len(index["entries"]) == len(original) == len(docs["checks"]["rows"]) == len(qc)
            == len(review["rows"]) == len(updates) > 0 and qc.keys() == updates.keys()
            and {k + ".npz" for k in qc} == original.keys(), "增量清单重复、缺帧或多帧")
    changed, reuse, edits = [], [], 0
    for key, row in sorted(updates.items()):
        _review_only(row)
        old = original[key + ".npz"]
        require(row["original"] == qc[key]["mask_sha256"] and valid_sha(row["final"])
                and row["feature"] == old["sha256"] == qc[key]["feature_sha256"]
                and row["changed"] is (row["original"] != row["final"])
                and type(row["hand_edit"]) is bool, "变更标志、掩膜或原特征不符")
        require(row["status"] == "review" and row["time_verified"] is False
                and row["query_week"] == old["week"] and row["human_basis"] == "current"
                and type(row["human_last"]) is int and row["human_last"] == int(old["week"][-2:]),
                "人工记录缺失、周次不符或已更改时序状态")
        edits += row["hand_edit"]
        (changed if row["changed"] else reuse).append((key, row["original"], row["final"], row["feature"]))
    require(type(request["pixel_changed"]) is int and request["pixel_changed"] == len(changed)
            and type(request["reuse_pending"]) is int and request["reuse_pending"] == len(reuse),
            "增量与条件复用分项计数不符")
    if readback is not None:
        _review_only(readback)
        rows = {r["key"]: r for r in readback["records"]}
        require(readback.get("released") is False and readback["source_index"] == source_pin
                and readback["review_archive"] == review["source"]
                and len(readback["records"]) == len(rows) and rows.keys() == updates.keys(),
                "修订回读来源或覆盖不符")
        for k, r in rows.items():
            _review_only(r)
            before = updates[k]
            require(r.get("status", "review") == "review" and r.get("time_verified", False) is False
                    and r["old_mask"] == before["original"] and r["mask"] == before["final"]
                    and r["old_feature"] == before["feature"] and valid_sha(r["feature"])
                    and r["human_review"] is True and r["reencoded"] is before["changed"]
                    and (r["feature"] != r["old_feature"]) is before["changed"], "修订结果偏离核定清单")
    return dict(changed=len(changed), reuse_pending=len(reuse), hand_edit=edits,
                changed_sha256=fingerprint(changed), reuse_sha256=fingerprint(reuse),
                readback_metadata_checked=readback is not None, time_verified=False, ready=0)


def _check_row(row, qc, hashes, scope):
    f, w = row["fruit_id"], row["week"]
    scope.check(f, w)
    key = f"{w}__{f}"
    _review_only(row)
    require(row["status"] == "review" and row["role"] == "train" and row["is_pilot"] is False
            and row["path"] == key + ".npz" and valid_sha(row["image_sha256"])
            and valid_sha(row["sha256"]) and qc["key"] == key
            and qc["feature_sha256"] == row["sha256"] == hashes.get(row["path"])
            and valid_sha(qc["mask_sha256"]), "帧角色、身份或字节摘要声明不符")
    _check_support(row, scope)
    require(qc["query_week"] == w and qc["support_max_week"] == max(r["week"] for r in row["support"])
            and qc["background_invariant"] is True and qc["revision"] is False,
            "支持周次、背景或修订状态不符")
    n = row["valid_patches"]
    require(type(n) is int and all(type(qc[k]) is int for k in
            ("bytes", "total_patches", "valid_patches", "global_valid"))
            and qc["bytes"] > 0 and qc["total_patches"] == 5120 and qc["valid_patches"] == n
            and 1 <= qc["global_valid"] <= min(1024, n) and n - qc["global_valid"] <= 4096,
            "自动质检图块数或文件大小异常")
    require(all(_num(qc[k]) for k in ("mask_fraction", "removed_fraction", "seg_seconds",
                "encode_seconds", "seconds", "peak_mib", "seg_peak_mib", "encode_peak_mib", "boundary_mass"))
            and 0 < qc["mask_fraction"] <= 1 and qc["removed_fraction"] <= 1
            and qc["peak_mib"] == max(qc["seg_peak_mib"], qc["encode_peak_mib"]),
            "掩膜或资源记录无效")


def check(docs, index_pin, hashes, grant, scope, frozen, image_index):
    index, state, qc, summary = (docs[k] for k in ("candidates", "state", "checks", "summary"))
    _check_versions(index, scope)
    for block in (index, summary, index["config"], state, qc):
        _review_only(block)
    require(summary["status"] == "review" and summary["version"] == "candidate-v1"
            and summary["training_allowed"] is index["training_allowed"] is False
            and qc["index_sha256"] == summary["source_sha256"] == index_pin
            and index["config"]["commit"] == grant["revision"]
            and index["weights_sha256"] == grant["weights_sha256"] == WEIGHT_SHA256
            and index["config"].get("allowlist_sha256") == index["allowlist_sha256"] == scope.allowlist_sha256
            and index["frozen_sha256"] == scope.frozen_sha256, "声明、索引或配置不匹配")
    expected = {f"{w}__{f}": {k: frozen["items"][f"{w}__{f}"][k]
                for k in ("image_sha256", "mask_sha256")} for f,w in scope.support}
    require(docs["support"] == expected, "A1 支持原件摘要不符")
    entries, checks = index["entries"], qc["rows"]
    size = len(scope.permitted)
    require(size == len(entries) == len(checks) == len(hashes), "候选、质检或摘要数量不符")
    seen, refs = {}, []
    for row, item in zip(entries, checks):
        _review_only(item)
        _check_row(row, item, hashes, scope)
        f, w = k = row["fruit_id"], row["week"]
        require(k not in seen, "候选帧重复")
        seen[k] = row
        refs.append([f, w, [r["week"]+"__"+r["fruit_id"] for r in row["support"]]])
    require(seen.keys() == scope.permitted and len({r["sha256"] for r in entries}) == size
            and fingerprint(sorted((f,w,r["image_sha256"]) for (f,w),r in seen.items())) == grant["images_sha256"]
            and fingerprint(dict(refs=refs)) == grant["support_sha256"], "候选键、图像或有序支持清单不符")
    inputs = []
    for line in image_index.read_bytes().splitlines():
        row = parse_json(line)
        k = row["fruit_id"], row["week"]
        if k in seen:
            require(row["readable"] is True and row["in_target_set"] is False, "混入目标或不可读图像")
            inputs.append(dict(fruit_id=k[0], week=k[1], path=row["path"], image_sha256=seen[k]["image_sha256"]))
    require([(r["fruit_id"], r["week"]) for r in inputs] == list(seen)
            and type(state["fold"]) is int and type(state["cutoff"]) is int
            and state == dict(fold=scope.fold, cutoff=scope.origin, config=scope.config,
                              allowlist=scope.allowlist_sha256, inputs=fingerprint(dict(rows=inputs))),
            "缓存状态与独立图像索引不一致")
    counts = dict(frames=size, fruits=len({f for f,_ in seen}), fold=scope.fold, cutoff=scope.origin,
                  support_references=sum(len(r[2]) for r in refs), manual_reviewed=0,
                  valid_patches=sum(r["valid_patches"] for r in entries),
                  npz_bytes=sum(item["bytes"] for item in checks))
    require(all(type(summary[k]) is int and summary[k] == v for k,v in counts.items())
            and all(type(grant[k]) is int and grant[k] == counts[k]
                    for k in ("frames", "fruits", "support_references"))
            and type(summary.get("ready", 0)) is int and summary.get("ready", 0) == 0
            and _num(summary["peak_mib"]) and summary["peak_mib"] == max(r["peak_mib"] for r in checks),
            "汇总或许可统计不符")
    clock = summary["timing"]
    require(clock and all(_num(a["elapsed"]) and _num(a["start"]) and a["completed"] is True for a in clock),
            "缺少完成的提取时段")
    return dict(counts, mode="metadata_only", index_sha256=index_pin,
                total_patches=size * 5120, peak_mib=summary["peak_mib"],
                elapsed_seconds=sum(a["elapsed"] for a in clock), review=size, ready=0,
                min_valid=min(r["valid_patches"] for r in entries),
                max_valid=max(r["valid_patches"] for r in entries),
                supports=len(scope.support), npz_verified=0, training_allowed=False,
                normal_bank_allowed=False, scoring_allowed=False)


def inspect(archive, archive_sha256, approval, approval_sha256, pins, protocol, image_index):
    require(valid_sha(approval_sha256), "缺少提取许可摘要")
    g = parse_json(_pinned(approval, approval_sha256))
    require(all(v is False for k, v in g.items() if k.endswith(("_allowed", "_approved"))
                and k != "extraction_allowed") and g.get("synthetic", False) is False,
            "单折提取许可含其他用途")
    require(g["schema"] == "A2-extraction-v1" and g["purpose"] == "A2_feature_extraction_only"
            and g["extraction_allowed"] is True and g["role"] == "train" and g["output_status"] == "review"
            and all(g[k] is False for k in ("training_allowed", "normal_bank_allowed", "tuning_allowed",
                "inference_allowed", "evaluation_allowed", "scoring_allowed", "publication_allowed",
                "target_inference_allowed", "other_windows_allowed", "refit_approved")), "提取范围或用途不符")
    scope = Scope.from_files(protocol, pins["policies"], g["fold"], g["cutoff"], g["config_sha256"],
                             a1_plan=pins["a1_plan"], a1_plan_sha256=g["frozen_sha256"],
                             frozen_sha256=g["frozen_sha256"])
    require(isinstance(g["held"], list) and all(type(i) is int for i in g["held"])
            and sorted(g["held"]) == sorted(scope.held) and g["policy_sha256"] == list(scope.policy_pins)
            and scope.groups_sha256 == g["groups_sha256"] and scope.allowlist_sha256 == g["scope_sha256"]
            and fingerprint(sorted(scope.permitted)) == g["keys_sha256"], "许可与双版开发范围不符")
    frozen = parse_json(_pinned(Path(pins["a1_plan"]), scope.frozen_sha256))
    return check(*documents(archive, archive_sha256), g, scope, frozen, image_index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "approval", "pins", "protocol", "image-index"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("archive-sha256", "approval-sha256"):
        parser.add_argument("--"+name, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect(args.archive, args.archive_sha256, args.approval, args.approval_sha256,
                             parse_json(args.pins.read_bytes()), args.protocol, args.image_index), indent=2))
