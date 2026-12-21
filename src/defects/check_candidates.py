"""只读验收 A2 候选交接。只输出汇总，不改变 review 状态或生成可训练数据。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .bridge import _check_support, _check_versions, _read_verified
from .subspace import Scope, fingerprint, parse_json, require, valid_sha


def _pinned(path, pin):
    require(not path.is_symlink() and path.is_file(), "交接文件缺失或重定向")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "交接文件摘要错误")
    return raw


def _manifest(raw):
    table = {}
    for line in raw.decode("utf-8").splitlines():
        digest, sep, name = line.partition("  ")
        require(sep and valid_sha(digest) and name and name not in table, "摘要清单格式错误或重复")
        table[name] = digest
    return table


def _documents(folder, pins, scope):
    meta = _manifest(_pinned(folder / "META.sha256", pins["meta_sha256"]))
    names = {"candidates.json", "config.json", "summary.json", "support.json", "mask-review.json",
             "FEATURES.sha256", "verify.py", "README.txt"}
    require(meta.keys() == names and meta["candidates.json"] == pins["index_sha256"],
            "元数据文件集或独立索引摘要不符")
    # 文件名来自固定集合，交接包中的程序只校验字节，绝不执行。
    data = {name: _pinned(folder / name, meta[name]) for name in names}
    index = parse_json(data["candidates.json"])
    _check_versions(index, scope)
    cfg = index["config"]
    require(fingerprint(parse_json(data["config.json"])) == scope.config
            and index.get("frozen_sha256") == scope.frozen_sha256
            and index.get("allowlist_sha256") == cfg.get("allowlist_sha256") == scope.allowlist_sha256,
            "配置、冻结版本或双许可链不符")
    plan = parse_json(_pinned(Path(pins["a1_plan"]), scope.frozen_sha256))
    expected = {}
    for fid, week in scope.support:
        key = f"{week}__{fid}"
        expected[key] = {k: plan["items"][key][k] for k in ("image_sha256", "mask_sha256")}
    require(parse_json(data["support.json"]) == expected, "支持图与 A1 冻结文件不符")
    summary = parse_json(data["summary.json"])
    review = parse_json(data["mask-review.json"])
    require(index.get("training_allowed") is summary.get("training_allowed") is review.get("released") is False,
            "候选包必须明确未发布且不允许训练")
    require(isinstance(review.get("version"), str) and review["version"]
            and summary.get("version") == review["version"] and cfg.get("commit")
            and summary.get("commit") == cfg["commit"]
            and all(valid_sha(review.get(k)) for k in ("source_index", "review_archive")),
            "修订版本、提交或追溯摘要不符")
    return index["entries"], review["records"], _manifest(data["FEATURES.sha256"]), summary


def _check_rows(rows, records, hashes, summary, scope):
    n = len(scope.permitted)
    require(isinstance(rows, list) and isinstance(records, list)
            and len(rows) == len(records) == len(hashes) == n, "索引、修订记录或摘要数量不符")
    masks = {m["key"]: m for m in records}
    require(len(masks) == n, "修订记录重复")
    seen, valid = set(), []
    reviewed = encoded = updated = references = 0
    for row in rows:
        fid, w = row["fruit_id"], row["week"]
        scope.check(fid, w)
        key = f"{w}__{fid}"
        require(key in masks and key not in seen and row.get("role") == "train"
                and row.get("is_pilot") is False and row.get("status") == "review"
                and row.get("path") == key + ".npz" and valid_sha(row.get("image_sha256")),
                "候选范围、状态、原图摘要或路径错误")
        seen.add(key)
        _check_support(row, scope)
        references += len(row["support"])
        m = masks[key]
        require(all(valid_sha(m.get(k)) for k in ("old_mask", "mask", "old_feature", "feature"))
                and m["feature"] == row.get("sha256") == hashes.get(row["path"]), "修订摘要不符")
        changed, marked = m.get("reencoded"), m.get("human_review")
        count = m.get("valid")
        require(type(marked) is bool and (not changed or marked)
                and changed is (m["mask"] != m["old_mask"]) and changed is (m["feature"] != m["old_feature"])
                and type(count) is int and type(row.get("valid_patches")) is int
                and 0 < count <= 5120 and count == row["valid_patches"], "修订关系或声明图块数不符")
        valid.append(count)
        reviewed += marked
        encoded += changed
        updated += count if changed else 0
    totals = dict(fold=scope.fold, cutoff=scope.origin, frames=n, fruits=len({f for f, _ in scope.permitted}),
                  reviewed=reviewed, reencoded=encoded, reused=n-encoded, valid_patches=sum(valid),
                  updated_valid=updated, total_patches=n*5120, min_valid=min(valid), max_valid=max(valid),
                  invalid_files=0)
    require(all(type(summary.get(k)) is int and summary[k] == v for k, v in totals.items())
            and type(summary.get("npz_bytes")) is int and summary["npz_bytes"] > 0, "声明统计不符")
    return dict(totals, support_references=references, review=n, ready=0)


def inspect(folder, protocol, pins, cache=None):
    """先验证完整索引和双许可。可选实读严格限定为本批缓存，任一错误即停止。"""
    require(pins.get("reconstructed_for_smoke", False) is False, "候选验收须使用正式冻结文件")
    scope = Scope.from_files(protocol, pins["policies"], pins["fold"], pins["cutoff"],
                             pins["config_sha256"], a1_plan=pins["a1_plan"],
                             a1_plan_sha256=pins["a1_plan_sha256"], frozen_sha256=pins["frozen_sha256"])
    require(fingerprint(sorted(scope.permitted)) == pins["keys_sha256"], "核准的提取范围不符")
    rows, records, hashes, summary = _documents(Path(folder), pins, scope)
    counts = _check_rows(rows, records, hashes, summary, scope)
    images = sorted((r["fruit_id"], r["week"], r["image_sha256"]) for r in rows)
    require(fingerprint(images) == pins["images_sha256"], "候选原图摘要与提取许可不符")
    result = dict(mode="index_only", declared=counts, npz_verified=0, verified_valid_patches=0,
                  training_allowed=False, normal_bank_allowed=False, scoring_allowed=False, tuning_allowed=False)
    if cache is None:
        return result
    root = Path(cache)
    require(root.is_dir() and root.absolute() == root.resolve()
            and {p.name for p in root.glob("*.npz")} == hashes.keys(), "缓存目录重定向或文件集不符")
    size = total = 0
    for row in rows:
        path = root / row["path"]
        require(not path.is_symlink() and path.is_file(), "候选缓存不是普通文件")
        patches, xy = _read_verified(root, row, scope)
        require(len(patches) == len(xy) == row["valid_patches"] and np.any(patches != 0, axis=1).all(),
                "实读有效块数不符或存在全零有效特征")
        total += len(patches)
        size += path.stat().st_size
    require(size == summary["npz_bytes"] and total == counts["valid_patches"], "实读缓存总量不符")
    return dict(result, mode="npz_readback", npz_verified=len(rows), verified_valid_patches=total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="已解包的候选清单目录")
    parser.add_argument("--pins", required=True, type=Path, help="独立核准的本地凭据 JSON")
    parser.add_argument("--protocol", default=Path("protocol"), type=Path)
    parser.add_argument("--cache", type=Path, help="只读 NPZ 目录，省略时只核对索引")
    args = parser.parse_args()
    report = inspect(args.input, args.protocol, parse_json(args.pins.read_bytes()), args.cache)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
