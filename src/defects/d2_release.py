"""Recheck A2's published fold index without opening a feature or issuing permissions."""
from collections import Counter
import re

from .subspace import fingerprint, require, tree, valid_sha, week_number


def retained_keys(scope, selection):
    """Apply a fold-local whole-fruit hold to development only, after policy checks."""
    require(isinstance(selection, dict) and selection.keys() == {"withheld_fruits", "keys_sha256"},
            "缺少开发集暂扣清单或摘要")
    held = selection["withheld_fruits"]
    require(isinstance(held, list) and held and all(isinstance(f, str) for f in held)
            and len(set(held)) == len(held) and set(held) < {f for f, _ in scope.permitted},
            "暂扣果重复、越界或开发集为空")
    omitted = set(held)
    keys = frozenset(k for k in scope.permitted if k[0] not in omitted)
    require(fingerprint(sorted(keys)) == selection["keys_sha256"], "暂扣后开发键摘要不符")
    return keys


def check_withheld_source(entries, withheld):
    """Check published entries only. Excluded rows remain in the A2 provenance ledger."""
    require(all(f not in withheld and all(ref["fruit_id"] not in withheld for ref in row["support"])
                for (f, _), row in entries.items()), "发布帧或支持图混入本折暂扣果")


def check_evidence(row):
    proof = row.get("evidence")
    require(isinstance(proof, dict) and fingerprint(proof) == row.get("evidence_sha256"),
            "A2 逐帧依据缺失或摘要不符")
    fields = ("fruit_id", "week", "role", "sha256", "image_sha256", "mask_sha256")
    require(all(proof.get(k) == row.get(k) for k in fields)
            and all(valid_sha(row.get(k)) for k in fields if k.endswith("sha256"))
            and proof.get("support_sha256") == fingerprint(dict(refs=row["support"])),
            "依据与图像、掩膜、特征或支持清单不符")
    revised, inputs = proof.get("revised"), proof.get("inputs")
    names = {"mask", "support", "revision"} if revised else {"mask", "support"}
    require(type(revised) is bool and isinstance(inputs, dict) and inputs.keys() == names,
            "修订状态或依据来源不完整")
    t = week_number(row["week"])
    for item in inputs.values():
        require(isinstance(item, dict) and item.get("verified") is True
                and valid_sha(item.get("basis_sha256")) and type(item.get("max_week")) is int
                and 1 <= item["max_week"] <= t, "依据未核定或使用了未来周")
    require(inputs["support"]["max_week"] == max(week_number(r["week"]) for r in row["support"]),
            "支持依据的最晚周不符")
    if revised:
        require(row.get("revision_chain_sha256") == inputs["revision"]["basis_sha256"],
                "掩膜修订链摘要不符")
    else:
        require("revision_chain_sha256" not in row, "未修订帧存在冲突的修订链")
    require(type(row.get("valid_patches")) is int and 1 <= row["valid_patches"] <= 5120,
            "有效图块数无效")


def check_release(index, scope, entries, *, mixed=False, inner_release=False):
    """An independent index pin binds both the admitted records and the exclusions."""
    audit = index.get("provenance")
    # The development ledger covers the full outer whitelist. Keep each actual
    # row's fit/validation role unchanged when counting admissions and exclusions.
    if inner_release:
        require(mixed and scope.fold == 1 and index.get("inner_trees") == [9]
                and {r["role"] for r in entries.values()} == {"inner_train", "inner_val"},
                "Expected both inner development roles and no held history")
    roles = {"train"} if inner_release else {row["role"] for row in entries.values()}
    purpose = "mixed_release_v1" if mixed else "d2_visual_source"
    require(index.get("purpose") == purpose and index.get("synthetic") is False
            and index.get("scoring_allowed") is False
            and isinstance(index.get("version"), str) and re.fullmatch(r"release-[a-zA-Z0-9_-]+", index["version"])
            and index.get("frozen_sha256") == scope.frozen_sha256
            and index.get("allowlist_sha256") == scope.allowlist_sha256
            and isinstance(audit, dict) and "train" in roles and audit.keys() == roles,
            "A2 正式发布用途、版本或来源不完整")
    for role, record in audit.items():
        require(isinstance(record, dict) and all(valid_sha(record.get(k)) for k in
                ("source_sha256", "grant_sha256", "quality_sha256"))
                and isinstance(record.get("excluded"), list) and isinstance(record.get("counts"), dict),
                "A2 发布来源缺少核准、候选或质检摘要")
        keys = {k for k, r in entries.items() if inner_release or r["role"] == role}
        if role == "eval":
            require(len(keys) == 3 * len({f for f, _ in keys}), "留出历史窗口不完整")
        counts = Counter()
        for item in record["excluded"]:
            require(isinstance(item, dict) and item.get("reason") in
                    ("bad_mask", "bad_patches", "missing_evidence", "not_authorized"), "未知排除原因")
            k = item.get("fruit_id"), item.get("week")
            require(all(isinstance(x, str) for x in k) and k not in keys
                    and (k in scope.permitted if role == "train" else
                         k in scope.held_candidates and week_number(k[1]) >= 8), "排除项冲突或越界")
            keys.add(k)
            counts[item["reason"]] += 1
        require(all(type(n) is int for n in record["counts"].values()) and dict(counts) == record["counts"],
                "排除计数不符")
        if role == "train":
            require(keys == scope.permitted, "开发记录和排除项未覆盖许可交集")


def check_inner_support(entries, keys, inner):
    """Removing an A1 reference from an index cannot undo its use during segmentation."""
    require(all(tree(ref["fruit_id"]) not in inner for k in keys for ref in entries[k]["support"]),
            "支持图使用了内层验证树，需要隔离后的 A2 来源")
