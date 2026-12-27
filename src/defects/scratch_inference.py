"""A3/B3 共用的划痕判断输入。只整理已获准的逐帧预测，不执行训练或签发许可。"""
from hashlib import sha256
import json
from pathlib import Path

from .subspace import _groups, _protocol_keys, parse_json, require, tree


def _delivery_scope(directory):
    keys, _ = _protocol_keys(directory, "labels_template.jsonl")
    issues = map(parse_json, (directory / "issues.jsonl").read_bytes().splitlines())
    damaged = [(r["fruit_id"], r["week"]) for r in issues if r["issue"].startswith("解码失败")]
    require(len(keys) == 2656 and len(damaged) == len(set(damaged)) == 3
            and keys.isdisjoint(damaged), "可读范围有变，请先同步 A3 和 B3 协议")
    return keys, _groups(parse_json((directory / "folds.json").read_bytes()))


def _collect(batches, threshold, expected, groups):
    require(type(threshold) in (float, int) and 0 <= threshold <= 1, "需要预先确定的划痕阈值")
    remaining = set(expected)
    predictions = []
    for fold, train_trees, head, frames, out in batches:
        require(type(fold) is int and 1 <= fold <= len(groups), "未知预测折")
        held = groups[fold - 1]
        fitted = tuple(train_trees)
        require(fitted and all(type(t) is int and 1 <= t <= 10 and t not in held for t in fitted),
                "训练树不明确或混入该折留出树")
        require(head.training is False and head.scratch is not None and out.get("scratch_logits") is not None,
                "需要推理模式的划痕分支")
        frames = list(frames)
        for r in frames:
            key = r["fruit_id"], r["week"]
            require(key in remaining and tree(key[0]) in held
                    and type(r.get("fold", fold)) is int and r.get("fold", fold) == fold,
                    "果周重复、超出协议或不属于本预测折")
            remaining.remove(key)
            rights = [r[k] for k in ("prediction_allowed", "inference_allowed") if k in r]
            require(r.get("status") == "ready" and r.get("role") in ("eval", "inference")
                    and r.get("training_allowed") is False and r.get("delivery_allowed") is True
                    and rights and all(v is True for v in rights) and r.get("synthetic") is False
                    and r.get("example_only", False) is False and r.get("time_verified") is True
                    and all(r.get(k, True) is True for k in ("approved", "reviewed", "quality_accepted")),
                    "仅接受已核准推理及交付的正式记录")
            last = r.get("input_max_week")
            require(type(last) is int and 1 <= last <= int(key[1][-2:]), "输入周次超限或缺失")
        fields = head.fields(out, threshold=threshold)
        for r, item in zip(frames, fields, strict=True):
            value = item.get("scratch")
            require(type(value) is int and value in (0, 1), "缺少明确的划痕判断")
            predictions.append(dict(week=r["week"], fruit_id=r["fruit_id"], scratch=value,
                                    input_max_week=r["input_max_week"], status=r["status"],
                                    delivery_allowed=r["delivery_allowed"], time_verified=r["time_verified"],
                                    synthetic=r["synthetic"]))
    require(not remaining, "未覆盖全部可读果周，不能将缺失填成阴性")
    return sorted(predictions, key=lambda r: (r["week"], r["fruit_id"]))


def scratch_payload(batches, *, threshold, protocol):
    """Return private JSON bytes and their SHA-256, including all negative decisions.

    Yield (fold, fitted_tree_ids, eval_head, ordered_frame_records, forward_output)
    per inference batch. The caller verifies checkpoint and feature provenance and
    supplies the effective inference/explicit delivery permissions for each frame.
    A2's AblationHead.fields applies the one fixed threshold. No workbook is needed.
    """
    rows = _collect(batches, threshold, *_delivery_scope(Path(protocol)))
    raw = json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return raw, sha256(raw).hexdigest()
