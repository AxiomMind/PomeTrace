"""A3/B3 共用的划痕判断输入。仅处理已获准推理和交付的果周。"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from .refit import _checked
from .subspace import _groups, _protocol_keys, fingerprint, parse_json, require, tree, valid_sha


def _head(variant, sources):
    from src.forecast import research_head
    from src.vision import a2_ablation, a2_models

    for module in (a2_ablation, a2_models, research_head):
        name = module.__name__.removeprefix("src.").replace(".", "/") + ".py"
        _checked(Path(module.__file__), sources.get(name))
    return a2_ablation.AblationHead(variant)


@dataclass(frozen=True)
class _Batch:
    fold: int
    trees: tuple
    head: object
    receipt: str
    last_fit_week: int
    frames: tuple
    inputs: dict


def load_scratch_head(directory, *, completed_sha256):
    """Return a CPU batch factory bound to one independently verified fit receipt."""
    import torch

    root = Path(directory)
    doc = parse_json(_checked(root / "completed.json", completed_sha256))
    variant, common = doc["variant"], doc["common_config"]
    fold, trees = doc["fold"], tuple(doc["training_trees"])
    require(type(fold) is int and 1 <= fold <= 5 and trees and len(set(trees)) == len(trees)
            and all(type(t) is int and 1 <= t <= 10 for t in trees)
            and type(doc["last_fit_week"]) is int and 1 <= doc["last_fit_week"] <= 10,
            "拟合折、训练树或截止周无效")
    require(variant in ("full", "no_residual") and doc["scratch_supervision"] is True
            and doc["residual"] is (variant == "full")
            and (valid_sha(doc["b2_sha256"]) if variant == "full" else doc["b2_sha256"] is None)
            and common["method"] == "A2-4" and fingerprint(common) == doc["common_config_sha256"],
            "划痕拟合分支或配置不符")
    data = _checked(root / "model.pt", doc["weights_sha256"])
    head = _head(variant, common["model_sources"]).cpu()
    head.load_state_dict(torch.load(BytesIO(data), map_location="cpu", weights_only=True), strict=True)
    head.eval()

    def batch(frames, **inputs):
        # Defer the forward pass until the protocol, tree and frame permissions are checked.
        return _Batch(fold, trees, head, completed_sha256, doc["last_fit_week"], tuple(frames), inputs)

    return batch


def _delivery_scope(directory):
    keys, _ = _protocol_keys(directory, "labels_template.jsonl")
    issues = map(parse_json, (directory / "issues.jsonl").read_bytes().splitlines())
    damaged = [(r["fruit_id"], r["week"]) for r in issues if r["issue"].startswith("解码失败")]
    require(len(keys) == 2656 and len(damaged) == len(set(damaged)) == 3
            and keys.isdisjoint(damaged), "可读范围有变，请先同步 A3 和 B3 协议")
    return keys, _groups(parse_json((directory / "folds.json").read_bytes()))


def _collect(batches, threshold, expected, groups):
    folds = range(1, len(groups) + 1)
    thresholds = threshold.copy() if isinstance(threshold, dict) else dict.fromkeys(folds, threshold)
    require(len(thresholds) == len(groups) and all(type(f) is int and f in folds for f in thresholds),
            "逐折阈值须完整覆盖协议中的整数折号")
    require(all(type(t) in (float, int) and 0 <= t <= 1 for t in thresholds.values()),
            "需要预先确定的划痕阈值")
    remaining = set(expected)
    predictions = []
    models, variants, threshold_weeks = {}, set(), {}
    for batch in batches:
        bound = isinstance(batch, _Batch)
        if bound:
            fold, train_trees, head, frames = batch.fold, batch.trees, batch.head, batch.frames
        else:
            fold, train_trees, head, frames, out = batch
        require(type(fold) is int and 1 <= fold <= len(groups), "未知预测折")
        held = groups[fold - 1]
        fitted = tuple(train_trees)
        require(fitted and all(type(t) is int and 1 <= t <= 10 and t not in held for t in fitted),
                "训练树不明确或混入该折留出树")
        variants.add((bound, getattr(head, "variant", None)))
        require(len(variants) == 1, "不可混用不同消融分支或混用回执批次与外部预测")
        if not bound:
            require(models.setdefault(fold, head) is head, "同折模型不同")
        require(head.training is False and head.scratch is not None, "需要推理模式的划痕分支")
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
            cutoff = r.get("threshold_fit_week")
            require(("threshold_fit_week" not in r or type(cutoff) is int and 1 <= cutoff <= min(10, last))
                    and threshold_weeks.setdefault(fold, cutoff) == cutoff, "阈值依据超期或同折不一致")
            if bound:
                require(batch.last_fit_week <= last, "拟合周晚于声明的输入周")
                require(models.setdefault((fold, key[1]), batch.receipt) == batch.receipt,
                        "同折同周的模型回执不同")
        if bound:
            import torch
            require(frames and len(batch.inputs["patches"]) == len(frames), "输入与获准帧数量不符")
            with torch.inference_mode():
                out = head(**batch.inputs)
        require(out.get("scratch_logits") is not None, "缺少划痕输出")
        fields = head.fields(out, threshold=thresholds[fold])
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

    Yield batches from load_scratch_head, or external (fold, fitted_tree_ids,
    eval_head, ordered_frame_records, forward_output) tuples. The caller verifies
    externally loaded checkpoints and feature provenance and
    supplies the effective inference/explicit delivery permissions for each frame.
    Supply a fixed threshold or a complete {fold: threshold} dict from training.
    If calibrated, include threshold_fit_week consistently on each fold's rows.
    """
    rows = _collect(batches, threshold, *_delivery_scope(Path(protocol)))
    raw = json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return raw, sha256(raw).hexdigest()
