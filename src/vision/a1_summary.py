"""核对五次 A1 正式运行及冻结掩膜，从预测 PNG 复算分数并输出脱敏 JSON。"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from .a1_audit import mask_counts
from .insid3_backend import DINOV3_COMMIT, INSID3_COMMIT, WEIGHT_PREFIX
from .masks import load_mask, score_mask, summarize
from .plan import TAGS, read_json


class SummaryError(ValueError):
    """可直接展示的校验错误，不包含单图信息。"""


def _check_plan(plan, masks):
    counts = mask_counts(plan)
    n = plan["per_tree"]
    if (len(counts["folds"]) != 5 or type(n) is not int or n < 1
            or type(plan["seed"]) is not int
            or any(f["support"] != 8 or f["evaluation"] != 2 * n for f in counts["folds"])):
        raise SummaryError("冻结清单的五折规模不符")
    roles = Counter()
    for key, item in plan["items"].items():
        if (not re.fullmatch(r"week_(?:0[1-9]|10)__(?:10|[1-9])_[0-9]+", key)
                or int(key.split("__")[1].split("_")[0]) != item["tree"]
                or not set(item["tags"]) <= set(TAGS)):
            raise SummaryError("冻结清单中的图像或场景标记异常")
        roles[item["tree"], item["role"]] += 1
        if sha256((masks / f"{key}.png").read_bytes()).hexdigest() != item["mask_sha256"]:
            raise SummaryError("参考掩膜与冻结版本不符")
    if (len(roles) != 20
            or any(roles[t, "support"] != 1 or roles[t, "evaluation"] != n for t in range(1, 11))):
        raise SummaryError("各树支持图或验收图数量异常")


def _settings(record):
    env = record["environment"]
    size = env["image_size"]
    if (not re.fullmatch("[0-9a-f]{40}", record["commit"])
            or env["insid3_commit"] != INSID3_COMMIT or env["dinov3_commit"] != DINOV3_COMMIT
            or env["weights"] != "dinov3_vitl16_pretrain_lvd1689m"
            or not re.fullmatch(WEIGHT_PREFIX + "[0-9a-f]{56}", env["weights_sha256"])
            or env["encoder_autocast"] != "bfloat16"
            or type(size) is not int or size <= 0 or size % 16):
        raise SummaryError("代码版本、模型或推理配置异常")
    # 仅导出经过校验的模型字段，不复制命令、目录或任意环境字符串。
    fields = ("insid3_commit", "dinov3_commit", "weights", "weights_sha256",
              "image_size", "encoder_autocast")
    return {k: env[k] for k in fields}


def _samples(run, record, items, masks):
    keys = record["split"]["evaluation"]
    predictions = run / "predictions"
    rows = [json.loads(line) for line in (run / "samples.jsonl").read_text(encoding="utf8").splitlines()]
    if ([r["key"] for r in rows] != keys
            or {p.stem for p in predictions.glob("*.png")} != set(keys)):
        raise SummaryError("逐图记录或预测掩膜与验收清单不匹配")
    for row in rows:
        key = row["key"]
        item = items[key]
        size = item["width"], item["height"]
        truth = load_mask(masks / f"{key}.png", size)
        pred = load_mask(predictions / f"{key}.png", size, allow_empty=True)
        scores = score_mask(truth, pred)
        if (row["tags"] != item["tags"] or not {"seconds", "peak_allocated_mib"} <= row.keys()
                or any(row[k] != v for k, v in scores.items())):
            raise SummaryError("逐图场景、耗时显存或像素分数不符")
    if summarize(rows) != record["metrics"]:
        raise SummaryError("运行指标与逐图汇总不符")
    return rows


def _metrics(rows):
    result = summarize(rows)
    missing = {k: None for k in result["overall"]}
    missing["n"] = 0
    result["by_tag"] = {t: result["by_tag"].get(t, missing) for t in TAGS}
    return result


def aggregate(frozen: Path, runs) -> dict:
    data = frozen.read_bytes()
    plan, digest = json.loads(data), sha256(data).hexdigest()
    masks = frozen.parent / "masks"
    _check_plan(plan, masks)
    folds = {}
    baseline = None
    for run in runs:
        record = read_json(run / "run.json")
        i = record["fold"]
        if (record["task"] != "A1" or record["status"] != "completed"
                or record["mode"] != "evaluation" or type(i) is not int
                or i not in range(1, 6) or i in folds):
            raise SummaryError("需要五个不同折的正式完成记录")
        if (record["frozen_sha256"] != digest or type(record["seed"]) is not int
                or record["seed"] != plan["seed"] or record["split"] != plan["folds"][i - 1]):
            raise SummaryError("运行与冻结清单不匹配")
        if baseline is None:
            baseline = record
            settings = _settings(record)
        elif (record["commit"] != baseline["commit"]
              or record["environment"] != baseline["environment"]):
            raise SummaryError("各折代码、权重或运行环境不一致")
        folds[i] = _samples(run, record, plan["items"], masks)
    if len(folds) != 5:
        raise SummaryError("缺少正式运行折")
    metrics = _metrics([r for i in sorted(folds) for r in folds[i]])
    metrics["folds"] = [dict(fold=i, **_metrics(folds[i])) for i in sorted(folds)]
    return dict(task="A1", commit=baseline["commit"], seed=plan["seed"], frozen_sha256=digest,
                environment=settings, split=dict(folds=5, support_per_fold=8,
                                                 evaluation_per_tree=plan["per_tree"]),
                metrics=metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs=5, metavar="RUN")
    args, extra = parser.parse_known_args(argv)
    if extra:
        parser.error("请仅指定 --frozen 和五个运行目录")
    try:
        result = aggregate(args.frozen, args.runs)
        output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    except SummaryError as exc:
        parser.error(str(exc))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        parser.error("请检查必需文件、图像格式和逐图指标")
    print(output)


if __name__ == "__main__":
    main()
