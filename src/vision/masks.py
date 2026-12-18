"""A1 果皮掩膜。使用原图像素坐标，不做缩放或阈值化。"""
from collections import defaultdict
from math import isfinite
from numbers import Real
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image


def _check_array(mask: np.ndarray) -> None:
    if (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
            or mask.ndim != 2 or not mask.size):
        raise ValueError("掩膜须为有宽高的二维布尔数组")


def load_mask(path: Path, size: tuple[int, int], *, allow_empty=False) -> np.ndarray:
    """按 PIL 的 (宽, 高) 校验单帧 PNG。仅预测图允许显式接受空掩膜。"""
    with Image.open(path) as image:
        if image.format != "PNG" or image.n_frames != 1 or image.size != size:
            raise ValueError(f"{path} 须为原图尺寸 {size} 的单帧 PNG")
        if image.mode in ("L", "I;16", "I") and "transparency" not in image.info:
            pixels = np.asarray(image)
            if np.any((pixels != 0) & (pixels != 255)):
                raise ValueError(f"{path} 掩膜只允许 0 和 255")
        else:
            rgba = image.convert("RGBA")
            colors = rgba.getcolors(maxcolors=2)
            allowed = {(0, 0, 0, 255), (255, 255, 255, 255)}
            if not colors or any(color not in allowed for _, color in colors):
                raise ValueError(f"{path} 掩膜只允许完全不透明的黑白像素")
            pixels = np.asarray(rgba.getchannel("R"))
    mask = pixels == 255
    if not allow_empty and not mask.any():
        raise ValueError(f"{path} 参考掩膜缺少前景")
    return mask


def save_mask(path: Path, mask: np.ndarray) -> None:
    """写入灰度 PNG，可保存零前景的预测，拒绝覆盖已有文件。"""
    _check_array(mask)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        Image.fromarray(mask.astype(np.uint8) * 255).save(stream, format="PNG")


def score_mask(truth: np.ndarray, prediction: np.ndarray) -> dict:
    """零交集计作漏果代理，包含预测为空和完全错位的情况，错果仍需人工复核。"""
    _check_array(truth)
    _check_array(prediction)
    if truth.shape != prediction.shape:
        raise ValueError("真值和预测掩膜尺寸不一致")
    reference = int(np.count_nonzero(truth))
    if not reference:
        raise ValueError("真值掩膜缺少前景")
    overlap = int(np.count_nonzero(truth & prediction))
    total = reference + int(np.count_nonzero(prediction))
    return {"iou": overlap / (total - overlap), "dice": 2 * overlap / total,
            "miss": overlap == 0}


def _group_metrics(group):
    misses = sum(row["miss"] for row in group)
    result = {
        "n": len(group),
        "iou": fmean(row["iou"] for row in group),
        "dice": fmean(row["dice"] for row in group),
        "misses": misses,
        "miss_rate": misses / len(group),
    }
    if "seconds" in group[0]:
        result["mean_seconds"] = fmean(row["seconds"] for row in group)
        result["max_peak_allocated_mib"] = float(max(row["peak_allocated_mib"] for row in group))
    return result


def summarize(rows) -> dict:
    """逐图宏平均。每图可有多个场景标签，耗时和显存须覆盖同一批全部图像。"""
    rows = list(rows)
    if not rows:
        raise ValueError("不能汇总空验收集")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("每张图的记录须为字典")
    by_tag = defaultdict(list)
    scores = ("iou", "dice")
    timing = ("seconds", "peak_allocated_mib")
    timed = any(field in row for row in rows for field in timing)
    fields = scores + timing if timed else scores
    for row in rows:
        for field in fields:
            value = row.get(field)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not isfinite(value) or value < 0 or (field in scores and value > 1)):
                raise ValueError(f"{field} 缺失或无效")
        if not isinstance(row.get("miss"), bool):
            raise ValueError("miss 应为布尔值")
        if any((row[field] == 0) != row["miss"] for field in scores):
            raise ValueError("零交集标记与 IoU 或 Dice 不符")
        tags = row.get("tags")
        if (not isinstance(tags, list) or any(not isinstance(t, str) or not t.strip() for t in tags)
                or len(set(tags)) != len(tags)):
            raise ValueError("tags 应为不重复的场景标签列表")
        for tag in tags:
            by_tag[tag].append(row)
    return {"overall": _group_metrics(rows),
            "by_tag": {tag: _group_metrics(group) for tag, group in by_tag.items()}}
