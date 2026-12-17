"""三周历史天气接口。输入标准协议窗口，缺测位为 True，原值保留 NaN。"""
from dataclasses import dataclass
import json
from pathlib import Path
import re
from types import MappingProxyType

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ("temp", "rh", "precip_rate", "solar_rad")


def week_number(value):
    if not isinstance(value, str) or not re.fullmatch(r"week_(0[1-9]|1[0-4])", value):
        raise ValueError(f"非法周次 {value!r}")
    return int(value[-2:])


def window_keys(window, cutoff):
    end = week_number(window["origin"])
    if not 3 <= end <= cutoff:
        raise ValueError("预测起点超出可用历史")
    weeks = [week_number(w) for w in window["history"]]
    if weeks != [end - 2, end - 1, end]:
        raise ValueError("只允许按时间连续、截至预测起点的三周")
    return [(window["fruit_id"], w) for w in weeks]


@dataclass(frozen=True)
class Scale:
    mean: np.ndarray
    std: np.ndarray
    held_fold: int
    cutoff: int
    n_keys: int


class WeatherHistory:
    """只读索引。第 11 到 14 周不纳入索引，开发时可以指定更早的截止周。"""

    def __init__(self, path=ROOT / "local/weather_all.jsonl", *, cutoff=10):
        if type(cutoff) is not int or not 3 <= cutoff <= 10:
            raise ValueError("截止周必须在 3 到 10 之间")
        self.cutoff = cutoff
        table = {}
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                week = week_number(row["week"])
                if week > cutoff:
                    continue
                key = row["fruit_id"], week
                if key in table:
                    raise ValueError(f"气象主键重复 {key}")
                values = tuple(float(row[k]) if row[k] is not None else np.nan for k in FIELDS)
                if np.isinf(values).any():
                    raise ValueError("气象数值溢出")
                table[key] = values
        self._table = MappingProxyType(table)

    def _values(self, keys):
        return np.asarray([self._table.get(k, (np.nan,) * 4) for k in keys], dtype=float)

    def fit(self, train_windows, *, held_fold):
        """从 train_joint 的当前训练子集估计参数。训练历史重叠的果实周只计一次。"""
        groups = json.loads((ROOT / "protocol/folds.json").read_text(encoding="utf-8"))
        if held_fold not in range(1, len(groups) + 1):
            raise ValueError("未知留出折")
        keys = set()
        for row in train_windows:
            fold = row["fold"]
            tree = int(row["fruit_id"].split("_")[0])
            if fold not in range(1, len(groups) + 1) or tree not in groups[fold - 1]:
                raise ValueError("树号与协议折不符")
            if fold == held_fold:
                continue
            if week_number(row["origin"]) >= self.cutoff:
                raise ValueError("训练起点必须早于截止周")
            keys.update(window_keys(row, self.cutoff))
        if not keys:
            raise ValueError("训练集为空")
        x = self._values(sorted(keys))
        if not np.isfinite(x).any(axis=0).all():
            raise ValueError("存在训练折完全缺失的气象字段")
        mean, std = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
        std[std == 0] = 1
        mean.flags.writeable = std.flags.writeable = False
        return Scale(mean, std, held_fold, self.cutoff, len(keys))

    def batch(self, windows, *, scale=None):
        """按输入顺序返回两个 [B,3,4] 数组。只取历史，不读取目标周或标签。"""
        keys = [k for row in windows for k in window_keys(row, self.cutoff)]
        values = self._values(keys).reshape(-1, 3, 4)
        if scale is not None:
            if scale.cutoff != self.cutoff:
                raise ValueError("标准化参数与截止周不匹配")
            values = (values - scale.mean) / scale.std
        return values.astype(np.float32), np.isnan(values)
