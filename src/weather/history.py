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


def fruit_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:[1-9]|10)_[1-9][0-9]*", value):
        raise ValueError(f"非法果实编号 {value!r}")
    return value


def window_keys(window, cutoff):
    end = week_number(window["origin"])
    if not 3 <= end <= cutoff:
        raise ValueError("预测起点超出可用历史")
    weeks = [week_number(w) for w in window["history"]]
    if weeks != [end - 2, end - 1, end]:
        raise ValueError("只允许按时间连续、截至预测起点的三周")
    fruit = fruit_id(window.get("fruit_id"))
    return [(fruit, w) for w in weeks]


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
        groups = json.loads((ROOT / "protocol/folds.json").read_text(encoding="utf-8"))
        self._folds = {tree: i for i, trees in enumerate(groups, 1) for tree in trees}
        self._fold_ids = frozenset(self._folds.values())
        table = {}
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                week = week_number(row.get("week"))
                if week > cutoff:
                    continue
                key = fruit_id(row.get("fruit_id")), week
                if key in table:
                    raise ValueError(f"气象主键重复 {key}")
                values = tuple(float(row[k]) if row[k] is not None else np.nan for k in FIELDS)
                if np.isinf(values).any():
                    raise ValueError("气象数值溢出")
                table[key] = values
        self._table = MappingProxyType(table)
        self._fruits = frozenset(fruit for fruit, _ in table)

    def _check_fold(self, held_fold):
        if type(held_fold) is not int or held_fold not in self._fold_ids:
            raise ValueError(f"未知留出折 {held_fold!r}")

    def _window(self, row):
        keys = window_keys(row, self.cutoff)
        fruit = keys[0][0]
        if fruit not in self._fruits:
            raise ValueError(f"未知果实编号 {fruit}")
        tree = int(fruit.split("_")[0])
        fold = self._folds[tree]
        if "tree" in row and (type(row["tree"]) is not int or row["tree"] != tree):
            raise ValueError(f"树号与果实编号不符 {fruit}")
        if "fold" in row and (type(row["fold"]) is not int or row["fold"] != fold):
            raise ValueError(f"树号与协议折不符 {fruit}")
        return keys, fold

    def _values(self, keys):
        # 只有已存在的气象行允许字段缺测，不能用全 NaN 伪造缺失的行。
        try:
            return np.asarray([self._table[k] for k in keys], dtype=float)
        except KeyError as exc:
            fruit, week = exc.args[0]
            raise ValueError(f"气象主键缺失 ({fruit}, week_{week:02d})") from exc

    def fit(self, train_windows, *, held_fold):
        """从 train_joint 的当前训练子集估计参数。训练历史重叠的果实周只计一次。"""
        self._check_fold(held_fold)
        keys = set()
        for row in train_windows:
            if "fold" not in row:
                raise ValueError("训练窗口缺少 fold")
            history, fold = self._window(row)
            if fold == held_fold:
                continue
            if history[-1][1] >= self.cutoff:
                raise ValueError("训练起点必须早于截止周")
            keys.update(history)
        if not keys:
            raise ValueError("训练集为空")
        x = self._values(sorted(keys))
        if not np.isfinite(x).any(axis=0).all():
            raise ValueError("存在训练折完全缺失的气象字段")
        mean, std = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
        std[std == 0] = 1
        mean.flags.writeable = std.flags.writeable = False
        return Scale(mean, std, held_fold, self.cutoff, len(keys))

    def batch(self, windows, *, scale=None, held_fold=None):
        """返回 [B,3,4] 值和缺测掩码。标准化时建议显式指定当前实验的留出折。"""
        if held_fold is not None:
            self._check_fold(held_fold)
        if scale is not None:
            self._check_fold(scale.held_fold)
            if scale.cutoff != self.cutoff:
                raise ValueError("标准化参数与截止周不匹配")
            if held_fold is not None and scale.held_fold != held_fold:
                raise ValueError("标准化参数与指定留出折不匹配")

        # 兼容 D1 的整折调用。截止周起点只属于留出折，更早的起点只属于训练折。
        candidates = set(self._fold_ids) if held_fold is None else {held_fold}
        keys = []
        for row in windows:
            history, fold = self._window(row)
            if scale is not None or held_fold is not None:
                if history[-1][1] == self.cutoff:
                    candidates.intersection_update((fold,))
                else:
                    candidates.discard(fold)
                if not candidates:
                    raise ValueError("窗口与留出折不匹配")
            keys.extend(history)
        if scale is not None and keys:
            if scale.held_fold not in candidates:
                raise ValueError("标准化参数与窗口留出折不匹配")
            if len(candidates) != 1:
                raise ValueError("无法唯一确定留出折，请显式传入 held_fold")

        values = self._values(keys).reshape(-1, 3, 4)
        if scale is not None:
            values = (values - scale.mean) / scale.std
        return values.astype(np.float32), np.isnan(values)
