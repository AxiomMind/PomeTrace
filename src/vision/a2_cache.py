"""离线读取 A2 单折、单一截止周的特征。只依赖缓存和公开的树折协议。"""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np

from .insid3_backend import WEIGHT_SHA256


_FOLDS = Path(__file__).resolve().parents[2] / "protocol" / "folds.json"
_ARRAYS = {
    "patches": ((5, 1024, 1024), np.float16),
    "valid": ((5, 1024), np.bool_),
    "coords": ((5, 1024, 2), np.float32),
    "coverage": ((5, 1024), np.float32),
    "boxes": ((5, 4), np.int32),
    "global_cls": ((1024,), np.float16),
    "image_hw": ((2,), np.int32),
}


def config_digest(config):
    """共享写入端与读取端的配置序列化约定。"""
    if not isinstance(config, dict):
        raise ValueError("特征配置须为字典")
    raw = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _tree(fruit_id):
    if not isinstance(fruit_id, str) or not re.fullmatch(r"(?:10|[1-9])_[1-9][0-9]*", fruit_id):
        raise ValueError("非法果实编号")
    return int(fruit_id.split("_")[0])


def _week(value):
    if isinstance(value, str) and re.fullmatch(r"week_(?:0[1-9]|10)", value):
        return int(value[-2:])
    raise ValueError("索引周次须为 week_01 至 week_10")


def _number(value):
    if type(value) is int and 1 <= value <= 10:
        return value
    return _week(value)


def _check_views(data):
    for name, (shape, dtype) in _ARRAYS.items():
        a = data[name]
        if (a.shape != shape or a.dtype != dtype or
                (a.dtype.kind == "f" and not np.isfinite(a).all())):
            raise ValueError(f"{name} 形状、类型或有限性错误")
    coverage, valid = data["coverage"], data["valid"]
    if (coverage.min() < 0 or coverage.max() > 1 or not valid[0].any()
            or not np.array_equal(valid, coverage >= .5)):
        raise ValueError("有效块掩码应与果皮覆盖率 ≥ 0.50 完全一致，全果视图至少有一个有效块")

    h, w = data["image_hw"]
    boxes = data["boxes"]
    left, top, right, bottom = boxes[0].tolist()
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError("全果框超出原图或面积为空")
    # 与 make_views 的四角顺序、60% 向上取整和像素边界坐标一致。
    dw, dh = (3 * (right - left) + 4) // 5, (3 * (bottom - top) + 4) // 5
    corners = [(x, y, x + dw, y + dh)
               for y in (top, bottom - dh) for x in (left, right - dw)]
    if not np.array_equal(boxes[1:], corners):
        raise ValueError("局部视图裁剪框或视图顺序错误")
    xy = np.indices((32, 32))[::-1].reshape(2, -1).T
    centres = boxes[:, None, :2] + (xy + .5) / 32 * (boxes[:, None, 2:] - boxes[:, None, :2])
    if not np.array_equal(data["coords"], centres.astype(np.float32)):
        raise ValueError("图块中心坐标未按原图 xy 及行优先顺序排列")


class FeatureStore:
    """一个实例只读取一个已知配置。load 保留全部格点，history 只打包有效点。"""

    def __init__(self, root, *, fold, cutoff, config_sha256, scope=None, index_sha256=None):
        self.root = Path(root).resolve()
        self.fold, self.cutoff = fold, cutoff
        if (type(fold) is not int or not 1 <= fold <= 5 or
                type(cutoff) is not int or not 1 <= cutoff <= 10):
            raise ValueError("折号须为 1–5，截止周须为 1–10")
        protocol = _FOLDS.read_bytes().replace(b"\r\n", b"\n")
        groups = json.loads(protocol)
        if (len(groups) != 5 or any(len(g) != 2 for g in groups)
                or any(type(t) is not int for g in groups for t in g)
                or sorted(t for g in groups for t in g) != list(range(1, 11))):
            raise ValueError("需要十树五折协议")
        self._held = set(groups[fold - 1])
        raw = self._path("index.json").read_bytes()
        if index_sha256 is not None and hashlib.sha256(raw).hexdigest() != index_sha256:
            raise ValueError("缓存索引摘要不匹配")
        from .a2_allowlist import _unique
        index = json.loads(raw, object_pairs_hook=_unique)
        if (not isinstance(index, dict) or
                any(type(index.get(k)) is not int or index[k] != v
                    for k, v in (("schema", 1), ("fold", fold), ("cutoff", cutoff))) or
                index.get("groups_sha256") != hashlib.sha256(protocol).hexdigest() or
                index.get("weights_sha256") != WEIGHT_SHA256 or
                index.get("config_sha256") != config_sha256 or
                config_digest(index.get("config")) != config_sha256):
            raise ValueError("缓存版本、折号、截止周、权重或配置摘要不匹配")
        self.config_sha256 = config_sha256
        self.groups = tuple(map(tuple, groups))
        self.training_allowed = index.get("training_allowed") is True
        self.index_verified = index_sha256 is not None
        self.config = index["config"]
        if scope is None and ("allowlist_sha256" in self.config or "frozen_sha256" in self.config):
            raise ValueError("本缓存必须提供开发许可")
        if self.config.get("revision") == "visual-v2" and index_sha256 is None:
            raise ValueError("历史交接批次需要独立核对索引摘要")
        if scope is not None:
            scope.check_config(fold, cutoff, index["groups_sha256"], self.config)
        self.entries = index.get("entries")
        if not isinstance(self.entries, list):
            raise ValueError("缓存索引缺少 entries 列表")
        # 调用者在遍历 entries 时附加的字段不得影响后续路径或文件校验。
        self._files = {}
        for entry in self.entries:
            self._register(entry)
        self._permitted = None
        if scope is not None:
            self.entries = [e for e in self.entries if scope.accepts(e)]
            if not self.entries:
                raise ValueError("本批次没有许可内的就绪特征")
            self._permitted = frozenset((r["fruit_id"], r["week"]) for r in self.entries)
            self._files = {f"{w}__{f}": self._files[f"{w}__{f}"] for f, w in self._permitted}

    def _path(self, name):
        path = self.root / name
        if path.resolve() != path:
            raise ValueError("缓存路径不得重定向")
        return path

    def _check_role(self, fruit, role):
        if role != ("eval" if _tree(fruit) in self._held else "train"):
            raise ValueError("果实所属树与训练或留出角色不一致")

    def _register(self, row):
        if not isinstance(row, dict):
            raise ValueError("索引条目须为字典")
        fruit, week = row.get("fruit_id"), row.get("week")
        self._check_role(fruit, row.get("role"))
        t = _week(week)
        key = f"{week}__{fruit}"
        if t > self.cutoff or key in self._files or type(row.get("is_pilot")) is not bool:
            raise ValueError(f"{key} 超过截止周、重复或缺少试标标记")
        ready = row.get("status") == "ready"
        if not ready and row.get("status") != "review":
            raise ValueError(f"{key} 状态无效")
        supports = row.get("support")
        if not isinstance(supports, list) or (ready and not supports):
            raise ValueError(f"{key} 缺少参考图清单")
        seen = set()
        for ref in supports:
            if not isinstance(ref, dict):
                raise ValueError("参考图记录须为字典")
            other, when = ref.get("fruit_id"), ref.get("week")
            self._check_role(other, "train")
            if other == fruit or _week(when) > t or (other, when) in seen:
                raise ValueError(f"{key} 含同果、未来周或重复参考图")
            seen.add((other, when))
        path, digest = row.get("path"), row.get("sha256")
        if ready or path or digest:
            if (path != key + ".npz" or not isinstance(digest, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                raise ValueError(f"{key} 的文件名或摘要无效")
        self._files[key] = digest if ready else None

    def load(self, fruit_id, week, *, role):
        """B 可直接用 valid 索引 patches 和 coords。待复核条目没有可交接特征。"""
        self._check_role(fruit_id, role)
        t = _number(week)
        if t > self.cutoff:
            raise ValueError("读取周次超过缓存截止周")
        if self._permitted is not None and (fruit_id, f"week_{t:02d}") not in self._permitted:
            raise ValueError("果周不在本批获准的就绪特征内")
        key = f"week_{t:02d}__{fruit_id}"
        digest = self._files[key]
        if digest is None:
            raise ValueError(f"{key} 仍待复核")
        raw = self._path(key + ".npz").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"{key} 文件摘要不符")
        meta = dict(key=key, fold=self.fold, cutoff=self.cutoff,
                    weights_sha256=WEIGHT_SHA256, config_sha256=self.config_sha256)
        archive = np.load(BytesIO(raw), allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("需要 NPZ 文件")
        with archive:
            names = _ARRAYS.keys() | meta.keys()
            if set(archive.files) != names or len(archive.files) != len(names):
                raise ValueError(f"{key} NPZ 字段缺失、重复或多余")
            data = {k: archive[k] for k in names}
        for field, expected in meta.items():
            value = data[field]
            if value.shape or type(value.item()) is not type(expected) or value.item() != expected:
                raise ValueError(f"{key} 内部 {field} 与缓存索引不一致")
        _check_views(data)
        return data

    def history(self, fruit_ids, end_week, *, role):
        """按 t−2、t−1、t 返回 D 的批次。缺失或待复核整周屏蔽，文件损坏直接报错。"""
        if _number(end_week) != self.cutoff:
            raise ValueError("预测起点必须等于本缓存截止周")
        fruits = list(fruit_ids)
        if not fruits or len(set(fruits)) != len(fruits):
            raise ValueError("需要非空、无重复的果实编号列表")
        frames = []
        k = 0
        for b, fruit in enumerate(fruits):
            self._check_role(fruit, role)
            if self._permitted is not None and not any(f == fruit for f, _ in self._permitted):
                raise ValueError("该果实无获准的就绪特征")
            for t, week in enumerate(range(self.cutoff - 2, self.cutoff + 1)):
                if week < 1 or self._files.get(f"week_{week:02d}__{fruit}") is None:
                    continue
                item = self.load(fruit, week, role=role)
                views, cells = np.nonzero(item["valid"])
                frames.append((b, t, views, item["patches"][views, cells],
                               item["coords"][views, cells]))
                k = max(k, len(views))
        shape = (len(fruits), 3, k)
        patches = np.zeros((*shape, 1024), dtype=np.float16)
        coords = np.zeros((*shape, 2), dtype=np.float32)
        view_id = np.full(shape, -1, dtype=np.int8)
        for b, t, views, features, xy in frames:
            n = len(views)
            patches[b, t, :n] = features
            coords[b, t, :n] = xy
            view_id[b, t, :n] = views
        valid = view_id >= 0
        return dict(patches=patches, coords=coords, view_id=view_id, valid=valid,
                    history_valid=valid.any(axis=-1))
