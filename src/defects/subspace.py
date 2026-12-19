"""B2 果皮异常基线。复核通过的训练块按果均衡抽样，残差不代表病害概率。"""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def week_number(week):
    require(isinstance(week, str) and re.fullmatch(r"week_(0[1-9]|10)", week), "周次越界")
    return int(week[-2:])


def tree(fid):
    require(isinstance(fid, str) and re.fullmatch(r"(10|[1-9])_[1-9][0-9]*", fid), "果实编号错误")
    return int(fid.split("_")[0])


def fingerprint(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


@dataclass(frozen=True)
class Scope:
    fold: int
    origin: int
    config: str
    held: frozenset
    targets: frozenset
    permitted: frozenset

    @classmethod
    def from_files(cls, protocol, policies, fold, origin, config):
        """逐键取许可交集，同时核对协议分折、试标和预测目标。摘要由交接方单独提供。"""
        policies = tuple(policies or ())
        protocol = Path(protocol)
        groups = json.loads((protocol / "folds.json").read_bytes())
        require(len(groups) == 5 and all(len(g) == 2 for g in groups)
                and sorted(sum(groups, [])) == list(range(1, 11)), "树折配置无效")
        require(type(fold) is int and 1 <= fold <= 5 and type(origin) is int
                and 1 <= origin <= 10 and config and policies, "缺少有效折、起点、特征版本或许可")
        held = frozenset(groups[fold-1])

        def records(name):
            return [json.loads(line) for line in (protocol / name).read_bytes().splitlines()]

        targets = frozenset(r["fruit_id"] for r in records("targets_11_14.jsonl"))
        original = records("labels_template.jsonl")
        pilot = {r["fruit_id"] for r in original if r["co_review"]}
        valid = {(r["fruit_id"], r["week"]) for r in original}
        allowed = set(valid)
        for path, expected in policies:
            raw = Path(path).read_bytes()
            require(sha256(raw).hexdigest() == expected, "开发许可摘要不符")
            data = json.loads(raw)
            require(data["groups"] == groups and data["version"] == "B1-holdout-v1", "许可版本或折不符")
            selected = set()
            for fid, weeks in data["allowed"].items():
                require(fid not in targets | pilot and weeks and len(weeks) == len(set(weeks)),
                        "许可混入试标、目标果或周次重复")
                for w in weeks:
                    require((fid, w) in valid, "许可超出协议")
                    if week_number(w) <= origin and tree(fid) not in held:
                        selected.add((fid, w))
            allowed.intersection_update(selected)
        require(allowed, "无可用训练键")
        return cls(fold, origin, config, held, targets, frozenset(allowed))

    def check(self, fid, week):
        require((fid, week) in self.permitted and tree(fid) not in self.held
                and fid not in self.targets and week_number(week) <= self.origin,
                "正常库键未获许可或涉及留出树、目标果、未来周")


@dataclass(frozen=True)
class NormalFrame:
    fruit_id: str
    week: str
    fold: int
    origin: int
    config: str
    patches: np.ndarray       # 已移除无效格点，保留 A2 有效前缀顺序
    stage: int
    scratch: int
    reviewed: bool
    training_allowed: bool


def unit(x):
    x = np.asarray(x)
    require(x.ndim == 2 and min(x.shape) > 0 and x.dtype.kind == "f", "需要非空二维浮点特征")
    x = x.astype(np.float32, copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    require(np.isfinite(norms).all() and (norms > 0).all(), "有效特征含非有限值或全零块")
    return x / norms


@dataclass(frozen=True)
class NormalSpace:
    mean: np.ndarray
    axes: np.ndarray
    members: frozenset
    scope: Scope
    audit: dict

    def residual(self, patches, *, fruit_id, week, fold, origin, config):
        """查询果可以来自留出折，但绝不能出现在该次正常库内。"""
        tree(fruit_id)
        require((fold, origin, config) == (self.scope.fold, self.scope.origin, self.scope.config),
                "投影缓存折、起点或版本不符")
        require(fruit_id not in self.members and
                self.audit["normal_max_week"] <= week_number(week) <= origin, "同果或跨时间泄漏")
        x = unit(patches)
        require(x.shape[1] == self.mean.size, "特征宽度不符")
        centered = x - self.mean
        return np.linalg.norm(centered - (centered @ self.axes.T) @ self.axes, axis=1, keepdims=True)

    def save_audit(self, path):
        with Path(path).open("x", encoding="utf8") as stream:
            json.dump(self.audit, stream, indent=2, sort_keys=True)


def fit_normal(frames, scope, *, query_fruits, through, rank=16, per_fruit=256, seed=17):
    """每颗果贡献相同数量。through 不晚于待处理最早图像周，输入必须全部合格。"""
    require(type(through) is int and 1 <= through <= scope.origin and query_fruits
            and type(rank) is int and rank > 0 and type(per_fruit) is int and per_fruit > 0,
            "需要查询果、合法截止周、正秩及抽样上限")
    by_fruit = defaultdict(list)
    seen = set()
    for r in sorted(frames, key=lambda r: (r.fruit_id, r.week)):
        key = r.fruit_id, r.week
        scope.check(*key)
        require((r.fold, r.origin, r.config) == (scope.fold, scope.origin, scope.config)
                and key not in seen and r.fruit_id not in query_fruits and week_number(r.week) <= through,
                "重复帧、查询果、时间或版本冲突")
        require(r.reviewed is True and r.training_allowed is True and type(r.stage) is int
                and type(r.scratch) is int and r.stage == r.scratch == 0, "仅允许授权、审定的健康无划痕帧")
        unit(r.patches)
        by_fruit[r.fruit_id].append(r.patches)
        seen.add(key)
    require(seen, "正常库为空")
    n = min(per_fruit, min(sum(map(len, parts)) for parts in by_fruit.values()))
    rng = np.random.default_rng(seed)
    selected, indices = [], []
    for fid, parts in by_fruit.items():
        x = np.concatenate(parts)
        chosen = np.sort(rng.choice(len(x), size=n, replace=False))
        indices.append((fid, list(map(len, parts)), chosen.tolist()))
        selected.append(x[chosen])
    x = unit(np.concatenate(selected))
    require(rank < min(x.shape), "样本量或维度不足")
    mean = x.mean(0)
    _, values, axes = np.linalg.svd(x - mean, full_matrices=False)
    require(values[rank-1] > values[0] * max(x.shape) * np.finfo(x.dtype).eps, "正常库有效秩不足")
    audit = dict(fold=scope.fold, origin=scope.origin, config=scope.config, seed=seed, rank=rank,
                 normal_max_week=max(week_number(w) for _, w in seen), fruits=len(by_fruit),
                 frames=len(seen), per_fruit=n, count=len(x), keys_sha256=fingerprint(sorted(seen)),
                 selection_sha256=fingerprint(indices), policy_sha256=fingerprint(sorted(scope.permitted)),
                 vectors_sha256=sha256(x.tobytes()).hexdigest())
    return NormalSpace(mean, axes[:rank].copy(), frozenset(by_fruit), scope, audit)
