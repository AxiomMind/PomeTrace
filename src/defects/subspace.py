"""B2 果皮异常基线。复核通过的训练块按果均衡抽样，残差不代表病害概率。"""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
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
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(raw).hexdigest()


def parse_json(raw):
    def unique(pairs):
        out = dict(pairs)
        require(len(out) == len(pairs), "JSON 字段重复")
        return out
    return json.loads(raw, object_pairs_hook=unique)


def valid_sha(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _groups(groups):
    require(isinstance(groups, list) and len(groups) == 5
            and all(isinstance(g, list) and len(g) == 2 for g in groups)
            and all(type(t) is int for g in groups for t in g)
            and sorted(sum(groups, [])) == list(range(1, 11)), "树折配置无效")
    return groups


def _protocol_keys(protocol, name, targets=False):
    keys, pilot = set(), set()
    for line in (protocol / name).read_bytes().splitlines():
        row = parse_json(line)
        fid, w = row["fruit_id"], row["week"]
        tree(fid)
        require(isinstance(w, str) and re.fullmatch(r"week_(?:0[1-9]|1[0-4])", w)
                and (fid, w) not in keys, "协议果周重复或无效")
        if targets:
            require(int(w[-2:]) > 10, "预测目标周次无效")
        elif row["co_review"] is not None:
            pilot.add(fid)
        keys.add((fid, w))
    require(keys, "空协议")
    return keys, pilot


def _a1_keys(plan, groups, valid, blocked, fold, reconstructed):
    """A1 支持和验收整果都不在开发名单。另行从 A1 计划验证分折和支持键。"""
    require(type(plan.get("seed")) is int and plan["seed"] == 17
            and type(plan.get("per_tree")) is int and plan["per_tree"] == 3
            and len(plan["folds"]) == 5, "A1 计划参数错误")
    all_fruits, items = set(), plan["items"]
    for key, row in items.items():
        w, fid = key.split("__")
        require(week_number(w) <= 10 and (fid, w) in valid and fid not in blocked
                and fid not in all_fruits and type(row["tree"]) is int and tree(fid) == row["tree"]
                and row["role"] in ("support", "evaluation"), "A1 重复、越界、混入试标或角色错误")
        if not reconstructed:
            require(valid_sha(row.get("image_sha256")) and valid_sha(row.get("mask_sha256")),
                    "正式 A1 冻结文件须含图像和掩膜摘要")
        all_fruits.add(fid)
    for role, count in (("support", 1), ("evaluation", 3)):
        trees = {k: r["tree"] for k, r in items.items() if r["role"] == role}
        require(Counter(trees.values()) == {t: count for t in range(1, 11)}, "A1 每树配额不符")
        for held, split in zip(groups, plan["folds"]):
            expected = {k for k, t in trees.items() if (t in held) == (role == "evaluation")}
            require(isinstance(split[role], list) and sorted(split[role]) == sorted(expected),
                    "A1 支持/验收树不符合协议")
    # 全量重训没有留出树。显式选冻结计划的支持项，绝不访问 folds[-1]。
    keys = ([k for k, r in items.items() if r["role"] == "support"]
            if fold == 0 else plan["folds"][fold-1]["support"])
    supports = tuple(tuple(k.split("__")[::-1]) for k in keys)
    return all_fruits, supports


@dataclass(frozen=True)
class Scope:
    fold: int
    origin: int
    config: str
    held: frozenset
    targets: frozenset
    permitted: frozenset

    support: frozenset = frozenset()
    groups_sha256: str = ""
    frozen_sha256: str = ""
    allowlist_sha256: str = ""
    reconstructed: bool = False
    policy_pins: tuple = ()
    held_candidates: frozenset = frozenset()  # 双版交集中留出的键。仅用于否决越界，不能作为许可。
    support_order: tuple = ()  # Preserve the order in the pinned A1 plan for refreshed A2 features.

    # Pinned A2 job lineage for later folds. No training or reuse authority.
    refresh: Mapping | None = field(default=None, hash=False, repr=False)

    @classmethod
    def from_files(cls, protocol, policies, fold, origin, config, *, a1_plan=None,
                   a1_plan_sha256=None, frozen_sha256=None, reconstructed_for_smoke=False):
        """核对独立摘要。过渡期须使用两份不同的许可，重建 A1 计划只供历史联调。"""
        require(type(fold) is int and 1 <= fold <= 5, "常规入口只接受第 1 至 5 折")
        return cls._load(protocol, policies, fold, origin, config, a1_plan, a1_plan_sha256,
                         frozen_sha256, reconstructed_for_smoke)

    @classmethod
    def for_refit(cls, protocol, policies, config, *, a1_plan, a1_plan_sha256):
        """D3 全开发树范围。目标果仍被排除，只有独立推理出口可以读取三周特征。"""
        return cls._load(protocol, policies, 0, 10, config, a1_plan, a1_plan_sha256,
                         a1_plan_sha256, False)

    @classmethod
    def _load(cls, protocol, policies, fold, origin, config, a1_plan, a1_plan_sha256,
              frozen_sha256, reconstructed_for_smoke):
        try:
            policies = tuple(policies)
        except TypeError as exc:
            raise ValueError("开发许可必须提供原版和候选版") from exc
        require(len(policies) == 2, "过渡期只接受原版和候选版两份开发许可")
        for entry in policies:
            require(isinstance(entry, (list, tuple)) and len(entry) == 2
                    and isinstance(entry[0], (str, Path)) and entry[0]
                    and valid_sha(entry[1]), "开发许可必须包含路径和独立 SHA-256")
        pins = tuple(sorted(pin for _, pin in policies))
        require(pins[0] != pins[1], "开发许可摘要重复")
        require(type(fold) is int and 0 <= fold <= 5 and type(origin) is int
                and 1 <= origin <= 10 and valid_sha(config),
                "缺少有效折、起点或特征版本")
        require(a1_plan and valid_sha(a1_plan_sha256) and valid_sha(frozen_sha256)
                and type(reconstructed_for_smoke) is bool
                and (reconstructed_for_smoke or a1_plan_sha256 == frozen_sha256), "缺少 A1 独立凭据")
        protocol = Path(protocol)
        groups_raw = (protocol / "folds.json").read_bytes().replace(b"\r\n", b"\n")
        groups_sha = sha256(groups_raw).hexdigest()
        groups = _groups(parse_json(groups_raw))
        held = frozenset() if fold == 0 else frozenset(groups[fold-1])
        target_keys, _ = _protocol_keys(protocol, "targets_11_14.jsonl", targets=True)
        targets = frozenset(fid for fid, _ in target_keys)
        if fold == 0:
            require(len(targets) == 17 and target_keys ==
                    {(f, f"week_{t}") for f in targets for t in range(11, 15)},
                    "全量重训要求协议中恰好 17 颗目标果，每果 4 个预测周")
        valid, pilot = _protocol_keys(protocol, "labels_template.jsonl")
        require(targets.isdisjoint(fid for fid, _ in valid), "目标果不能进入开发协议")
        raw = Path(a1_plan).read_bytes()
        require(sha256(raw).hexdigest() == a1_plan_sha256, "A1 计划摘要错误")
        a1, support = _a1_keys(parse_json(raw), groups, valid, targets | pilot, fold,
                               reconstructed_for_smoke)
        excluded = targets | pilot | a1
        versions = set()
        for path, expected in policies:
            raw = Path(path).read_bytes()
            require(sha256(raw).hexdigest() == expected, "开发许可摘要不符")
            data = parse_json(raw)
            require(isinstance(data, dict) and set(data) == {"version", "groups", "allowed"}
                    and _groups(data["groups"]) == groups and data["version"] == "B1-holdout-v1"
                    and isinstance(data["allowed"], dict) and data["allowed"], "许可格式、版本或折不符")
            selected = set()
            for fid, weeks in data["allowed"].items():
                tree(fid)
                require(fid not in excluded and isinstance(weeks, list) and weeks,
                        "许可混入试标、A1、目标果或有空周次")
                for w in weeks:
                    week_number(w)
                    require((fid, w) in valid and (fid, w) not in selected, "许可超出协议或重复")
                    selected.add((fid, w))
            keys = frozenset(selected)
            require(keys not in versions, "不能重复使用相同内容的白名单")
            versions.add(keys)
        # 在折/周过滤前比较完整内容，避免合法的两版在当前折筛选后恰好相同。
        visible = frozenset((f, w) for f, w in frozenset.intersection(*versions)
                            if week_number(w) <= origin)
        allowed = frozenset((f, w) for f, w in visible if tree(f) not in held)
        require(allowed, "本折无可用训练键")
        context = [fold, origin, groups_sha, frozen_sha256, list(pins)]
        return cls(fold, origin, config, held, targets, allowed, frozenset(support), groups_sha,
                   frozen_sha256, fingerprint(context), reconstructed_for_smoke, pins, visible - allowed,
                   support_order=support)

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
    return _fit_normal(frames, scope, query_fruits=query_fruits, through=through, rank=rank,
                       per_fruit=per_fruit, seed=seed, synthetic_refit=False)


def _fit_normal(frames, scope, *, query_fruits, through, rank, per_fruit, seed, synthetic_refit):
    require(type(synthetic_refit) is bool and (not synthetic_refit or scope.fold == 0),
            "模拟重训不得进入常规折")
    require(not scope.reconstructed, "重建的 A1 只允许历史联调，禁止真实正常库拟合")
    require(query_fruits is not None and not isinstance(query_fruits, (str, bytes)), "查询果须为集合")
    query_fruits = frozenset(query_fruits)
    for fid in query_fruits:
        tree(fid)
    require(type(through) is int and 1 <= through <= scope.origin and query_fruits
            and type(rank) is int and rank > 0 and type(per_fruit) is int and per_fruit > 0,
            "需要查询果、合法截止周、正秩及抽样上限")
    by_fruit = defaultdict(list)
    seen = set()
    for r in sorted(frames, key=lambda r: (r.fruit_id, r.week)):
        key = r.fruit_id, r.week
        scope.check(*key)
        require(type(r.fold) is int and type(r.origin) is int
                and (r.fold, r.origin, r.config) == (scope.fold, scope.origin, scope.config)
                and key not in seen and r.fruit_id not in query_fruits and week_number(r.week) <= through,
                "重复帧、查询果、时间或版本冲突")
        require(r.reviewed is True and r.training_allowed is (not synthetic_refit) and type(r.stage) is int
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
    # 全部向量相同（含仅尺度不同）时，float32 累加舍入可制造虚假的秩 1。
    require(np.ptp(x, axis=0).max() > 8 * np.finfo(x.dtype).eps, "正常库缺少有效变化")
    mean = x.mean(0)
    _, values, axes = np.linalg.svd(x - mean, full_matrices=False)
    require(values[rank-1] > values[0] * max(x.shape) * np.finfo(x.dtype).eps, "正常库有效秩不足")
    audit = dict(fold=scope.fold, origin=scope.origin, config=scope.config, seed=seed, rank=rank,
                 normal_max_week=max(week_number(w) for _, w in seen), fruits=len(by_fruit),
                 frames=len(seen), per_fruit=n, count=len(x), keys_sha256=fingerprint(sorted(seen)),
                 selection_sha256=fingerprint(indices), policy_sha256=fingerprint(sorted(scope.permitted)),
                 vectors_sha256=sha256(x.tobytes()).hexdigest())
    if synthetic_refit:
        audit.update(synthetic=True, training_allowed=False)
    if scope.policy_pins:
        # 真实协议的准入依据与查询范围独立留档。仅筛后键摘要无法区分不同许可版本。
        audit.update(training_allowed=not synthetic_refit, policy_pins=list(scope.policy_pins), allowlist_sha256=scope.allowlist_sha256,
                     groups_sha256=scope.groups_sha256, frozen_sha256=scope.frozen_sha256,
                     through=through, query_fruits_sha256=fingerprint(sorted(query_fruits)))
    return NormalSpace(mean, axes[:rank].copy(), frozenset(by_fruit), scope, audit)
