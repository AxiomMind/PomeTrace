"""A2 开发许可交集。只读协议和索引，不读取标签值、照片或特征，不授予监督训练权限。"""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .a2_plan import ROOT, _check_protocol, _groups_sha, _limits, _tree, _week
from .plan import new_json, read_json, sha256


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("许可或协议中有重复字段")
    return result


def _protocol_rows(path):
    seen = set()
    with path.open(encoding="utf-8-sig") as src:
        for line in src:
            row = json.loads(line, object_pairs_hook=_unique)
            fruit, week = row["fruit_id"], row["week"]
            _tree(fruit)
            _week(week)
            if (fruit, week) in seen:
                raise ValueError("协议中有重复果周")
            seen.add((fruit, week))
            yield (fruit, week), row
    if not seen:
        raise ValueError("协议文件为空")


@dataclass(frozen=True)
class DevelopmentScope:
    fold: int
    cutoff: int
    groups_sha256: str
    frozen_sha256: str
    digest: str
    permitted: frozenset
    support: frozenset
    held_candidates: frozenset = frozenset()  # ceiling only; never a grant

    def check_plan(self, plan):
        if ((plan["fold"], plan["cutoff"], plan["groups_sha256"], plan["frozen_sha256"],
             plan.get("allowlist_sha256")) !=
                (self.fold, self.cutoff, self.groups_sha256, self.frozen_sha256, self.digest)
                or any((r["fruit_id"], r["week"]) not in self.permitted for r in plan["items"])):
            raise ValueError("计划版本不符或图像未获开发许可")

    def check_config(self, fold, cutoff, groups_sha256, config):
        if ((fold, cutoff, groups_sha256, config.get("frozen_sha256")) !=
                (self.fold, self.cutoff, self.groups_sha256, self.frozen_sha256)
                or config.get("groups_sha256") != groups_sha256
                or config.get("allowlist_sha256", self.digest) != self.digest):
            raise ValueError("开发许可与缓存的折、截止周、A1 或版本不符")

    def accepts(self, row):
        """先筛查询键。A1 支持图有独立冻结清单，不取开发白名单。"""
        fid, week = row["fruit_id"], row["week"]
        if (fid, week) not in self.permitted or row["status"] != "ready":
            return False
        expected = {(f, w) for f, w in self.support if f != fid and w <= week}
        actual = [(r["fruit_id"], r["week"]) for r in row["support"]]
        if (row["role"] != "train" or row["is_pilot"] is not False or not expected
                or len(actual) != len(expected) or set(actual) != expected):
            raise ValueError("开发缓存的角色、试标标记或冻结支持图不符")
        return True


def _policy(path, expected, groups, valid, excluded):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("开发许可文件摘要不匹配")
    data = json.loads(raw, object_pairs_hook=_unique)
    if (not isinstance(data, dict) or data.get("version") != "B1-holdout-v1"
            or data.get("groups") != groups
            or any(type(t) is not int for pair in data["groups"] for t in pair)
            or not isinstance(data.get("allowed"), dict)):
        raise ValueError("开发许可版本、树折或结构不符")
    keys = set()
    for fruit, weeks in data["allowed"].items():
        _tree(fruit)
        if fruit in excluded or not isinstance(weeks, list) or not weeks:
            raise ValueError("开发许可混入试标、A1、目标果或空周次")
        for week in weeks:
            key = (fruit, week)
            if _week(week) > 10 or key not in valid or key in keys:
                raise ValueError("开发许可含未知、重复或越界果周")
            keys.add(key)
    return frozenset(keys)


def load_scope(root, policies, *, fold, cutoff):
    """核准前保留所有旧版否决。各份文件和独立取得的 SHA-256 一一配对。"""
    _limits(fold, cutoff)
    root = Path(root)
    protocol = root / "protocol"
    groups_path, frozen_path = protocol / "folds.json", root / "local/a1/frozen.json"
    groups, frozen = read_json(groups_path), read_json(frozen_path)
    excluded = _check_protocol(frozen, groups)
    valid = set()
    for key, row in _protocol_rows(protocol / "labels_template.jsonl"):
        valid.add(key)
        if row["co_review"] is not None:
            excluded.add(key[0])
    for (fruit, week), _ in _protocol_rows(protocol / "targets_11_14.jsonl"):
        if _week(week) <= 10:
            raise ValueError("目标协议周次错误")
        excluded.add(fruit)

    versions = {}
    for path, pin in policies:
        keys = _policy(path, pin, groups, valid, excluded)
        if keys in versions:
            raise ValueError("不能重复使用同一版许可")
        versions[keys] = pin
    if len(versions) != 2:
        raise ValueError("过渡期须同时提供原许可和候选许可")
    held = groups[fold - 1]
    common = frozenset.intersection(*versions)
    permitted = frozenset((f, w) for f, w in common if _tree(f) not in held and _week(w) <= cutoff)
    if not permitted:
        raise ValueError("本折、截止周没有获准的开发键")
    support = frozenset(tuple(k.split("__")[::-1]) for k in frozen["folds"][fold - 1]["support"])
    groups_sha, frozen_sha = _groups_sha(groups_path), sha256(frozen_path)
    context = [fold, cutoff, groups_sha, frozen_sha, sorted(versions.values())]
    digest = hashlib.sha256(json.dumps(context, separators=(",", ":")).encode()).hexdigest()
    candidates = frozenset((f, w) for f, w in common if _tree(f) in held and 8 <= _week(w) <= cutoff)
    return DevelopmentScope(fold, cutoff, groups_sha, frozen_sha, digest, permitted, support, candidates)


def add_policy_args(parser):
    parser.add_argument("--policy", nargs=2, action="append", required=True,
                        metavar=("PATH", "SHA256"), help="重复提供原许可和候选许可及独立摘要")


def main(argv=None, *, root=ROOT):
    from .a2_cache import FeatureStore

    cli = argparse.ArgumentParser(description=__doc__)
    add_policy_args(cli)
    cli.add_argument("--fold", required=True, type=int)
    cli.add_argument("--cutoff", required=True, type=int)
    cli.add_argument("--cache", type=Path, required=True, help="含 index.json 的私有缓存目录")
    cli.add_argument("--index-sha256", required=True)
    cli.add_argument("--config-sha256", required=True)
    cli.add_argument("--out", type=Path, help="可选，仅在 local 下新建私有筛选结果")
    args = cli.parse_args(argv)
    scope = load_scope(root, args.policy, fold=args.fold, cutoff=args.cutoff)
    store = FeatureStore(args.cache, fold=args.fold, cutoff=args.cutoff, scope=scope,
                         config_sha256=args.config_sha256, index_sha256=args.index_sha256)
    keys = [(e["fruit_id"], e["week"]) for e in store.entries]
    fruits = {f for f, _ in keys}
    if fruits != {f for f, w in keys if _week(w) == args.cutoff}:
        raise ValueError("部分果实未获准读取截止帧，暂停时序交接")
    stats = dict(fold=args.fold, cutoff=args.cutoff, fruits=len(fruits),
                 frames=len(keys), training_allowed=False)
    if args.out:
        if not args.out.resolve().is_relative_to((root / "local").resolve()):
            cli.error("私有结果只能写到 local 下")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        # 顺序与 B2 bridge.smoke 的 permitted_keys_sha256 一致。
        ordered = json.dumps(keys, ensure_ascii=False, separators=(",", ":")).encode()
        new_json(args.out, dict(**stats, allowlist_sha256=scope.digest,
                                permitted_keys_sha256=hashlib.sha256(ordered).hexdigest(),
                                index_sha256=args.index_sha256, config_sha256=args.config_sha256,
                                rows=[dict(fruit_id=f, week=w) for f, w in keys]))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
