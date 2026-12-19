"""A2 私有试跑清单。按果排除 A1 及试标样本，筛选查询时已知的支持图。"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

from .plan import new_json, read_json, sha256

ROOT = Path(__file__).resolve().parents[2]
TREES = set(range(1, 11))


def _tree(fruit):
    if not isinstance(fruit, str) or not re.fullmatch(r"(?:10|[1-9])_[1-9][0-9]*", fruit):
        raise ValueError("果实编号有误")
    return int(fruit.split("_")[0])


def _week(week):
    if not isinstance(week, str) or not re.fullmatch(r"week_(?:0[1-9]|1[0-4])", week):
        raise ValueError("周次格式错误")
    return int(week[-2:])


def _limits(fold, cutoff):
    if (type(fold) is not int or not 1 <= fold <= 5
            or type(cutoff) is not int or not 1 <= cutoff <= 10):
        raise ValueError("折号或截止周越界")


def _settings(fold, cutoff, seed):
    _limits(fold, cutoff)
    if type(seed) is not int or seed not in (17, 29, 43) or cutoff < 3:
        raise ValueError("试跑需要至少三周和协议种子")


def support_keys(frozen, fold, cutoff, fruit_id, week):
    """从该折训练树中按原顺序取异果支持图，最多使用到查询周与截止周的较早者。"""
    _limits(fold, cutoff)
    _tree(fruit_id)
    limit = min(_week(week), cutoff)
    split = frozen["folds"][fold - 1]
    held = {frozen["items"][k]["tree"] for k in split["evaluation"]}
    refs = []
    for key in split["support"]:
        w, fruit = key.split("__")
        item = frozen["items"][key]
        if item["role"] != "support" or _tree(fruit) != item["tree"] or item["tree"] in held:
            raise ValueError("支持集含非训练树或错误角色")
        if _week(w) <= limit and fruit != fruit_id:
            refs.append(key)
    if not refs:
        raise ValueError("没有满足时间和异果约束的支持图")
    return refs


def _groups_sha(path):
    # folds.json 受 Git 检出换行符影响，附件与私有冻结文件均按原始字节校验。
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _check_protocol(frozen, groups):
    if (len(groups) != 5 or any(len(g) != 2 for g in groups)
            or any(type(t) is not int for g in groups for t in g)
            or set(sum(groups, [])) != TREES or len(frozen["folds"]) != 5
            or frozen["seed"] != 17 or frozen["per_tree"] != 3):
        raise ValueError("需要十树五折和默认 A1 冻结清单")
    items = frozen["items"]
    fruits = set()
    for key, row in items.items():
        week, fruit = key.split("__")
        if (_week(week) > 10 or _tree(fruit) != row["tree"] or fruit in fruits
                or row["role"] not in ("support", "evaluation")):
            raise ValueError("A1 冻结果实或角色异常")
        fruits.add(fruit)
    for role, n in (("support", 1), ("evaluation", 3)):
        trees = {k: r["tree"] for k, r in items.items() if r["role"] == role}
        if Counter(trees.values()) != {t: n for t in TREES}:
            raise ValueError("A1 每树支持或验收数量不符")
        for held, split in zip(groups, frozen["folds"]):
            allowed = set(held) if role == "evaluation" else TREES - set(held)
            if sorted(split[role]) != sorted(k for k, t in trees.items() if t in allowed):
                raise ValueError("A1 支持、验收树与五折协议不符")
    return fruits


def _check_items(plan, frozen, groups, excluded):
    fold, cutoff = plan["fold"], plan["cutoff"]
    _settings(fold, cutoff, plan["seed"])
    stats = plan["stats"]
    counts = stats["train_per_fold"]
    if (len(counts) != 5 or any(type(n) is not int or n < 0 for n in counts)
            or stats["train"] != counts[fold - 1] or sum(counts) != stats["train_all_folds"]
            or sum(counts) != 4 * stats["readable"]):
        raise ValueError("五折训练张数不一致")
    for name in ("pilot_fruit_ids", "target_fruit_ids"):
        ids = plan[name]
        if not isinstance(ids, list) or len(ids) != len(set(ids)):
            raise ValueError("排除果实清单异常")
        for fruit in ids:
            _tree(fruit)
        excluded.update(ids)
    trees = TREES - set(groups[fold - 1])
    by_fruit = defaultdict(list)
    for item in plan["items"]:
        fruit, week = item["fruit_id"], item["week"]
        if _tree(fruit) not in trees or fruit in excluded:
            raise ValueError("试跑图像来自留出树或已排除的果实")
        by_fruit[fruit].append(_week(week))
        support_keys(frozen, fold, cutoff, fruit, week)
    windows = ([cutoff], [cutoff - 2, cutoff - 1, cutoff])
    if (len(plan["items"]) != 20 or len(by_fruit) != 8 or {_tree(f) for f in by_fruit} != trees
            or any(sorted(weeks) not in windows for weeks in by_fruit.values())):
        raise ValueError("试跑须为八棵训练树的六组三周图和两张截止周图")


def load_plan(path, data, frozen_path, groups_path, *, policies):
    """仅复验私有小清单、20 张查询图、A1 冻结文件和五折划分。"""
    from .a2_allowlist import load_scope

    plan = read_json(path)
    if (plan["frozen_sha256"] != sha256(frozen_path)
            or plan["groups_sha256"] != _groups_sha(groups_path)):
        raise ValueError("A1 冻结文件或五折协议已变化")
    frozen, groups = read_json(frozen_path), read_json(groups_path)
    _check_items(plan, frozen, groups, _check_protocol(frozen, groups))
    scope = load_scope(groups_path.parent.parent, policies, fold=plan["fold"], cutoff=plan["cutoff"])
    scope.check_plan(plan)
    for row in plan["items"]:
        if sha256(_image(data, row)) != row["image_sha256"]:
            raise ValueError("抽样图像与清单摘要不符")
    return plan, frozen


def _image(data, row):
    path = row["path"]
    if not re.fullmatch(rf"附件1/{row['week']}(?:_\([0-9_]+\))?/0?{_tree(row['fruit_id'])}/"
                        rf"{row['fruit_id']}\.[jJ][pP][gG]", path):
        raise ValueError("附件路径与果实或周次不一致")
    image = (data / path).resolve()
    if not image.is_relative_to((data / "附件1").resolve()):
        raise ValueError("原图须位于附件1")
    return image


def _rows(path, cutoff):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if _week(row["week"]) <= cutoff:
                yield row


def _select(root, data, frozen_path, groups_path, fold, cutoff, seed, scope):
    _settings(fold, cutoff, seed)
    frozen, groups = read_json(frozen_path), read_json(groups_path)
    a1_fruits = _check_protocol(frozen, groups)
    trees = sorted(TREES - set(groups[fold - 1]))
    labels = list(_rows(root / "protocol/labels_template.jsonl", cutoff))
    pilot = {r["fruit_id"] for r in labels if r["co_review"]}
    known = {(r["fruit_id"], r["week"]) for r in labels}
    rows = list(_rows(root / "local/attachment1_index.jsonl", cutoff))
    targets = {r["fruit_id"] for r in rows if r["in_target_set"]}
    excluded = pilot | targets | a1_fruits
    pool = defaultdict(lambda: defaultdict(dict))
    counts = Counter()
    for row in rows:
        if row["readable"] is not True:
            continue
        fruit, week = row["fruit_id"], row["week"]
        tree, w = _tree(fruit), _week(week)
        counts[tree] += 1
        if tree in trees and fruit not in excluded and w >= cutoff - 2:
            if (fruit, week) not in scope.permitted:
                continue
            if (fruit, week) not in known or w in pool[tree][fruit]:
                raise ValueError("候选图像重复或缺少标注模板条目")
            pool[tree][fruit][w] = row
    by_fold = [sum(counts[t] for t in TREES - set(g)) for g in groups]
    stats = dict(readable=sum(counts.values()), train=by_fold[fold - 1],
                 train_per_fold=by_fold, train_all_folds=sum(by_fold))
    triples = {t: sorted(f for f, weeks in pool[t].items() if len(weeks) == 3) for t in trees}
    rng = random.Random(seed)
    eligible = [t for t in trees if triples[t]]
    if len(eligible) < 6:
        raise ValueError("连续三周的候选训练树不足六棵")
    multi = rng.sample(eligible, 6)
    items = []
    for t in trees:
        options = triples[t] if t in multi else sorted(f for f, weeks in pool[t].items() if cutoff in weeks)
        if not options:
            raise ValueError("有训练树在截止周无可选果实")
        fruit = rng.choice(options)
        for w in range(cutoff - 2 if t in multi else cutoff, cutoff + 1):
            row = pool[t][fruit][w]
            items.append(dict(fruit_id=fruit, week=row["week"], path=row["path"],
                              image_sha256=sha256(_image(data, row))))
    plan = dict(fold=fold, cutoff=cutoff, seed=seed, items=items, stats=stats,
                allowlist_sha256=scope.digest,
                pilot_fruit_ids=sorted(pilot), target_fruit_ids=sorted(targets),
                frozen_sha256=sha256(frozen_path), groups_sha256=_groups_sha(groups_path))
    _check_items(plan, frozen, groups, a1_fruits)
    scope.check_plan(plan)
    return plan


def main(argv=None, *, root=ROOT):
    from .a2_allowlist import add_policy_args, load_scope

    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_args(parser)
    parser.add_argument("--data", type=Path, default=root.parent / "data")
    parser.add_argument("--out", type=Path, default=root / "local/a2-input/pilot.json")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--cutoff", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    if not args.out.resolve().is_relative_to((root / "local").resolve()):
        parser.error("私有试跑清单请保存在 local 下")
    frozen_path, groups_path = root / "local/a1/frozen.json", root / "protocol/folds.json"
    scope = load_scope(root, args.policy, fold=args.fold, cutoff=args.cutoff)
    plan = _select(root, args.data, frozen_path, groups_path, args.fold, args.cutoff, args.seed, scope)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_json(args.out, plan)
    print(json.dumps(plan["stats"]))


if __name__ == "__main__":
    main()
