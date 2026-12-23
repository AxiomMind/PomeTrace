"""冻结 B1 局部补标与独立盲测。样本选择仅用可用键、分折和历史接触范围。"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .provenance import viewed_keys

ROOT = Path(__file__).resolve().parents[2]

SEED = 17
WEEKS = tuple(f"week_{i:02d}" for i in range(1, 15))
VERSION = "B1-holdout-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def tree(fid):
    require(re.fullmatch(r"(?:10|[1-9])_[1-9][0-9]*", fid), "果实编号不合法")
    return int(fid.split("_")[0])


def folds(groups):
    require(isinstance(groups, list) and len(groups) == 5
            and all(isinstance(pair, list) and len(pair) == 2
                    and all(type(t) is int for t in pair) for pair in groups)
            and sorted(sum(groups, [])) == list(range(1, 11)), "树折错误")
    return {t: i for i, pair in enumerate(groups, 1) for t in pair}


def exposures(exports, keys):
    """任一周有提交或参考历史，即排除整果。旧收件只取键，不读取判读值。"""
    touched = set()
    for document in exports:
        seen = set()
        for row in document["rows"]:
            k = row["fruit_id"], row["week"]
            require(k in keys and k not in seen, "历史导出含重复或协议外的键")
            seen.add(k)
        for recorded in viewed_keys(document, keys).values():
            seen.update(recorded)
        touched.update(fid for fid, _ in seen)
    return touched


def vision_ids(plan, keys, groups):
    """接收 A1 冻结计划或按当时版本重建的清单，不依赖 B 分支包含 A 的代码。"""
    folds(groups)
    require(type(plan["seed"]) is int and plan["seed"] == SEED
            and type(plan["per_tree"]) is int and plan["per_tree"] == 3
            and len(plan["folds"]) == 5, "A1 配置不一致")
    roles = {}
    for key, row in plan["items"].items():
        week, fid = key.split("__")
        require((fid, week) in keys and week in WEEKS[:10]
                and type(row["tree"]) is int and row["tree"] == tree(fid)
                and fid not in roles, "A1 样本越界或重用果实")
        roles[fid] = row["role"]
    counts = Counter((tree(fid), role) for fid, role in roles.items())
    require(counts == {(t, role): n for t in range(1, 11)
                       for role, n in (("support", 1), ("evaluation", 3))}, "A1 样本数量不符")
    for pair, part in zip(groups, plan["folds"]):
        for role in ("support", "evaluation"):
            expected = {k for k, r in plan["items"].items() if r["role"] == role
                        and (r["tree"] in pair) == (role == "evaluation")}
            require(sorted(part[role]) == sorted(expected), "A1 分折有泄漏")
    return set(roles)


def select(weeks, excluded, groups, seed=SEED):
    """每折各两颗局部补标和四颗盲测。按周轮换，每果只取一次。"""
    folds(groups)
    rng = random.Random(seed)
    pool = defaultdict(list)
    for fid in sorted(set(weeks) - excluded):
        if weeks[fid].intersection(WEEKS[:10]):
            pool[tree(fid)].append(fid)
    # 预分配周次，避免查看症状再选图。无可用候选树的名额仅可由同折另一棵树承担。
    slots = []
    for role in ("L", "T", "T"):
        order = list(WEEKS[:10])
        rng.shuffle(order)
        for pair in groups:
            available = [t for t in pair if pool[t]]
            require(available, "整折无未接触候选，请核实数据")
            for i in range(2):
                t = available[i % len(available)]
                week = order.pop()
                choices = [fid for fid in pool[t] if week in weeks[fid]]
                slots.append((role, week, choices))
    chosen = {}
    for role, week, choices in sorted(slots, key=lambda s: len(s[2])):
        valid = [fid for fid in choices if fid not in chosen]
        require(valid, "该树或周次的未接触果实不足，不得回填已接触样本")
        chosen[rng.choice(valid)] = (role, week)
    return chosen


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "许可或协议存在重复字段")
    return result


def read_policy(path, pin, groups):
    raw = Path(path).read_bytes()
    require(digest(raw) == pin, "白名单版本不匹配")
    policy = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(policy, dict) and policy.keys() == {"version", "allowed", "groups"}
            and policy["version"] == VERSION and isinstance(policy["allowed"], dict),
            "白名单格式不符")
    require(folds(policy["groups"]) == folds(groups), "白名单与当前协议树折不一致")
    keys = set()
    for fid, weeks in policy["allowed"].items():
        tree(fid)
        require(isinstance(weeks, list) and weeks and all(w in WEEKS[:10] for w in weeks)
                and len(set(weeks)) == len(weeks), "白名单含越界或重复周次")
        keys.update((fid, w) for w in weeks)
    require(keys, "许可为空")
    return frozenset(keys)


def training_keys(path, expected_sha256, *, held_fold, cutoff, root=ROOT):
    """读取已核准的许可或过渡期交集。以当前协议核对树折，不能只信旧表的折号。"""
    groups = json.loads((Path(root) / "protocol/folds.json").read_bytes(), object_pairs_hook=unique)
    keys = read_policy(path, expected_sha256, groups)
    by_tree = folds(groups)
    require(type(held_fold) is int and 1 <= held_fold <= 5
            and type(cutoff) is int and 1 <= cutoff <= 10, "留出折或截止周越界")
    permitted = {(fid, w) for fid, w in keys if by_tree[tree(fid)] != held_fold and w in WEEKS[:cutoff]}
    require(permitted, "本折无可用图片")
    return permitted


def policy_pair(policies):
    """过渡期只接受分别取得摘要的原版、候选版。先看数量，再读取许可文件。"""
    try:
        versions = tuple(policies)
    except TypeError as exc:
        raise ValueError("需提供原版和候选版两份许可") from exc
    require(len(versions) == 2, "过渡期只接受原版和候选版两份许可")
    for pair in versions:
        require(isinstance(pair, (list, tuple)) and len(pair) == 2
                and isinstance(pair[0], (Path, str)) and pair[0]
                and isinstance(pair[1], str) and re.fullmatch(r"[0-9a-f]{64}", pair[1]),
                "许可需要文件路径和独立 SHA-256")
    require(versions[0][1] != versions[1][1], "两份许可摘要重复")
    return versions


def intersection(policies, groups, valid, excluded):
    """任一版排除整果时，其全部周次都不能恢复。若部分周次不同，仅保留共同周。"""
    versions = set()
    for path, pin in policy_pair(policies):
        keys = read_policy(path, pin, groups)
        require(keys <= valid and not any(fid in excluded for fid, _ in keys),
                "许可含协议外果周、试标、A1 或预测目标")
        require(keys not in versions, "许可内容重复")
        versions.add(keys)
    common = frozenset.intersection(*versions)
    require(common, "许可交集为空")
    allowed = defaultdict(list)
    for fid, week in sorted(common):
        allowed[fid].append(week)
    return encode(dict(version=VERSION, groups=groups, allowed=dict(allowed)))


def transition(root, policies, a1_plan, a1_sha256):
    """只核对键、版本和分工。补报接触时，不重抽旧名单，不读取图片。"""
    versions = policy_pair(policies)
    base = Path(root) / "protocol"
    groups = json.loads((base / "folds.json").read_bytes(), object_pairs_hook=unique)
    folds(groups)
    valid, excluded = set(), set()
    for line in (base / "labels_template.jsonl").read_bytes().splitlines():
        row = json.loads(line, object_pairs_hook=unique)
        k = row["fruit_id"], row["week"]
        tree(k[0])
        require(k not in valid and k[1] in WEEKS, "重复或无效协议键")
        valid.add(k)
        if row["co_review"] is not None:
            excluded.add(k[0])
    for line in (base / "targets_11_14.jsonl").read_bytes().splitlines():
        row = json.loads(line, object_pairs_hook=unique)
        require(row["week"] in WEEKS[10:], "预测周次有误")
        excluded.add(row["fruit_id"])
    raw = Path(a1_plan).read_bytes()
    require(digest(raw) == a1_sha256, "A1 计划摘要不符")
    excluded.update(vision_ids(json.loads(raw, object_pairs_hook=unique), valid, groups))
    body = intersection(versions, groups, valid, excluded)
    allowed = json.loads(body)["allowed"]
    counts = dict(fruits=len(allowed), keys=sum(map(len, allowed.values())))
    audit = dict(training_allowed=False, stage="intersection_only", counts=counts,
                 a1_plan_sha256=a1_sha256, policy_sha256=sorted(pin for _, pin in versions),
                 intersection_sha256=digest(body))
    return {"train_allowlist.json": body, "intersection.json": encode(audit)}


def training_windows(rows, permitted):
    """输入已按 D1 校验分折的训练窗口。按许可键过滤历史并逐步屏蔽越界目标。"""
    for row in rows:
        fid = row["fruit_id"]
        origin = WEEKS.index(row["origin"]) + 1
        targets = row["target_weeks"]
        require(3 <= origin <= 9 and row["history"] == list(WEEKS[origin-3:origin])
                and len(targets) == 4 and all(w is None or w == WEEKS[origin+i]
                                              for i, w in enumerate(targets)), "窗口格式或时间顺序错误")
        if not all((fid, w) in permitted for w in row["history"]):
            continue
        masked = [w if (fid, w) in permitted else None for w in targets]
        if any(masked):
            yield dict(row, target_weeks=masked)


def build(root, inbox, history, a1_plan, data):
    inputs = {}

    def read(name, path, lines=False):
        raw = path.read_bytes()
        inputs[name] = digest(raw)
        if lines:
            return [json.loads(s) for s in raw.splitlines()]
        return json.loads(raw.decode("utf-8-sig"))

    base = root / "protocol"
    groups = read("folds", base / "folds.json")
    by_tree = folds(groups)
    labels = read("labels", base / "labels_template.jsonl", True)
    targets = read("targets", base / "targets_11_14.jsonl", True)
    index = read("index", root / "local/attachment1_index.jsonl", True)
    weeks = defaultdict(set)
    pilot = set()
    for row in labels:
        fid, w = row["fruit_id"], row["week"]
        require(w in WEEKS and w not in weeks[fid], "协议有重复键或周次越界")
        weeks[fid].add(w)
        if row["co_review"]:
            pilot.add(fid)
    keys = {(fid, w) for fid in weeks for w in weeks[fid]}
    external = {r["fruit_id"] for r in targets}
    require(len(external) == 17 and external.isdisjoint(weeks) and len(targets) == 68
            and {(r["fruit_id"], r["week"]) for r in targets}
            == {(fid, w) for fid in external for w in WEEKS[10:]}, "预测目标越界或重叠")
    require(len(pilot) == 20 and sum(bool(r["co_review"]) for r in labels) == 280
            and len(keys) == 2656 and len(weeks) == 216, "首轮或全量协议范围有误")
    images = {(r["fruit_id"], r["week"]): r for r in index if r["readable"]}
    require(images.keys() == keys and len(images) == sum(r["readable"] for r in index)
            and not any(r["in_target_set"] for r in index), "照片索引与冻结键不符")
    a1 = vision_ids(read("a1_plan", a1_plan), keys, groups)
    require(a1.isdisjoint(pilot), "A1 混入试标果")

    receipts = (inbox / "receipt.sha256").read_text(encoding="utf8").splitlines()
    expected = {name: h for h, name in (line.split() for line in receipts)}
    require(len(expected) == len(receipts) == 4, "四人收件摘要缺项")
    current = [read(m, inbox / f"{m}.json") for m in "ABCD"]
    for m, doc in zip("ABCD", current):
        require(doc["member"] == m and inputs[m] == expected[f"{m}.json"], "收件版本不符")
    prior = [read(f"history_{i}", p) for i, p in enumerate(history)]
    touched = exposures(current + prior, keys)
    pool = {fid for fid in set(weeks) - pilot - a1 - touched if weeks[fid].intersection(WEEKS[:10])}
    chosen = select(weeks, pilot | a1 | touched, groups)
    require(len(chosen) == 30 and chosen.keys() <= pool, "样本接触或用途重复")
    # 已有接触的非试标记录不得作为盲测，但接触史不等于训练标签已通过审核。
    train = set(weeks) - pilot - a1 - set(chosen)
    permitted = {fid: sorted(weeks[fid].intersection(WEEKS[:10])) for fid in sorted(train)}
    policy = encode(dict(version=VERSION, groups=groups, allowed=permitted))
    result = {"train_allowlist.json": policy}
    salt = digest(encode(inputs))
    reserved = {}
    for role, filename in (("L", "local_samples.json"), ("T", "blind_samples.json")):
        samples = []
        for fid, (kind, week) in chosen.items():
            if kind != role:
                continue
            meta = images[fid, week]
            photo = (data / meta["path"]).resolve()
            require(photo.is_relative_to((data / "附件1").resolve()) and photo.stem == fid
                    and photo.parent.parent.name.startswith(week + "_"), "样本路径与编号周次不符")
            code = role + "-" + digest(f"{salt}|{role}|{fid}|{week}".encode())[:12].upper()
            reserved[fid] = code
            samples.append(dict(code=code, fruit_id=fid, week=week, tree=tree(fid),
                                fold=by_tree[tree(fid)], path=meta["path"], box_xyxy=None,
                                image_sha256=digest(photo.read_bytes())))
        result[filename] = encode(sorted(samples, key=lambda r: r["code"]))
    require(len(set(reserved.values())) == 30, "样本代号重复")
    result["allocation.json"] = encode({
        fid: dict(tree=tree(fid), fold=by_tree[tree(fid)], weeks=sorted(weeks[fid]),
                  purpose="pilot" if fid in pilot else "A1" if fid in a1 else reserved.get(fid, "development"))
        for fid in sorted(weeks)})
    unavailable = sorted(set(by_tree) - {tree(fid) for fid in pool})
    counts = dict(fruits=len(weeks), pilot=len(pilot), A1=len(a1), prior_nonpilot=len(touched - pilot),
                  candidates=len(pool), local=10, blind=20, development=len(train),
                  unavailable_trees=unavailable, pairs_by_fold=groups)
    result["freeze.json"] = encode(dict(version=VERSION, seed=SEED, counts=counts, inputs=inputs,
                                        sha256={f: digest(b) for f, b in result.items()}))
    result["隔离说明.md"] = (
        "# B1 整果隔离清单 · 仅限组内\n\n"
        f"种子 {SEED}，每折局部补标 2 颗、盲测 4 颗，合计 10 和 20 颗。"
        f"每果仅选 1 张，保留所有周次。未发现接触记录的候选共 {len(pool)} 颗。"
        f"无候选树为 {unavailable}，由同折其他树补足。仍须成员确认未见参考。\n\n"
        "B 保管 allocation.json、local_samples.json 和 blind_samples.json 的完整映射。"
        "局部补标坐标留空，等待人工框选。盲测尚未判读，在规则、模型与参数冻结前不开放图片或标签。"
        "试标、局部补标、盲测和 A1 共 90 颗整果不在开发白名单内。\n\n"
        f"给 A、C、D 仅提供 train_allowlist.json（{len(train)} 颗）及另行核对的 SHA-256 "
        f"`{digest(policy)}`。按 src/defects/HOLDOUT.md 中的接口按折和截止周过滤。"
        "通用标注台仍含全部果实。请勿在通用台打开盲测序列。旧缓存未自动清洗。"
        "前期已填记录仍须重核，进入白名单不表示标签已经通过审核。\n"
    ).encode()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inbox", type=Path, help="首次抽样与历史复建专用")
    source.add_argument("--policy", nargs=2, action="append", metavar=("PATH", "SHA256"),
                        help="过渡期恰好传两次，原版和候选版各一次，附独立摘要")
    parser.add_argument("--a1-sha256", help="交集模式下独立确认的 A1 计划摘要")
    parser.add_argument("--history", type=Path, nargs="+")
    parser.add_argument("--a1-plan", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("../data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="与已冻结文件逐字节核对，不写入")
    args = parser.parse_args()
    if args.policy:
        if len(args.policy) != 2:
            parser.error("过渡期必须提供两次 --policy，原版、候选版各一次")
        if args.history or not args.a1_sha256:
            parser.error("交集模式需要 --a1-sha256，不得混用首次抽样的 --history")
        files = transition(ROOT, args.policy, args.a1_plan, args.a1_sha256)
    else:
        if not args.history or args.a1_sha256:
            parser.error("首次抽样需要 --history，过渡期请使用 --policy 模式")
        files = build(ROOT, args.inbox, args.history, args.a1_plan, args.data)
    if not args.check:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, body in files.items():
        path = args.out / name
        if args.check:
            require(path.read_bytes() == body, f"冻结文件变化 {name}")
        else:
            with path.open("xb") as f:
                f.write(body)
    print(json.loads(files["intersection.json" if args.policy else "freeze.json"])["counts"])


if __name__ == "__main__":
    main()
