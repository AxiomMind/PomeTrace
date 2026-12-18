"""由本地协议生成 A1 五折清单，冻结像素掩膜和图像的校验值。"""
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image

from .masks import load_mask

TAGS = ("远景", "遮挡", "转色", "高光")


def sha256(path):
    # Python 3.10 没有 hashlib.file_digest。分块读取也适用于大型权重文件。
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def new_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def build_plan(images, labels, groups, *, per_tree, seed):
    """每树选 1 个候选支持果，另选 per_tree 个验收果，每果只取一个周次。"""
    if (len(groups) != 5 or any(len(g) != 2 for g in groups)
            or sorted(sum(groups, [])) != list(range(1, 11)) or per_tree < 1):
        raise ValueError("需要 10 棵树的五折划分，每树至少 1 个验收果")
    pilot = {r["fruit_id"] for r in labels if r["co_review"]}
    known = {(r["fruit_id"], r["week"]) for r in labels}
    by_tree = defaultdict(lambda: defaultdict(list))
    seen = set()
    for r in images:
        fruit, week = r["fruit_id"], r["week"]
        if r["in_target_set"]:
            raise ValueError("附件 1 与预测果有交集")
        if not r["readable"]:
            continue
        if ((fruit, week) not in known or (fruit, week) in seen
                or not re.fullmatch(r"(?:10|[1-9])_[0-9]+", fruit)):
            raise ValueError("请检查标注协议与图片键是否一致")
        seen.add((fruit, week))
        if fruit not in pilot and re.fullmatch(r"week_(?:0[1-9]|10)", week):
            by_tree[int(fruit.split("_")[0])][fruit].append(r)

    items = {}
    for tree in range(1, 11):
        pool = by_tree[tree]
        if len(pool) < 1 + per_tree:
            raise ValueError(f"第 {tree} 棵树可用果实不足")
        rng = random.Random(seed * 100 + tree)
        for i, fruit in enumerate(rng.sample(sorted(pool), 1 + per_tree)):
            r = rng.choice(sorted(pool[fruit], key=lambda x: x["week"]))
            key = f"{r['week']}__{fruit}"
            items[key] = dict(tree=tree, role="support" if i == 0 else "evaluation",
                              path=r["path"], width=r["width"], height=r["height"])
    folds = []
    for held in groups:
        folds.append({
            "support": [k for k, v in items.items() if v["tree"] not in held and v["role"] == "support"],
            "evaluation": [k for k, v in items.items() if v["tree"] in held and v["role"] == "evaluation"],
        })
    return dict(seed=seed, per_tree=per_tree, folds=folds, items=items)


def from_protocol(root, **settings):
    def rows(path):
        with (root / path).open(encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    return build_plan(rows("local/attachment1_index.jsonl"),
                      rows("protocol/labels_template.jsonl"),
                      read_json(root / "protocol/folds.json"), **settings)


def prepare(plan, out):
    out.mkdir(parents=True, exist_ok=False)
    (out / "masks").mkdir()
    new_json(out / "plan.json", plan)
    with (out / "queue.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "用途", "相对路径", *TAGS])
        for key, item in plan["items"].items():
            writer.writerow([key, item["role"], item["path"], *[""] * len(TAGS)])


def _tags(path, items):
    tags = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["key"]
            if key not in items or key in tags or row["相对路径"] != items[key]["path"] or row["用途"] != items[key]["role"]:
                raise ValueError("queue.csv 中只能编辑四个场景列")
            if any(row[t] not in ("", "0", "1") for t in TAGS):
                raise ValueError("场景列填 1、0 或留空")
            tags[key] = [t for t in TAGS if row[t] == "1"]
    if tags.keys() != items.keys():
        raise ValueError("queue.csv 缺少图片")
    return tags


def _snapshot(out, data):
    plan = read_json(out / "plan.json")
    tags = _tags(out / "queue.csv", plan["items"])
    expected = {key + ".png" for key in plan["items"]}
    present = {p.name for p in (out / "masks").glob("*.png")}
    if present != expected:
        raise ValueError(f"缺少掩膜 {sorted(expected - present)}，多余掩膜 {sorted(present - expected)}")
    for key, item in plan["items"].items():
        image = (data / item["path"]).resolve()
        if not image.is_relative_to((data / "附件1").resolve()):
            raise ValueError("图像必须来自附件1")
        mask = out / "masks" / f"{key}.png"
        with Image.open(image) as src:
            if src.size != (item["width"], item["height"]):
                raise ValueError(f"{key} 原图尺寸已变化")
            src.load()
            load_mask(mask, src.size)
        item.update(tags=tags[key], image_sha256=sha256(image), mask_sha256=sha256(mask))
    return plan


def freeze(expected, out, data):
    if read_json(out / "plan.json") != expected:
        raise ValueError("分折或图片清单有变动，请重新核对本地协议")
    new_json(out / "frozen.json", _snapshot(out, data))


def verify(out: Path, data: Path):
    frozen = read_json(out / "frozen.json")
    if _snapshot(out, data) != frozen:
        raise ValueError("原图、掩膜、场景或清单与冻结版本不一致")
    return frozen
