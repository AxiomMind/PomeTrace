"""从首轮清单生成本地复核目录。只复制需要讨论或补标的原图。"""
import argparse
import csv
import json
import re
import shutil
from pathlib import Path

from .pilot import LABELS, ROLES, TITLES, render, status, summarize


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def key(r):
    return r["fruit_id"], r["week"]


def table(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def photo(index, data, row, folder):
    fruit, week = key(row)
    ref = index[fruit, week]
    source = data / ref["path"]
    if (not re.fullmatch(r"[0-9]+_[0-9]+", fruit) or not ref["readable"]
            or not source.resolve().is_relative_to((data / "附件1").resolve())
            or source.suffix.lower() not in {".jpg", ".jpeg", ".png"}):
        raise ValueError(f"照片索引异常 {fruit} {week}")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{fruit}_{week}{source.suffix.lower()}"
    shutil.copyfile(source, target)
    return target


def category(states):
    if all(v == "disagree" for v in states.values()):
        return "两项分歧"
    names = {"stage": "阶段", "scratch": "划痕"}
    actions = {"disagree": "分歧", "pending": "待复核", "missing": "缺标"}
    parts = [names[f] + actions[s] for f, s in states.items() if s in actions]
    prefix = "仅" if len(parts) == 1 and "disagree" in states.values() else ""
    return prefix + "、".join(parts)


def build(rows, images, data, out):
    stats = summarize(rows)
    index = {key(r): r for r in images}
    if len(index) != len(images):
        raise ValueError("照片索引存在重复主键")
    out.mkdir(parents=True, exist_ok=False)
    missing, cases = {}, []
    for row in rows:
        # 补标与待复核清单按人隔离，任何一方的已填值都不放入清单。
        for side, (member, role) in ROLES.items():
            fields = [TITLES[f] for f in LABELS if row[side].get(f) in (None, "待复核")]
            if fields:
                who = row[member]
                folder = out / "待补或重判" / who
                image = photo(index, data, row, folder)
                missing.setdefault(who, []).append([*key(row), role, "、".join(fields), image.name])
        states = {field: status(row, field) for field in LABELS}
        diff = "disagree" in states.values()
        pending = "pending" in states.values()
        if not diff and not pending:
            continue
        group = category(states)
        folder = "分歧图片" if diff else "无明确分歧的待复核图"
        path = photo(index, data, row, out / folder / group)
        severe = {row[side].get("stage") for side in ROLES} == {"健康期", "发病期"}
        cases.append(dict(fruit=row["fruit_id"], week=row["week"], group=group, severe=severe,
                          diff=diff, pending=pending, path=path.relative_to(out).as_posix(),
                          pair=row["owner"] + row["co_review"],
                          votes=[[row[side].get(f) or "缺标" for f in LABELS] for side in ROLES]))
    for who, records in missing.items():
        table(out / "待补或重判" / who / "清单.csv",
              ["果实", "周次", "分工", "需确认字段", "照片"], records)
    cases.sort(key=lambda c: (not c["severe"], not c["pending"], c["group"] != "两项分歧",
                              c["week"], c["fruit"]))
    header = ["总表序号", "果实", "周次", "复核原因", "阶段跨两级", "主标人", "阶段①", "划痕①",
              "复标人", "阶段②", "划痕②", "照片", "复核阶段", "复核划痕", "可见依据", "复核人"]
    records = [[i, c["fruit"], c["week"], c["group"], "是" if c["severe"] else "否",
                c["pair"][0], *c["votes"][0], c["pair"][1], *c["votes"][1], c["path"], "", "", "", ""]
               for i, c in enumerate(cases, 1)]
    table(out / "复核总表.csv", header, records)
    table(out / "分歧清单.csv", header, [r for r, c in zip(records, cases) if c["diff"]])
    (out / "统计.md").write_text(render(stats), encoding="utf8")
    page = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    payload = json.dumps(dict(stats=stats, cases=cases), ensure_ascii=False).replace("<", r"\u003c")
    (out / "首轮验收.html").write_text(page.replace("/*DATA*/", payload), encoding="utf8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot", type=Path)
    cli.add_argument("--index", type=Path, default=Path("local/attachment1_index.jsonl"))
    cli.add_argument("--data", type=Path, default=Path("../data"))
    cli.add_argument("--out", type=Path, required=True, help="新建的私有目录，禁止提交")
    args = cli.parse_args()
    build(read(args.pilot), read(args.index), args.data, args.out)
    print(args.out / "首轮验收.html")


if __name__ == "__main__":
    main()
