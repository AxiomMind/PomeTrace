"""将首轮明确分歧与待复核并集分派给未参与原判的第三人。所有输出均为私有文件。"""
import argparse
import base64
import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from src.defects.adjudicate import batch_id
from src.defects.pilot import LABELS, MEMBERS, ROLES, render, status, summarize
from src.defects.provenance import key, protocol, unique_fields, viewed_keys


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def dump(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def category(states):
    if all(v == "disagree" for v in states.values()):
        return "两项分歧"
    names = {"stage": "阶段", "scratch": "划痕"}
    actions = {"disagree": "分歧", "pending": "待复核", "missing": "缺标"}
    parts = [names[f] + actions[s] for f, s in states.items() if s in actions]
    prefix = "仅" if len(parts) == 1 and "disagree" in states.values() else ""
    return prefix + "、".join(parts)


def exclusions(rows, sources, extra, *, plan=None):
    """原判双方、文件级历史和组内另报的参考记录均不得参与此次独立重判。"""
    blocked = {key(r): {r["owner"], r["co_review"]} for r in rows}
    if set(sources) != set(MEMBERS):
        raise ValueError("分派需要同批四人来源文件")
    lookup = protocol(plan)
    for member, source in sources.items():
        meta = source["metadata"]
        if meta["member"] != member:
            raise ValueError("来源成员错位")
        for seen in viewed_keys(meta, lookup).values():
            # 合法的非试标键也须先通过完整协议校验。
            for token in seen.intersection(blocked):
                blocked[token].add(member)
    for r in rows:
        for side, (name, _) in ROLES.items():
            if r[side] and r["provenance"][side]["sha256"] != sources[r[name]]["sha256"]:
                raise ValueError("来源摘要与原始记录不一致")
    for item in extra:
        if item["member"] not in MEMBERS or key(item) not in blocked:
            raise ValueError("额外查看记录不在首轮分工中")
        blocked[key(item)].add(item["member"])
    return blocked


def assign(keys, blocked, seed):
    """二分图增广匹配，依次放宽单人上限，不允许用已知看过参考的人补足配额。"""
    rnd = random.Random(seed)
    keys = sorted(keys)
    rnd.shuffle(keys)
    choices = {}
    for k in keys:
        choices[k] = [m for m in MEMBERS if m not in blocked[k]]
        if not choices[k]:
            raise ValueError("有照片找不到未接触原判的复核员，请另行协调")
        rnd.shuffle(choices[k])
    keys.sort(key=lambda k: len(choices[k]))
    for cap in range((len(keys) + 3) // 4, len(keys) + 1):
        slots = {}

        def place(k, seen):
            for i in range(cap):
                for m in choices[k]:
                    slot = (m, i)
                    if slot in seen:
                        continue
                    seen.add(slot)
                    if slot not in slots or place(slots[slot], seen):
                        slots[slot] = k
                        return True
            return False

        if all(place(k, set()) for k in keys):
            return {k: m for (m, _), k in slots.items()}
    raise ValueError("无法分配复核任务")


def source_file(index, data, k):
    fruit, week = k
    ref = index[k]
    path = data / ref["path"]
    if (not re.fullmatch(r"[0-9]+_[0-9]+", fruit) or not ref["readable"]
            or not path.resolve().is_relative_to((data / "附件1").resolve())
            or path.suffix.lower() not in (".jpg", ".jpeg", ".png")
            or path.stem != fruit or not path.parent.parent.name.startswith(week + "_")):
        raise ValueError(f"照片索引异常 {fruit} {week}")
    return path


def prepare(pilot, index_path, data, out, *, seed=17, extra=(), plan=None, archive=True):
    rows = read(pilot)
    stats = summarize(rows, plan)
    if stats["joint"]["missing"]:
        raise ValueError("先补齐双方初始记录，不能把缺标当成待复核")
    sources = json.loads(pilot.with_name("sources.json").read_bytes(), object_pairs_hook=unique_fields)
    blocked = exclusions(rows, sources, extra, plan=plan)
    images = read(index_path)
    index = {key(r): r for r in images}
    if len(index) != len(images):
        raise ValueError("照片索引存在重复主键")
    tasks = {}
    for r in rows:
        states = {f: status(r, f) for f in LABELS}
        if {"disagree", "pending"}.intersection(states.values()):
            tasks[key(r)] = (r, states)
    allocation = assign(tasks, blocked, seed)
    order = sorted(tasks)
    random.Random(seed).shuffle(order)
    pilot_sha = digest(pilot)
    assignments, payloads, master = [], defaultdict(list), []
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for k in order:
        r, states = tasks[k]
        reviewer = allocation[k]
        uid = "R-" + hashlib.sha256(json.dumps([pilot_sha, seed, *k]).encode()).hexdigest()[:12].upper()
        src = source_file(index, data, k)
        rel = f"photos/{uid}{src.suffix.lower()}"
        target = out / reviewer / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise ValueError("复核编号冲突")
        shutil.copyfile(src, target)
        sha = digest(src)
        if digest(target) != sha:
            raise IOError("复核照片复制失败")
        assignments.append(dict(id=uid, fruit_id=k[0], week=k[1], reviewer=reviewer,
                                excluded=sorted(blocked[k]), path=f"{reviewer}/{rel}", sha256=sha))
        votes = [[r[side][f] for f in LABELS] for side in ROLES]
        # 离线包折叠参考值，避免意外显示。不能当作无答案的独立盲测包。
        encoded = base64.b64encode(json.dumps(votes, ensure_ascii=False).encode()).decode("ascii")
        payloads[reviewer].append(dict(id=uid, path=rel, votes=encoded))
        master.append([uid, reviewer, *k, r["owner"], r["co_review"], category(states),
                       "disagree" in states.values(), "pending" in states.values()])
    batch = batch_id(pilot_sha, assignments)
    manifest = dict(schema="b1-assign-v1", batch=batch, pilot_sha256=pilot_sha, assignments=assignments)
    dump(out / "manifest.json", manifest)
    dump(out / "dispatch.json", dict(batch=batch, seed=seed, sizes=dict(Counter(allocation.values())),
                                     extra_exclusions=extra, review=stats["joint"]["review"]))
    table(out / "分配总表-仅管理员.csv", ["代号", "复核人", "果实", "周次", "主标", "复标", "复核原因",
                                         "明确分歧", "含待复核"], master)
    (out / "统计.md").write_text(render(stats), encoding="utf8")
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    if template.count("/*DATA*/") != 1:
        raise ValueError("工作台模板不匹配")
    for reviewer, cases in payloads.items():
        folder = out / reviewer
        payload = json.dumps(dict(batch=batch, reviewer=reviewer, cases=cases), ensure_ascii=False)
        (folder / "index.html").write_text(template.replace("/*DATA*/", payload), encoding="utf8")
        guide = (f"{reviewer} 的个人任务，共 {len(cases)} 张。请勿转发。\n"
                 "先完整解压到本地，保留 photos 目录，用同一浏览器打开 index.html。\n"
                 "如参与过该图原判或见过参考，请选改派。否则按当周可见果面，单独填写两项和依据，锁定后再看原判。\n"
                 "参照双方记录分别裁决。证据不足选待复核，不能以多数票强行定性。\n"
                 "本机存储可能因换浏览器或清理缓存丢失。每次离开前导出进度，回来可导入。\n"
                 "全部处理后导出正式提交 JSON，私下交给 B。不要发送草稿或上传 GitHub。\n")
        (folder / "先读我.txt").write_text(guide, encoding="utf8")
        if archive:
            with ZipFile(out / f"B1-{reviewer}.zip", "x", compression=ZIP_STORED) as z:
                for rel in ["index.html", "先读我.txt", *(c["path"] for c in cases)]:
                    z.write(folder / rel, f"B1-{reviewer}/{rel}")
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot", type=Path, help="由 tools/merge.py 生成，同目录需有 sources.json")
    cli.add_argument("--index", type=Path, default=Path("local/attachment1_index.jsonl"))
    cli.add_argument("--data", type=Path, default=Path("../data"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--exclude", type=Path, help="补充查看历史的私有 JSON 数组")
    cli.add_argument("--no-zip", action="store_true")
    args = cli.parse_args()
    extra = json.loads(args.exclude.read_bytes()) if args.exclude else []
    manifest = prepare(args.pilot, args.index, args.data, args.out, seed=args.seed,
                       extra=extra, archive=not args.no_zip)
    print(manifest["batch"], dict(Counter(a["reviewer"] for a in manifest["assignments"])))


if __name__ == "__main__":
    main()
