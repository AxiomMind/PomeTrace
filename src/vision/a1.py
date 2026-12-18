"""A1 私有清单、离线检查与单卡分割。仓库根目录运行 python -m src.vision.a1 --help。"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import re
import subprocess
import sys

import numpy as np
from PIL import Image

from .masks import load_mask, save_mask, score_mask, summarize
from .plan import TAGS, from_protocol, prepare, freeze, verify, read_json, sha256

ROOT = Path(__file__).resolve().parents[2]


def _now():
    return datetime.now(timezone.utc)


def _image(path):
    with Image.open(path) as im:
        return im.convert("RGB")  # 保留原始像素坐标，不应用 EXIF 旋转


def run_fold(plan, out, data, runs, fold, factory, *, commit, command, smoke):
    """先测一张训练树图像。正式评估保留全部验收图，包括空预测。"""
    if not 1 <= fold <= len(plan["folds"]):
        raise ValueError("折号越界")
    split = plan["folds"][fold - 1]
    items = plan["items"]
    started = _now()
    run = runs / f"{started:%Y%m%dT%H%M%S%fZ}-f{fold}-{commit[:8]}"
    run.mkdir(exist_ok=False, parents=True)
    record = dict(task="A1", run_id=run.name, commit=commit, command=command,
                  started=started.isoformat(), status="running", seed=plan["seed"],
                  mode="smoke" if smoke else "evaluation", fold=fold, split=split,
                  frozen_sha256=sha256(out / "frozen.json"), python=platform.python_version())

    def checkpoint():
        temp = run / "run.tmp"
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
                        + "\n", encoding="utf8")
        temp.replace(run / "run.json")

    def truth(key):
        item = items[key]
        return load_mask(out / "masks" / f"{key}.png", (item["width"], item["height"]))

    def image(key):
        return _image(data / items[key]["path"])

    checkpoint()
    print(f"私有运行目录 {run}", flush=True)
    try:
        random.seed(plan["seed"])
        np.random.seed(plan["seed"])
        backend = factory()
        record["environment"] = backend.environment
        supports = [(image(k), truth(k)) for k in split["support"]]
        # 预热不使用验收树，也不计入验收结果。
        warmup = backend.predict(supports, supports[0][0])
        save_mask(run / "warmup.png", warmup)
        load_mask(run / "warmup.png", supports[0][0].size, allow_empty=True)
        record["warmup"] = dict(backend.last_stats)
        checkpoint()
        if not smoke:
            rows = []
            with (run / "samples.jsonl").open("x", encoding="utf8") as stream:
                for k in split["evaluation"]:
                    pred = backend.predict(supports, image(k))
                    scores = score_mask(truth(k), pred)
                    save_mask(run / "predictions" / f"{k}.png", pred)
                    row = dict(key=k, tags=items[k]["tags"], **scores, **backend.last_stats)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    rows.append(row)
            record["metrics"] = summarize(rows)
        record["status"] = "completed"
    except BaseException as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        record["finished"] = _now().isoformat()
        checkpoint()
    return run


def _commit(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("status", "--porcelain", "--", "src/vision", "protocol/folds.json"):
        raise ValueError("请先提交视觉代码和划分配置，保证记录的版本可复跑")
    return git("rev-parse", "HEAD")


def main(argv=None, *, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    gen = steps.add_parser("plan", help="抽取参考图和验收图，生成待标清单")
    gen.add_argument("--per-tree", type=int, default=3, help="每棵树验收果数量")
    gen.add_argument("--seed", type=int, choices=(17, 29, 43), default=17)
    lock = steps.add_parser("freeze", help="核验标注并冻结数据版本")
    check = steps.add_parser("check", help="用冻结清单检查文件，不载入模型")
    assets = steps.add_parser("assets", help="仅检查上游源码和可选权重，不访问 GPU")
    run = steps.add_parser("run", help="单卡预热或单折评估")
    for sub in (gen, lock, check, run):
        sub.add_argument("--version", default="a1", help="local/ 下的私有清单目录名")
        if sub != gen:
            sub.add_argument("--data", type=Path, default=root.parent / "data")
    run.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    for sub in (assets, run):
        sub.add_argument("--insid3", type=Path, required=True)
        sub.add_argument("--dinov3", type=Path, required=True)
        sub.add_argument("--weights", type=Path, required=sub is run)
    run.add_argument("--image-size", type=int, default=1024)
    run.add_argument("--batch", help="在 local/runs/A1 下隔离同一批预热和正式运行")
    run.add_argument("--smoke", action="store_true", help="只跑一张训练树图像，记录耗时和显存")
    args = parser.parse_args(argv)
    if args.step == "assets":
        from .insid3_backend import check_assets
        digest = check_assets(args.insid3, args.dinov3, args.weights)
        print("上游源码校验通过。", f"权重 SHA-256 {digest}" if digest else "未检查权重。")
        return
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.version):
        parser.error("--version 只允许字母、数字、下划线和连字符")
    out = root / "local" / args.version
    if args.step == "plan":
        plan = from_protocol(root, per_tree=args.per_tree, seed=args.seed)
        prepare(plan, out)
        print(f"已选 {len(plan['items'])} 张，请按 {out / 'queue.csv'} 标注，PNG 放入 masks/")
        return
    if args.step == "freeze":
        plan = read_json(out / "plan.json")
        expected = from_protocol(root, per_tree=plan["per_tree"], seed=plan["seed"])
        freeze(expected, out, args.data)
        print("清单已冻结", sha256(out / "frozen.json"))
        return
    plan = verify(out, args.data)
    if args.step == "check":
        print("清单与图像校验通过", sha256(out / "frozen.json"))
        for i, split in enumerate(plan["folds"], 1):
            keys = split["evaluation"]
            counts = {t: sum(t in plan["items"][k]["tags"] for k in keys) for t in TAGS}
            print(f"折 {i} 支持 {len(split['support'])} 验收 {len(keys)} 场景计数 {counts}")
        return

    def backend():
        from .insid3_backend import Insid3Backend
        import torch
        torch.manual_seed(plan["seed"])
        return Insid3Backend(args.insid3, args.dinov3, args.weights, args.image_size)

    command = ["python", "-m", "src.vision.a1", *(sys.argv[1:] if argv is None else argv)]
    runs = root / "local/runs/A1"
    if args.batch:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.batch):
            parser.error("--batch 必须为单个目录名")
        runs = runs / args.batch
    saved = run_fold(plan, out, args.data, runs, args.fold, backend,
                     commit=_commit(root), command=command, smoke=args.smoke)
    print("完成", saved / "run.json")


if __name__ == "__main__":
    main()
