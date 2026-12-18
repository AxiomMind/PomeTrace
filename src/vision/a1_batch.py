"""A1 离线批次。先核验输入和 GPU，再用独立进程预热、逐折评测。"""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import platform
from pathlib import Path
import subprocess
import sys

from .a1 import ROOT, _commit
from .a1_summary import aggregate
from .insid3_backend import check_assets
from .plan import new_json, read_json, sha256, verify


def run_one(batch, config, fold, smoke=False):
    cmd = [sys.executable, "-m", "src.vision.a1", "run", "--batch", batch.name,
           "--fold", str(fold), *config]
    if smoke:
        cmd.append("--smoke")
    before = set(batch.glob("*/run.json"))
    subprocess.run(cmd, cwd=ROOT, check=True)
    (path,) = set(batch.glob("*/run.json")) - before
    log = read_json(path)
    mode = "smoke" if smoke else "evaluation"
    if log["mode"] != mode or log["fold"] != fold or log["status"] != "completed":
        raise RuntimeError("未找到本次任务的完整运行记录")
    return path.parent


def evaluate(batch, config, frozen, mode):
    if mode == "check":
        return
    smoke = run_one(batch, config, 1, smoke=True)
    if mode == "smoke":
        return
    runs = [run_one(batch, config, fold) for fold in range(1, 6)]
    report = aggregate(frozen, runs)
    first = read_json(smoke / "run.json")
    actual = read_json(runs[0] / "run.json")
    if any(first[key] != actual[key] for key in ("commit", "environment", "frozen_sha256")):
        raise ValueError("预热与正式运行版本不一致")
    new_json(batch / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["check", "smoke", "full"])
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data")
    deps = ROOT / "local/a1-deps"
    parser.add_argument("--insid3", type=Path, default=deps / "INSID3")
    parser.add_argument("--dinov3", type=Path, default=deps / "dinov3")
    parser.add_argument("--weights", type=Path, default=deps / "weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
    args = parser.parse_args()
    commit = _commit(ROOT)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    batch = ROOT / "local/runs/A1" / f"batch-{stamp}-{commit[:8]}"
    batch.mkdir(parents=True)
    print("私有批次", batch.name, flush=True)
    out = ROOT / "local/a1"
    frozen = out / "frozen.json"
    plan = verify(out, args.data)
    check_assets(args.insid3, args.dinov3)
    import torch
    available = torch.cuda.is_available()
    count = torch.cuda.device_count()
    bf16 = available and torch.cuda.is_bf16_supported()
    errors = []
    if not available or count != 1 or not bf16:
        errors.append("需要一张可见且支持 BF16 的 CUDA GPU")
    weights_hash = None
    if args.weights.is_file():
        try:
            weights_hash = check_assets(args.insid3, args.dinov3, args.weights)
        except ValueError:
            errors.append("权重 SHA-256 校验失败")
    else:
        errors.append("缺少 DINOv3 ViT-L/16 LVD-1689M 权重")
    deps = ("torchvision", "numpy", "Pillow", "einops", "scikit-learn", "pycocotools")
    record = dict(task="A1", batch=batch.name, mode=args.mode, commit=commit,
                  frozen_sha256=sha256(frozen), seed=plan["seed"], verified_masks=len(plan["items"]),
                  sources_checked=True, weights_sha256=weights_hash, cuda_available=available,
                  gpu_count=count, gpu=torch.cuda.get_device_name() if available else None,
                  bf16=bf16 if available else None, python=platform.python_version(),
                  torch=str(torch.__version__), cuda=torch.version.cuda,
                  dependencies={name: version(name) for name in deps},
                  status="blocked" if errors else "ready", blockers=errors)
    new_json(batch / "preflight.json", record)
    if errors:
        raise SystemExit(" / ".join(errors))
    config = [v for name in ("data", "insid3", "dinov3", "weights")
              for v in ("--" + name, str(getattr(args, name).resolve()))]
    evaluate(batch, config, frozen, args.mode)
    print("批次完成", batch.name, flush=True)


if __name__ == "__main__":
    main()
