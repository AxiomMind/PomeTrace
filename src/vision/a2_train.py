"""A2 树五折训练接口。命令行只跑合成图块和模拟标签，不能用于报告实测精度。"""
import argparse
import json
from pathlib import Path
import random
import re
from statistics import fmean

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (17, 29, 43)


def tree(row):
    return int(row["fruit_id"].split("_")[0])


def check_rows(rows, groups, fold, cutoff):
    """fold 是本次运行的折号。树的归属独立从果实编号和五折协议核对。"""
    if (len(groups) != 5 or any(len(g) != 2 or any(type(t) is not int for t in g) for g in groups)
            or sorted(t for g in groups for t in g) != list(range(1, 11))
            or type(fold) is not int or fold not in range(1, 6)
            or type(cutoff) is not int or cutoff not in range(1, 11)):
        raise ValueError("需要 10 棵树的五折协议，截止周限 1 至 10")
    seen = set()
    for r in rows:
        key = r["fruit_id"], r["week"]
        if (not re.fullmatch(r"(?:10|[1-9])_[1-9][0-9]*", key[0])
                or not re.fullmatch(r"week_(?:0[1-9]|10)", key[1])
                or int(key[1][-2:]) > cutoff or key in seen
                or type(r["fold"]) is not int or type(r["cutoff"]) is not int
                or r["fold"] != fold or r["cutoff"] != cutoff):
            raise ValueError("样本标识重复、混折、混截止周或包含未来照片")
        if r["role"] != ("eval" if tree(r) in groups[fold - 1] else "train"):
            raise ValueError("训练或评估角色与留出树不符")
        if (type(r["is_pilot"]) is not bool or type(r["stage"]) is not int
                or r["stage"] not in (-1, 0, 1, 2)):
            raise ValueError("试标标记或阶段编码错误")
        seen.add(key)
    if (not any(r["role"] == "train" and r["stage"] >= 0 for r in rows)
            or not any(r["role"] == "eval" for r in rows)):
        raise ValueError("缺少有监督的训练数据或留出样本")


def metrics(rows):
    """混淆矩阵按真值行、预测列。缺任一真值类时三类宏 F1 为 null。"""
    cm = [[0] * 3 for _ in range(3)]
    unknown = 0
    for row in rows:
        y, p = row["stage"], row["pred"]
        if y not in (-1, 0, 1, 2) or p not in (0, 1, 2):
            raise ValueError("阶段编码越界")
        if y == -1:
            unknown += 1
        else:
            cm[y][p] += 1
    support = list(map(sum, cm))
    n = sum(support)
    f1 = [2 * cm[i][i] / (support[i] + sum(col)) if support[i] else None
          for i, col in enumerate(zip(*cm))]
    error = sum(abs(i - j) * count for i, row in enumerate(cm) for j, count in enumerate(row))
    return dict(n=n, unknown=unknown, support=support, confusion=cm, f1=f1,
                macro_f1=fmean(f1) if all(support) else None,
                initial_recall=cm[1][1] / support[1] if support[1] else None,
                mae=error / n if n else None)


def breakdown(oof):
    # 非试标身份本身不足以证明盲测，保留中性名称。
    return dict(overall=metrics(oof), pilot=metrics(r for r in oof if r["is_pilot"]),
                non_pilot=metrics(r for r in oof if not r["is_pilot"]),
                by_tree={str(t): metrics(r for r in oof if tree(r) == t)
                         for t in sorted({tree(r) for r in oof})})


def collate(rows):
    """对齐一批不同长度的冻结特征。标签、周次和树编号不传入模型。"""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    for r in rows:
        if (r["patches"].shape[:1] != r["valid"].shape
                or r["valid"].shape != r["view_id"].shape or r["valid"].dtype != torch.bool):
            raise ValueError("图块与有效掩码、视图长度不匹配")
    batch = {k: pad_sequence([r[k].detach() for r in rows], batch_first=True)
             for k in ("patches", "valid", "view_id")}
    batch["global_cls"] = torch.stack([r["global_cls"].detach() for r in rows])
    return batch


def fit_fold(rows, groups, *, fold, method, seed, cutoff, epochs=1, batch_size=8,
             device="cpu", lr=1e-3, load_features=None):
    """单折固定轮数。可传 load_features(row) 惰性加载，返回模型、私有 OOF、分组指标。"""
    if seed not in SEEDS or epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("训练配置无效")
    rows = list(rows)
    check_rows(rows, groups, fold, cutoff)
    train = [r for r in rows if r["role"] == "train" and r["stage"] >= 0]
    held = [r for r in rows if r["role"] == "eval"]
    model = fit_head(train, method=method, seed=seed, epochs=epochs, batch_size=batch_size,
                     device=device, lr=lr, load_features=load_features)
    oof = predict_head(model, held, method=method, seed=seed, fold=fold, cutoff=cutoff,
                       batch_size=batch_size, device=device, load_features=load_features)
    report = breakdown(oof)
    report.update(fold=fold, train_n=len(train),
                  train_support=[sum(r["stage"] == y for r in train) for y in range(3)])
    return model, oof, report


def _batches(data, batch_size, device, load_features):
    for start in range(0, len(data), batch_size):
        part = data[start:start + batch_size]
        inputs = collate([load_features(r) for r in part] if load_features else part)
        yield part, {k: v.to(device) for k, v in inputs.items()}


def fit_head(train, *, method, seed, epochs, batch_size, device, lr, load_features):
    """Fit only. No validation, held features, or scoring."""
    import torch
    from .a2_models import A2Model

    if not train or any(r["role"] != "train" or r["stage"] not in range(3) for r in train):
        raise ValueError("Invalid supervised rows")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = A2Model(method).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        rng.shuffle(train)
        for part, inputs in _batches(train, batch_size, device, load_features):
            optimizer.zero_grad(set_to_none=True)
            stage = torch.tensor([r["stage"] for r in part], device=device)
            loss = model.loss(model(**inputs)["logits"], stage)
            loss.backward()
            optimizer.step()

    return model


def predict_head(model, held, *, method, seed, fold, cutoff, batch_size, device, load_features):
    import torch

    model.eval()
    oof = []
    with torch.inference_mode():
        for part, inputs in _batches(held, batch_size, device, load_features):
            prob = model(**inputs)["prob"].cpu()
            for r, p, pred in zip(part, prob.tolist(), prob.argmax(-1).tolist()):
                oof.append(dict(fruit_id=r["fruit_id"], week=r["week"], is_pilot=r["is_pilot"],
                                fold=fold, cutoff=cutoff, method=method, seed=seed,
                                stage=r["stage"], pred=pred, prob=p))
    return oof


def save_private(path, oof):
    """写到新的私有运行目录。未标注样本保留预测，不进入错误清单。"""
    path.mkdir(parents=True, exist_ok=False)
    with (path / "oof.jsonl").open("x", encoding="utf8") as out, \
            (path / "errors.jsonl").open("x", encoding="utf8") as errors:
        for row in oof:
            line = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            out.write(line)
            if row["stage"] >= 0 and row["pred"] != row["stage"]:
                errors.write(line)


def simulate(groups, *, device="cpu", epochs=1, batch_size=8):
    """固定合成数据，遍历四个模型、三个种子和五折，绝不加载真实特征或标签。"""
    import torch
    from .a2_models import METHODS

    gen = torch.Generator().manual_seed(17)
    samples = []
    for t in range(1, 11):
        for i, y in enumerate((0, 1, 2, -1), 1):
            k = 5 + i
            samples.append(dict(fruit_id=f"{t}_{i}", week="week_01", cutoff=10, stage=y,
                                is_pilot=i == 1 + t % 3, patches=torch.randn(k, 1024, generator=gen),
                                global_cls=torch.randn(1024, generator=gen),
                                view_id=torch.arange(k) % 5, valid=torch.arange(k) < k - 1))
    results, oof = [], []
    for method in METHODS:
        for seed in SEEDS:
            folds, predictions = [], []
            for fold, held in enumerate(groups, 1):
                rows = [dict(r, fold=fold, role="eval" if tree(r) in held else "train")
                        for r in samples]
                _, part, report = fit_fold(rows, groups, fold=fold, method=method, seed=seed,
                                           cutoff=10, epochs=epochs, batch_size=batch_size,
                                           device=device)
                folds.append(report)
                predictions.extend(part)
            results.append(dict(method=method, seed=seed, folds=folds, **breakdown(predictions)))
            oof.extend(dict(row, synthetic=True) for row in predictions)
    return dict(synthetic=True, real_evaluation=False, results=results), oof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", required=True, action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--save-private", action="store_true")
    args = parser.parse_args(argv)
    import torch
    if args.device == "cpu":
        torch.set_num_threads(1)
    groups = json.loads((ROOT / "protocol/folds.json").read_bytes())
    summary, oof = simulate(groups, device=args.device, epochs=args.epochs, batch_size=args.batch_size)
    if args.save_private:
        from datetime import datetime, timezone
        folder = ROOT / "local/runs/A2" / datetime.now(timezone.utc).strftime("synthetic-%Y%m%dT%H%M%S%fZ")
        save_private(folder, oof)
        (folder / "summary.json").write_text(json.dumps(summary, allow_nan=False), encoding="utf8")
    print(json.dumps(dict(synthetic=True, real_evaluation=False, methods=4, seeds=SEEDS,
                          folds=len(groups), fits=sum(len(r["folds"]) for r in summary["results"]),
                          predictions=len(oof), device=args.device, epochs=args.epochs,
                          batch_size=args.batch_size), allow_nan=False))


if __name__ == "__main__":
    main()
