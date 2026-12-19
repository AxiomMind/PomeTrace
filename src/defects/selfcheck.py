"""合成图块的五折、三种子接口检查。示意图只呈现构造的向量扰动。"""
import argparse
import json
from pathlib import Path

import numpy as np

from .subspace import NormalFrame, Scope, fit_normal, require


def example(groups, fold, seed):
    rng = np.random.default_rng(seed)
    held = frozenset(groups[fold - 1])
    # 非数据集主键。正常块位于前 8 维，异常扰动位于其正交补。
    fids = [f"{i}_99999999" for i in range(1, 11) if i not in held][:3]
    query = f"{min(held)}_99999998"
    scope = Scope(fold, 6, "synthetic", held, frozenset(),
                  frozenset((fid, "week_02") for fid in fids))
    frames = []
    for i, fid in enumerate(fids):
        x = np.zeros((24 + i, 1024), np.float32)
        x[:, :8] = rng.standard_normal((len(x), 8))
        frames.append(NormalFrame(fid, "week_02", fold, 6, "synthetic", x, 0, 0, True, True))
    space = fit_normal(frames, scope, through=2, query_fruits={query}, seed=seed, rank=8, per_fruit=20)
    space.audit.update(synthetic=True, training_allowed=False)
    x = np.zeros((3, 16, 16, 1024), np.float32)
    x[..., :8] = rng.standard_normal((3, 16, 16, 8))
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    x[1, 4:12, 7, 8] = 1
    x[2, 6:10, 6:10, 8] = 1
    score = space.residual(x.reshape(-1, 1024), fruit_id=query, week="week_03",
                           fold=fold, origin=6, config="synthetic").reshape(x.shape[:-1])
    expected = (x[..., 8] > 0) / np.sqrt(2)
    err = float(np.max(np.abs(score - expected)))
    require(err < 1e-5, "合成残差偏离解析值")
    return score, space, err


def illustration(maps):
    chunks = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 330" role="img">',
              '<title>合成投影残差示意，局部扰动会产生响应</title>',
              '<rect width="780" height="330" fill="#f4f7f8"/>',
              '<g font-family="sans-serif" fill="#183046">',
              '<text x="30" y="34" font-size="20" font-weight="bold">合成图块的投影残差</text>',
              '<text x="750" y="33" text-anchor="end" font-size="14">蓝色 ≈ 0　橙色 ≈ 0.707</text>']
    for i, (grid, title) in enumerate(zip(maps, ("无扰动", "线形扰动", "块状扰动"))):
        x = 30 + i * 252
        chunks.append(f'<rect x="{x}" y="50" width="208" height="208" fill="#1f5272"/>')
        for row, col in zip(*np.nonzero(grid > .35)):
            chunks.append(f'<rect x="{x+13*col}" y="{50+13*row}" width="13" height="13" fill="#ffaf46"/>')
        chunks.append(f'<text x="{x+104}" y="283" text-anchor="middle" font-size="16">{title}</text>')
    chunks.append('<text x="30" y="315" font-size="14">每格为一个模拟向量。颜色只表示离开正常子空间的程度，不能区分病斑、划痕与反光。</text></g></svg>')
    return "\n".join(chunks) + "\n"


def check(out):
    groups = json.loads((Path(__file__).resolve().parents[2] / "protocol/folds.json").read_bytes())
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    errors = []
    for fold in range(1, 6):
        for seed in (17, 29, 43):
            maps, space, err = example(groups, fold, seed)
            space.save_audit(out / f"synthetic-f{fold}-s{seed}.json")
            errors.append(err)
            if fold == 1 and seed == 17:
                (out / "synthetic.svg").write_text(illustration(maps), encoding="utf8")
    result = dict(synthetic=True, checks=len(errors), max_abs_error=max(errors),
                  per_bank=60, rank=8, training_allowed=False)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    print(check(cli.parse_args().out))
