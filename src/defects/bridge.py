"""用 A2 有效块建立 B2→D2 的同坐标接口。联调不提供训练许可或标签。"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .subspace import NormalFrame, Scope, fingerprint, fit_normal, require, tree, week_number


def selected_entries(index, scope):
    require((index["fold"], index["cutoff"], index["config_sha256"]) ==
            (scope.fold, scope.origin, scope.config) and
            fingerprint(index["config"]) == scope.config, "A2 索引版本不符")
    seen, selected = set(), []
    for row in index["entries"]:
        fid, w = row["fruit_id"], row["week"]
        key = fid, w
        require(key not in seen, "索引重复")
        seen.add(key)
        if key not in scope.permitted:  # 预留整果禁止打开特征
            continue
        scope.check(fid, w)
        require(row["role"] == "train" and row["status"] == "ready" and row["is_pilot"] is False
                and row["path"] == f"{w}__{fid}.npz" and row["support"], "样本或路径不可用")
        for ref in row["support"]:
            other = ref["fruit_id"]
            require(tree(other) not in scope.held and other not in scope.targets and other != fid
                    and week_number(ref["week"]) <= week_number(w), "支持图使用了同果、目标、留出树或未来图")
        selected.append(row)
    require(selected, "没有获准的联调帧")
    return selected


def read_frame(root, row, index, scope):
    fid, w = row["fruit_id"], row["week"]
    scope.check(fid, w)
    file = root / f"{w}__{fid}.npz"
    require(not file.is_symlink(), "拒绝缓存文件重定向")
    raw = file.read_bytes()
    require(sha256(raw).hexdigest() == row["sha256"], "A2 帧摘要错误")
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        for k, v in dict(key=f"{w}__{fid}", fold=scope.fold, cutoff=scope.origin,
                         weights_sha256=index["weights_sha256"], config_sha256=scope.config).items():
            require(z[k].shape == () and z[k].item() == v, "A2 帧版本错误")
        mask, cover = z["valid"], z["coverage"]
        require(mask.shape == (5, 1024) and mask.dtype == np.bool_ and mask[0].any()
                and ((0 <= cover) & (cover <= 1)).all()
                and np.array_equal(cover >= .5, mask), "无效覆盖率或掩码")
        patches, coords, boxes = z["patches"], z["coords"], z["boxes"]
        require(patches.shape == (5, 1024, 1024) and patches.dtype == np.float16
                and boxes.shape == (5, 4) and coords.shape == (5, 1024, 2), "A2 形状错误")
        view, cell = np.nonzero(mask)
        pos = np.column_stack([cell % 32, cell // 32])
        lo, hi = boxes[view, :2], boxes[view, 2:]
        expected = lo + (pos + .5) / 32 * (hi - lo)
        require((hi > lo).all() and (lo >= 0).all() and (hi <= z["image_hw"][::-1]).all()
                and np.array_equal(expected.astype(np.float32), coords[view, cell]), "坐标错位")
        return patches[view, cell], np.column_stack((view, cell, coords[view, cell])).astype(np.float32)


def d2_frame(patches, xy, *, fruit_id, week, support_max_week, scope, space, version,
             evaluation_keys=None):
    """顺序为 view, cell, x, y。每个有效格点保留一次，同位置的不同视图不合并。"""
    require(patches.ndim == 2 and patches.shape[1] == 1024 and xy.shape == (len(patches), 4)
            and np.isfinite(xy).all() and (xy >= 0).all() and (xy[:, 0] < 5).all()
            and (xy[:, 1] < 1024).all() and (xy[:, :2] == np.floor(xy[:, :2])).all()
            and (np.diff(xy[:, 0] * 1024. + xy[:, 1]) > 0).all(), "坐标缺失、重复或乱序")
    require(1 <= support_max_week <= week_number(week) <= scope.origin and version,
            "支持图周次或版本错误")
    if evaluation_keys is None:
        scope.check(fruit_id, week)
    else:
        require(not space.audit.get("synthetic") and tree(fruit_id) in scope.held
                and fruit_id not in scope.targets and (fruit_id, week) in evaluation_keys,
                "留出推理须使用独立核准的评估键和真实正常库")
    if space.audit.get("synthetic"):
        require(version == "b2-interface-only", "模拟正常库不能冒用正式版本")
    else:
        require(scope == space.scope and version != "b2-interface-only", "库与用途或许可不一致")
    residual = space.residual(patches, fruit_id=fruit_id, week=week, fold=scope.fold,
                              origin=scope.origin, config=scope.config)
    return dict(held_fold=scope.fold, origin=f"week_{scope.origin:02d}", fruit_id=fruit_id,
                week=week, version=version, support_max_week=support_max_week,
                patch=patches, keep=np.ones(len(xy), bool), xy=xy,
                residual=residual, residual_xy=xy.copy(), normal_max_week=space.audit["normal_max_week"],
                bank_sha256=fingerprint(space.audit), config_sha256=scope.config)


def pack_history(frames, fruit_ids, origin):
    """frames 为同一折和版本的有效前缀映射，缺周维持全空，末周不可缺。"""
    require(fruit_ids and len(set(fruit_ids)) == len(fruit_ids) and 3 <= origin <= 10 and frames,
            "无效批次")
    weeks = [f"week_{w:02d}" for w in range(origin - 2, origin + 1)]
    k = max(len(frame["keep"]) for frame in frames.values())
    score = np.zeros((len(fruit_ids), 3, k, 1), np.float32)
    valid = np.zeros(score.shape[:3], bool)
    identity, banks = set(), {}
    for (fid, w), frame in frames.items():
        require(fid in fruit_ids and w in weeks and (fid, w, weeks[-1]) ==
                (frame["fruit_id"], frame["week"], frame["origin"]), "批次主键错误")
        require(1 <= frame["normal_max_week"] <= week_number(w)
                and 1 <= frame["support_max_week"] <= week_number(w), "历史帧使用了超前观测")
        require(banks.setdefault(fid, frame["bank_sha256"]) == frame["bank_sha256"],
                "同一果实窗口混用正常库")
        identity.add((frame["held_fold"], frame["version"], frame["config_sha256"]))
        b, t = fruit_ids.index(fid), weeks.index(w)
        mask, values = frame["keep"], frame["residual"]
        n = len(mask)
        require(mask.shape == (n,) and mask.dtype == np.bool_ and n > 0 and mask.all()
                and frame["xy"].shape == (n, 4) and np.array_equal(frame["xy"], frame["residual_xy"])
                and values.shape == (n, 1) and np.isfinite(values).all() and (values >= 0).all(),
                "期望未填充且坐标逐项一致的有效块")
        score[b, t, :n], valid[b, t, :n] = values, True
    require(len(identity) == 1 and valid[:, -1].any(axis=1).all(), "混用折或版本，或起点缺失")
    return dict(residual=score, valid=valid, history_valid=valid.any(axis=2))


def synthetic_space(scope, query_fruits, seed):
    """只产生 3 组独立的随机向量，绝不从 A2 联调帧估计参数。"""
    rng = np.random.default_rng(seed)
    ids = [f"{i}_99999999" for i in range(1, 11) if i not in scope.held][:3]
    keys = frozenset((fid, "week_01") for fid in ids)
    synthetic = Scope(scope.fold, scope.origin, scope.config, scope.held, scope.targets, keys)
    inputs = [NormalFrame(fid, "week_01", scope.fold, scope.origin, scope.config,
                          rng.standard_normal((32, 1024), dtype=np.float32), 0, 0, True, True)
              for fid in ids]
    space = fit_normal(inputs, synthetic, query_fruits=query_fruits, through=1, rank=16, seed=seed)
    space.audit.update(synthetic=True, training_allowed=False)
    return space


def smoke(root, protocol, pins, out, seed=17):
    """读取受限联调包，按私有交接摘要验证输入。仅写到新的输出目录。"""
    raw = (root / "index.json").read_bytes()
    require(sha256(raw).hexdigest() == pins["index_sha256"], "索引摘要错误")
    index = json.loads(raw)
    require(sha256((protocol / "folds.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            == index["groups_sha256"], "A2 分折不符")
    scope = Scope.from_files(protocol, pins["policies"], index["fold"], index["cutoff"],
                             index["config_sha256"])
    selected = selected_entries(index, scope)
    keys = [(r["fruit_id"], r["week"]) for r in selected]
    require(fingerprint(keys) == pins["permitted_keys_sha256"], "联调交集与预先核对范围不同")
    fruits = list(dict.fromkeys(k[0] for k in keys))
    space = synthetic_space(scope, set(fruits), seed)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    space.save_audit(out / "synthetic-bank.json")
    directory = out / "d2" / f"fold_{scope.fold}" / f"week_{scope.origin:02d}"
    directory.mkdir(parents=True)
    frames = {}
    for row in selected:
        fid, w = row["fruit_id"], row["week"]
        x, xy = read_frame(root, row, index, scope)
        last = max(week_number(ref["week"]) for ref in row["support"])
        frame = d2_frame(x, xy, fruit_id=fid, week=w, support_max_week=last,
                         scope=scope, space=space, version="b2-interface-only")
        with (directory / f"{fid}__{w}.npz").open("xb") as dest:
            np.savez(dest, **frame)
        frames[fid, w] = frame
    batch = pack_history(frames, fruits, scope.origin)
    visible = batch["history_valid"]
    with (out / "history.npz").open("xb") as dest:
        np.savez(dest, **batch, fruit_id=np.array(fruits), scratch=np.full(visible.shape, -1, np.int8))
    with (out / "local_review.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["果实", "周次", "视图", "格点", "原图x", "原图y", "人工局部框",
                         "可见性", "反光或果萼", "病斑证据", "划痕证据", "复核人", "时间", "来源"])
        for fid, w in keys:
            writer.writerow([fid, w] + [""] * 12)
    summary = dict(fold=scope.fold, origin=scope.origin, seed=seed, input_frames=len(index["entries"]),
                   frames=len(selected), fruits=len(fruits), valid=int(batch["valid"].sum()),
                   masked=int((~batch["valid"]).sum()), visible=visible.sum(0).tolist(),
                   complete=int(visible.all(1).sum()), shape=list(batch["residual"].shape),
                   synthetic_bank=True, training_allowed=False, labels_used=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    files = [p for p in out.rglob("*") if p.is_file()]
    with (out / "SHA256SUMS").open("x") as sums:
        for path in sorted(files):
            sums.write(sha256(path.read_bytes()).hexdigest() + "  " + path.relative_to(out).as_posix() + "\n")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--pins", type=Path, required=True)
    cli.add_argument("--protocol", type=Path, default=Path("protocol"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(smoke(args.input, args.protocol, json.loads(args.pins.read_bytes()), args.out))
