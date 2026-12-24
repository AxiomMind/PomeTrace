"""用 A2 有效块建立 B2→D2 的同坐标接口。联调不提供训练许可或标签。"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .subspace import (NormalFrame, Scope, fingerprint, fit_normal, parse_json,
                       require, tree, valid_sha, week_number)

# 与 A2 5a49200 的 src.vision.insid3_backend.WEIGHT_SHA256 同步。这里核对版本声明。
WEIGHT_SHA256 = "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035"
ARRAYS = {
    "patches": ((5, 1024, 1024), np.float16),
    "coords": ((5, 1024, 2), np.float32),
    "valid": ((5, 1024), np.bool_),
    "coverage": ((5, 1024), np.float32),
    "boxes": ((5, 4), np.int32),
    "image_hw": ((2,), np.int32),
    "global_cls": ((1024,), np.float16),
}


def _check_versions(index, scope):
    for name, version in (("schema", 1), ("fold", scope.fold), ("cutoff", scope.origin)):
        require(type(index.get(name)) is int and index[name] == version, "A2 索引折、截止周或版本错误")
    config = index.get("config")
    require(index.get("weights_sha256") == WEIGHT_SHA256, "A2 权重声明与约定不符")
    require(isinstance(config, dict) and fingerprint(config) == index.get("config_sha256") == scope.config
            and valid_sha(scope.groups_sha256) and valid_sha(scope.frozen_sha256)
            and config.get("groups_sha256") == index.get("groups_sha256") == scope.groups_sha256
            and config.get("frozen_sha256") == scope.frozen_sha256, "配置、内外折摘要或 A1 摘要不符")
    require(config.get("views") == ["full", "TL", "TR", "BL", "BR"]
            and config.get("local_fraction") == .6 and config.get("image_size") == 512
            and config.get("patch_size") == 16 and config.get("feature_dim") == 1024
            and config.get("valid_min_fraction") == .5, "A2 网格配置不符")
    legacy = config.get("revision") == "visual-v2"
    require(not scope.reconstructed or legacy, "重建计划只能复查历史 visual-v2")
    require(valid_sha(scope.allowlist_sha256) and
            (config.get("allowlist_sha256") == scope.allowlist_sha256
             or (legacy and "allowlist_sha256" not in config)), "A2 双许可摘要不符")


def _check_entry(row, scope):
    fid, w = row["fruit_id"], row["week"]
    scope.check(fid, w)
    _check_source(row, scope, "train")


def _check_source(row, scope, role):
    """核对路径、用途及逐周支持。调用者须先按用途核对果周范围。"""
    fid, w = row["fruit_id"], row["week"]
    require(row.get("role") == role and row.get("status") == "ready" and row.get("is_pilot") is False
            and row.get("path") == f"{w}__{fid}.npz" and valid_sha(row.get("sha256")),
            "样本角色、路径或摘要无效")
    _check_support(row, scope)


def _check_support(row, scope):
    """只核对支持关系，不授予帧读取或训练权限。"""
    fid, w = row["fruit_id"], row["week"]
    refs = row.get("support")
    require(isinstance(refs, list) and refs and all(isinstance(r, dict) for r in refs),
            "缺少支持图清单")
    actual = [(r.get("fruit_id"), r.get("week")) for r in refs]
    expected = {(f, week) for f, week in scope.support if f != fid and week <= w}
    require(all(isinstance(f, str) and isinstance(week, str) for f, week in actual)
            and len(actual) == len(expected) and set(actual) == expected,
            "支持图重复、缺失或与 A1 本折截止周的异果支持集不符")


def selected_entries(index, scope):
    _check_versions(index, scope)
    seen, selected = set(), []
    for row in index["entries"]:
        fid, w = row["fruit_id"], row["week"]
        tree(fid)
        key = fid, w
        require(week_number(w) <= scope.origin and key not in seen, "索引周次越界或重复")
        seen.add(key)
        if key not in scope.permitted:  # 在打开任何 NPZ 之前排除预留整果
            continue
        _check_entry(row, scope)
        selected.append(row)
    require(selected, "没有获准的联调帧")
    return selected


def _check_grid(arrays):
    """先复建五个框及全网格，再应用掩码。无效格点也不能掩盖视图错位。"""
    for name, (shape, dtype) in ARRAYS.items():
        a = arrays[name]
        require(a.shape == shape and a.dtype == dtype and
                (a.dtype.kind != "f" or np.isfinite(a).all()), f"A2 {name} 形状、类型或数值错误")
    h, w = arrays["image_hw"]
    boxes = arrays["boxes"]
    left, top, right, bottom = boxes[0].tolist()
    require(0 <= left < right <= w and 0 <= top < bottom <= h, "全果框越界")
    dw = (3 * (right - left) + 4) // 5
    dh = (3 * (bottom - top) + 4) // 5
    quadrants = [(x, y, x+dw, y+dh) for y in (top, bottom-dh) for x in (left, right-dw)]
    require(np.array_equal(boxes[1:], quadrants), "四角裁剪须按左上、右上、左下、右下排列")
    row, col = np.divmod(np.arange(1024), 32)
    offsets = (np.column_stack((col, row)) + .5) / 32
    lo, hi = boxes[:, None, :2], boxes[:, None, 2:]
    centres = lo + offsets * (hi - lo)
    require(np.array_equal(centres.astype(np.float32), arrays["coords"]), "全网格坐标错位")
    mask, cover = arrays["valid"], arrays["coverage"]
    require(mask[0].any() and ((0 <= cover) & (cover <= 1)).all()
            and np.array_equal(cover >= .5, mask), "无效覆盖率或掩码")


def read_frame(root, row, index, scope):
    # 直接调用时也须核对版本和支持图，避免绕开 selected_entries。
    _check_versions(index, scope)
    _check_entry(row, scope)
    require(row in index["entries"], "待读条目不在已核对的 A2 索引")
    return _read_verified(root, row, scope)


def _read_verified(root, row, scope):
    """索引、角色、支持及许可已在各自入口通过校验。"""
    fid, w = row["fruit_id"], row["week"]
    file = root / row["path"]
    require(not file.is_symlink(), "拒绝缓存文件重定向")
    raw = file.read_bytes()
    require(sha256(raw).hexdigest() == row["sha256"], "A2 帧摘要错误")
    meta = dict(key=f"{w}__{fid}", fold=scope.fold, cutoff=scope.origin,
                weights_sha256=WEIGHT_SHA256, config_sha256=scope.config)
    archive = np.load(BytesIO(raw), allow_pickle=False)
    require(isinstance(archive, np.lib.npyio.NpzFile), "A2 需要 NPZ 文件")
    with archive as z:
        names = ARRAYS.keys() | meta.keys()
        require(len(z.files) == len(names) and set(z.files) == names, "NPZ 字段重复、缺失或多余")
        for k, v in meta.items():
            value = z[k]
            require(value.shape == () and type(value.item()) is type(v) and value.item() == v, "A2 帧版本错误")
        arrays = {k: z[k] for k in ARRAYS}
    _check_grid(arrays)
    view, cell = np.nonzero(arrays["valid"])
    selected = arrays["patches"][view, cell]
    if "evidence" in row or "quality_sha256" in row:
        require(type(row.get("valid_patches")) is int and len(view) == row["valid_patches"]
                and not arrays["patches"][~arrays["valid"]].any()
                and np.any(selected != 0, axis=1).all(), "发布帧有效图块数量或内容不符")
    xy = np.column_stack((view, cell, arrays["coords"][view, cell])).astype(np.float32)
    return selected, xy


def d2_frame(patches, xy, *, fruit_id, week, support_max_week, scope, space, version,
             evaluation_keys=None):
    """顺序为 view, cell, x, y。每个有效格点保留一次，同位置的不同视图不合并。"""
    require(scope.fold in range(1, 6), "全量重训请使用独立的 refit 入口")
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
    return _joint_frame(patches, xy, fruit_id=fruit_id, week=week, support_max_week=support_max_week,
                        scope=scope, space=space, version=version)


def _joint_frame(patches, xy, *, fruit_id, week, support_max_week, scope, space, version):
    require(patches.ndim == 2 and patches.shape[1] == 1024 and xy.shape == (len(patches), 4)
            and np.isfinite(xy).all() and (xy >= 0).all() and (xy[:, 0] < 5).all()
            and (xy[:, 1] < 1024).all() and (xy[:, :2] == np.floor(xy[:, :2])).all()
            and (np.diff(xy[:, 0] * 1024. + xy[:, 1]) > 0).all(), "坐标缺失、重复或乱序")
    require(1 <= support_max_week <= week_number(week) <= scope.origin and version,
            "支持图周次或版本错误")
    residual = space.residual(patches, fruit_id=fruit_id, week=week, fold=scope.fold,
                              origin=scope.origin, config=scope.config)
    require(np.isfinite(residual).all() and (residual >= 0).all(), "异常残差无效")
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
    require(not (root / "index.json").is_symlink(), "拒绝重定向的索引")
    raw = (root / "index.json").read_bytes()
    require(sha256(raw).hexdigest() == pins["index_sha256"], "索引摘要错误")
    index = parse_json(raw)
    scope = Scope.from_files(protocol, pins["policies"], index["fold"], index["cutoff"],
                             pins.get("config_sha256"), a1_plan=pins.get("a1_plan"),
                             a1_plan_sha256=pins.get("a1_plan_sha256"),
                             frozen_sha256=pins.get("frozen_sha256"),
                             reconstructed_for_smoke=pins.get("reconstructed_for_smoke", False))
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
                   synthetic_bank=True, training_allowed=False, labels_used=False,
                   allowlist_sha256=scope.allowlist_sha256, a1_reconstructed=scope.reconstructed,
                   weights_checked=True, geometry_checked=True)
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
    print(smoke(args.input, args.protocol, parse_json(args.pins.read_bytes()), args.out))
