"""Private, read-only QC of one authorized D2 development frame. No inference or grading."""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from .bridge import _read_verified
from .d2_release import check_withheld_source, retained_keys
from .d2_residuals import _aligned, _frame_scope, _mixed_pin, _source, at_origin
from .refit import BANK_SEED
from .subspace import parse_json, require, valid_sha, week_number

VIEWS = ("full", "TL", "TR", "BL", "BR")


def _checked(path, pin):
    require(path.absolute() == path.resolve() and path.is_file() and valid_sha(pin),
            "文件位置或摘要无效")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "文件摘要不符")
    return raw


def _map_svg(xy, values, selected, caption, notice):
    """All views share one frame-relative scale. Gray cells are absent, not zeros."""
    low, high = float(values.min()), float(values.max())
    start, end = np.array([30, 69, 117]), np.array([255, 208, 88])
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1260 420" '
             'font-family="sans-serif" fill="#172739" font-size="16">',
             '<rect width="1260" height="420" fill="white"/>',
             f'<text x="30" y="36" font-weight="bold" font-size="22" fill="#a21635">{notice}</text>',
             f'<text x="30" y="68">{caption}　有效格 {len(values)}　局部复核 {len(selected)} 格</text>']
    for v, name in enumerate(VIEWS):
        x = 30 + 244*v
        parts.append(f'<text x="{x}" y="105">{v}　{name}</text>'
                     f'<rect x="{x}" y="119" width="224" height="224" fill="#e9edf1"/>')
    for i, (point, val) in enumerate(zip(xy, values)):
        v, cell = map(int, point[:2])
        y, x = divmod(cell, 32)
        t = (float(val)-low)/(high-low) if high > low else 0.
        color = "#%02x%02x%02x" % tuple(np.rint(start+(end-start)*t).astype(int))
        mark = ' stroke="#cb1742" stroke-width="1.5"' if i in selected else ''
        parts.append(f'<rect x="{30+244*v+7*x}" y="{119+7*y}" width="7" height="7" '
                     f'fill="{color}"{mark}><title>{VIEWS[v]} / {cell} · {val:.7g}</title></rect>')
    parts.append('<defs><linearGradient id="s"><stop stop-color="#1e4575"/>'
                 '<stop offset="1" stop-color="#ffd058"/></linearGradient></defs>')
    fill = 'url(#s)' if high > low else '#1e4575'
    parts.append(f'<rect x="30" y="370" width="224" height="12" fill="{fill}"/>'
                 f'<text x="30" y="404">{low:.7g}</text>'
                 f'<text x="254" y="404" text-anchor="end">{high:.7g}</text>'
                 '<text x="274" y="383">帧内残差　灰色为无效格，红框对应复核表。残差不代表病害概率，不能跨帧比较颜色。</text></svg>')
    return "".join(parts)


def export_patch_review(*, source, index_sha256, scope, residuals, audit_sha256,
                        fruit_id, week, origin, out, top_k=12, evaluation_keys=frozenset(), mixed=None):
    """Use a verified W10 scope, separate A2 index and B2 audit pins and a new private folder.

    Only a development query is accepted. evaluation_keys may identify authorized
    metadata in a mixed source index. No held frame is opened. Caller checks QC rights.
    """
    source, residuals, out = map(Path, (source, residuals, out))
    require(type(top_k) is int and 1 <= top_k <= 5120 and valid_sha(index_sha256)
            and at_origin(scope, 10) == scope and isinstance(evaluation_keys, (set, frozenset))
            and evaluation_keys <= scope.held_candidates, "复核数量、许可或来源范围错误")
    query = at_origin(scope, origin)
    require(origin < 10 and origin-2 <= week_number(week) <= origin, "仅允许开发窗口内的三周")
    query.check(fruit_id, week)
    require(not out.exists() and out.absolute() == out.resolve() and not out.is_symlink()
            and all(not out.resolve().is_relative_to(p.resolve()) for p in (source, residuals)),
            "复核输出须在源和残差目录外新建")
    audit = parse_json(_checked(residuals / "audit.json", audit_sha256))
    synthetic = audit["synthetic"]
    window = f"week_{origin:02d}"
    require(type(synthetic) is bool and audit["index_sha256"] == index_sha256
            and type(audit["fold"]) is int and audit["fold"] == scope.fold
            and isinstance(audit["version"], str) and audit["version"].strip()
            and (audit["version"] == "b2-interface-only") == synthetic
            and type(audit["seed"]) is int and (synthetic or audit["seed"] == BANK_SEED)
            and valid_sha(audit["bank_sha256"].get(f"{window}/{fruit_id}")), "B2 审计记录与来源不符")
    files = parse_json(_checked(residuals / "index.json", audit["b2_sha256"]))
    if "development_filter" in audit:
        kept = retained_keys(scope, audit["development_filter"])
        require((fruit_id, week) in kept, "不能复核暂扣果")
    entries = _source(source, index_sha256, scope, synthetic, evaluation_keys,
                      inner_trees=audit.get("inner_trees", ()), mixed=mixed)
    if mixed is not None:
        require(audit.get("mixed_sha256") == _mixed_pin(mixed), "残差与逐帧配置登记不符")
    if "development_filter" in audit:
        check_withheld_source(entries, set(audit["development_filter"]["withheld_fruits"]))
    row = entries.get((fruit_id, week))
    require(row and row["role"] in ("train", "inner_train")
            and row.get("validation_allowed", False) is False, "只可复核拟合侧开发帧")
    name = window + "/" + row["path"]
    pin = files.get(name)
    raw = _checked(residuals / name, pin)
    _, xy = _read_verified(source, row, _frame_scope(scope, row, mixed))
    key = f"{week}__{fruit_id}"
    meta = dict(key=key, origin=window, fold=scope.fold, a2_sha256=row["sha256"])
    values = _aligned(raw, xy, meta, origin-2)
    selected = np.argsort(-values, kind="stable")[:top_k].tolist()
    notice = "合成示例 · 不可评分或交付" if synthetic else "组内局部复核 · 不可评分或发布"
    caption = f"B2　折 {scope.fold}　起点 {window}　{key}"
    svg = _map_svg(xy, values, set(selected), caption, notice)
    out.mkdir(mode=0o700, parents=True)
    with (out / "review.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["用途", "折", "起点", "果周", "排名", "视图编号", "视图", "格号", "行_0起", "列_0起",
                         "中心X", "中心Y", "残差", "A2帧SHA256", "B2帧SHA256", "复核人", "时间",
                         "可见现象", "判读依据"])
        for rank, i in enumerate(selected, 1):
            view, cell = map(int, xy[i, :2])
            writer.writerow([notice, scope.fold, window, key, rank, view, VIEWS[view], cell,
                             *divmod(cell, 32), *xy[i, 2:], values[i], row["sha256"], pin, "", "", "", ""])
    with (out / "heatmap.svg").open("x", encoding="utf8") as stream:
        stream.write(svg)
    return dict(synthetic=synthetic, valid=len(values), selected=len(selected),
                a2_sha256=row["sha256"], residual_sha256=pin, scoring_allowed=False)
