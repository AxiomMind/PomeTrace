"""Retrospective intake only. No simulation, prediction, fitting or row exports."""
import hashlib
import json
import re

import pandas as pd

from .data import FIELDS, ROOT, consecutive, panel_for, pilot_weather


def validate_panel(weather, frame):
    """Verify the private reader preserved every weather cell and row order."""
    if ("stage" in weather or list(frame.columns) != [*weather.columns, "stage"]
            or not frame.drop(columns="stage").equals(weather)):
        raise ValueError("天气面板被修改或混入其他字段")
    if (len(frame) != 280 or frame.fruit.nunique() != 20
            or frame.duplicated(["fruit", "week"]).any()
            or not frame.week.isin(range(1, 15)).all()
            or not pd.api.types.is_integer_dtype(frame.week)
            or not pd.api.types.is_integer_dtype(frame.tree)
            or frame.tree.nunique() != 10
            or any(not isinstance(f, str) or not re.fullmatch(r"(10|[1-9])_[1-9][0-9]*", f)
                   or int(f.split("_")[0]) != t for f, t in zip(frame.fruit, frame.tree))
            or not frame.groupby("tree").fruit.nunique().eq(2).all()
            or not frame.groupby("fruit").tree.nunique().eq(1).all()):
        raise ValueError("仅接收完整的首轮试标面板")
    if not all(type(v) is int and v in (0, 1, 2) for v in frame.stage.tolist()):
        raise ValueError("阶段必须为完整的三分类整数")
    pairs = consecutive(frame)
    if len(pairs) != 260:
        raise ValueError("相邻记录数量异常")
    return pairs


def check_manifest(meta, version):
    if not isinstance(meta, dict) or meta.get("version") != version:
        raise ValueError("交接版本不匹配")
    # Optional manifest declarations may not contradict the mandatory scope.
    if (meta.get("isolation_checked", True) is not True
            or meta.get("other_samples", "deny") != "deny"):
        raise ValueError("隔离声明与许可范围冲突")
    for key in ("model_selection_allowed", "tuning_allowed", "scoring_allowed"):
        if meta.get(key, False) is not False:
            raise ValueError("用途冲突")


def load_reviewed(version, digest):
    """Both expected values must come from the independent handoff."""
    if not isinstance(version, str) or not version.strip():
        raise ValueError("缺少独立版本号")
    if not isinstance(digest, str) or not re.fullmatch("[a-fA-F0-9]{64}", digest):
        raise ValueError("需要独立提供的 SHA-256")
    folder = ROOT / "local" / "c2-reviewed"
    for path in (folder.parent, folder, *(folder / n for n in
                                         ("manifest.json", "scope.json", "stages.json"))):
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise ValueError("拒绝重定向的交接路径")
    if not (folder / "manifest.json").is_file():
        raise ValueError("未收到独立审定包")
    raw = (folder / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest.lower():
        raise ValueError("清单摘要不匹配")
    check_manifest(json.loads(raw), version)
    # The group-only reader rechecks the pinned manifest, scope and file digests.
    from local.c2_interface.c2_reader import load_for_c2
    weather = pilot_weather()
    frame = load_for_c2(weather.copy(deep=True), folder, digest.lower())
    return frame, validate_panel(weather, frame)


def counts(frame, pairs):
    return {"rows": len(frame), "pairs": len(pairs),
            "matched_pairs": {f: len(panel_for(pairs, f)) for f in FIELDS}}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    try:
        result = counts(*load_reviewed(args.version, args.manifest_sha256))
    except (ImportError, OSError, ValueError, TypeError, KeyError, AttributeError):
        parser.error("交接校验未通过。请核对组内读取器、独立版本、摘要、许可范围和完整性。")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
