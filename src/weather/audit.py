"""从 prepare.py 和 make_protocol.py 的产物核对 C1。只在 local 下写汇总。"""
from collections import Counter, defaultdict
import json

import numpy as np

from .history import FIELDS, ROOT, WeatherHistory, week_number


def read(path):
    return [json.loads(s) for s in (ROOT / path).read_text(encoding="utf-8").splitlines()]


def index(rows):
    records = {(r["fruit_id"], r["week"]): r for r in rows}
    if len(records) != len(rows):
        raise ValueError("重复的果实周主键")
    return records


def gaps(keys):
    ends = defaultdict(int)
    for fruit, week in keys:
        ends[fruit] = max(ends[fruit], week_number(week))
    return {(fruit, f"week_{w:02d}") for fruit, end in ends.items()
            for w in range(1, end + 1)} - set(keys)


def audit():
    weather = index(read("local/weather_all.jsonl"))
    photos = index(read("local/attachment1_index.jsonl"))
    history = index(read("local/history_01_10.jsonl"))
    targets = set(index(read("protocol/targets_11_14.jsonl")))
    if {k[0] for k in photos} & {k[0] for k in history}:
        raise ValueError("训练果实与待预测果实重叠")
    links = photos | history
    for key, row in links.items():
        if (key not in weather or weather[key] != row["weather"]
                or weather[key]["image"] != key[0] + ".jpg"):
            raise ValueError("气象信息或图片编号不匹配")
        if row["readable"] and row["exif_matches"] is not True:
            raise ValueError("可读照片拍摄时间未通过核对")
    holes = gaps(photos)
    if set(weather) - set(links) != holes | targets or holes & targets:
        raise ValueError("存在无法解释的单侧记录，或缺少预期的气象键")
    bad = [w for (_, w), r in photos.items() if not r["readable"]]
    dates = Counter()
    columns = Counter()
    missing = Counter()
    for key, row in weather.items():
        if "duration_in_date" in row["flags"]:
            dates[row["week"]] += 1
        for flag in row["flags"]:
            if flag.startswith("missing_column_"):
                name = flag.removeprefix("missing_column_")
                columns[f"{row['week']}/{row['sheet']}/{name}"] += 1
        for field in FIELDS:
            if row[field] is None:
                missing[(field, "photo" if key in links else "target" if key in targets else "gap")] += 1
    return dict(
        weather=len(weather), workbooks=len({r["workbook"] for r in weather.values()}),
        sheets=len({(r["workbook"], r["sheet"]) for r in weather.values()}),
        weekly_rows=dict(sorted(Counter(w for _, w in weather).items())),
        fruits=len({k for k, _ in weather}), duplicate_keys=0,
        matched_files=len(links), timestamp_matches=sum(r["readable"] for r in links.values()),
        source_photos=len(photos), target_history=len(history), future_excluded=len(targets),
        weather_gaps=len(gaps(weather)), photo_gaps=dict(Counter(w for _, w in sorted(holes))),
        unreadable=dict(Counter(bad)), duration_dates=dict(dates), missing_column=dict(columns),
        missing_cells={f"{name}/{group}": n for (name, group), n in missing.items()},
    )


def check_windows():
    train, test = (read(f"protocol/{part}_joint.jsonl") for part in ("train", "test"))
    data = WeatherHistory()
    folds = []
    for fold in range(1, 6):
        scale = data.fit(train, held_fold=fold)
        a = [r for r in train if r["fold"] != fold]
        b = [r for r in test if r["fold"] == fold]
        for part in (a, b):
            x, missing = data.batch(part, scale=scale, held_fold=fold)
            if x.shape != (len(part), 3, 4) or not np.isfinite(x).all() or missing.any():
                raise ValueError("冻结版三周窗口出现异常")
        folds.append(dict(fold=fold, train=len(a), test=len(b), scale_keys=scale.n_keys))
    ids = sorted({r["fruit_id"] for r in read("local/history_01_10.jsonl")})
    windows = [dict(fruit_id=k, origin="week_10", history=["week_08", "week_09", "week_10"])
               for k in ids]
    x, missing = data.batch(windows)
    if x.shape != (17, 3, 4) or missing.any():
        raise ValueError("附件 3 历史窗口不完整")
    return dict(folds=folds, target_shape=list(x.shape), missing=0)


if __name__ == "__main__":
    result = dict(quality=audit(), loader=check_windows())
    output = json.dumps(result, ensure_ascii=False, indent=2)
    (ROOT / "local/c1_audit.json").write_text(output + "\n", encoding="utf-8")
    print(output)
