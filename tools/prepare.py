"""在仓库目录运行 python tools/prepare.py。只读原件，生成 JSON Lines 索引，不作病害诊断。"""
from pathlib import Path
import argparse
import json
from datetime import datetime, timedelta
import re
from openpyxl import load_workbook
from PIL import Image

FIELDS = "image date time temp dewpt rh precip_rate solar_rad ghi dhi dni pres wind_spd weather_desc vis".split()


def fruit(name):
    match = re.fullmatch(r"(\d+)_(\d+)", str(name).strip())
    if not match:
        raise ValueError(f"果实编号格式不符，请核查 {name}")
    return "_".join(str(int(v)) for v in match.groups())


def week(n):
    return f"week_{int(n):02d}"


def images(folder, prediction):
    lookup = {}
    if not folder.is_dir():
        return lookup
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if prediction:
            fid = fruit(p.parent.name)
            match = re.fullmatch(r"week_(\d+)", p.stem, re.I)
        else:
            fid = fruit(p.stem)
            match = re.search(r"week_(\d+)", p.relative_to(folder).as_posix(), re.I)
        if not match:
            raise ValueError(f"无法解析周次 {p}")
        key = (week(match.group(1)), fid)
        if key in lookup:
            raise ValueError(f"图片主键重复 {key}")
        record = dict(week=key[0], fruit_id=fid, path=p.relative_to(folder.parent).as_posix(),
                      width=None, height=None, exif=None, image_status="decoded")
        try:
            with Image.open(p) as im:
                original = im.size
                ts = im.getexif().get_ifd(34665).get(36867)
                im.draft("RGB",(256,256))
                im.load()
                record.update(width=original[0], height=original[1], exif=ts)
        except (OSError, ValueError) as exc:
            record.update(image_status=type(exc).__name__)
        record["readable"] = record["image_status"] == "decoded"
        lookup[key] = record
    return lookup


def read_weather(folder):
    lookup = {}
    for path in sorted(folder.glob("week_*.xlsx")):
        m = re.fullmatch(r"week_(\d+)_\((\d{2}_\d{2}_\d{4})\)",path.stem)
        if not m:
            raise ValueError(f"无法解析工作簿日期 {path.name}")
        w = week(m.group(1))
        date = datetime.strptime(m.group(2), "%d_%m_%Y")
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            for sh in book:
                rows = iter(sh.values)
                headers = [str(v).strip() if v is not None else "" for v in next(rows)]
                missing = sorted(set(FIELDS)-set(headers))
                if set(['image','time','date']) & set(missing):
                    raise ValueError(f"缺少关键列 {path.name} {sh.title}")
                for n, cells in enumerate(rows, 2):
                    if not any(v is not None for v in cells):
                        continue
                    data = {k:v for k,v in zip(headers,cells) if k}
                    fid = fruit(Path(str(data["image"])).stem)
                    key = (w, fid)
                    if key in lookup:
                        raise ValueError(f"气象记录重复 {key}")
                    if int(sh.title) != int(fid.split('_')[0]):
                        raise ValueError(f"树号不一致 {path} {sh.title} {n}")
                    flags = ["missing_column_"+name for name in missing]
                    raw = data["date"]
                    if isinstance(raw,timedelta):
                        flags.append("duration_in_date")
                    elif str(raw) != date.strftime("%Y:%m:%d"):
                        flags.append("check_date")
                    r = dict(week=w,fruit_id=fid,workbook=path.name,sheet=sh.title,row=n,
                             date=date.date().isoformat(),date_raw=str(raw),flags=flags)
                    r.update({k:data.get(k) for k in FIELDS if k != "date"})
                    lookup[key] = r
        finally:
            book.close()
    if not lookup:
        raise FileNotFoundError("请检查项目根目录下的附件2")
    return lookup


def merge(index, weather, test_ids):
    result = []
    for k,r in sorted(index.items()):
        obs = weather.get(k)
        check_time = None
        if obs and r['exif']:
            check_time = r['exif'] == obs['date'].replace('-',':')+' '+str(obs['time'])
        result.append(dict(**r, weather=obs, exif_matches=check_time, in_target_set=k[1] in test_ids))
    return result


def write(path,items):
    with path.open("w",encoding="utf-8") as f:
        for r in items:
            f.write(json.dumps(r, ensure_ascii=False, default=str)+"\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2]/"data", help="包含附件2和附件3的项目根目录")
    cli.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"local", help="新建的输出文件夹")
    args = cli.parse_args()
    base = args.root.resolve()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError("输出目录已存在。请用 --out 另选新目录，以免覆盖已有文件。")
    wx = read_weather(base/"附件2")
    test = images(base/"附件3",True)
    targets = {k[1] for k in test}
    if not targets or set(test) != {(week(i),fid) for fid in targets for i in range(1,11)}:
        raise ValueError("附件3应恰好覆盖第1至10周，请核对")
    train = images(base/"附件1",False)
    observed = merge(test,wx,targets)
    training = merge(train,wx,targets)
    todo = [dict(week=week(i),fruit_id=fid) for i in range(11,15)
            for fid in sorted(targets,key=lambda s:tuple(map(int,s.split('_'))))]
    summary = dict(
        weather_count=len(wx),weather_fruits=len({k[1] for k in wx}),
        weather_by_week={w:sum(k[0]==w for k in wx) for w in sorted({k[0] for k in wx})},
        duration_dates=sum("duration_in_date" in r["flags"] for r in wx.values()),
        missing_rh=sum(r['rh'] is None for r in wx.values()),
        target_fruits=len(targets),target_images=len(test),
        linked_target_images=sum(r['weather'] is not None for r in observed),
        matching_timestamps=sum(r['exif_matches'] is True for r in observed),
        prediction_keys=len(todo),
        attachment1_images=len(train) if train else None,
        attachment1_fruits=len({k[1] for k in train}) if train else None,
        attachment1_bad_images=[r['path'] for r in training if r['image_status']!='decoded'],
        attachment1_timestamp_conflicts=sum(r['exif_matches'] is False for r in training),
        attachment1_timestamp_matches=sum(r['exif_matches'] is True for r in training),
        attachment1_unlinked=sum(r['weather'] is None for r in training) if train else None,
        overlap_with_target=sorted({k[1] for k in train} & targets) if train else None)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"weather_all.jsonl",wx.values())
    write(out/"history_01_10.jsonl",observed)
    write(out/"targets_11_14.jsonl",todo)
    if train:
        write(out/"attachment1_index.jsonl",training)
    report=json.dumps(summary,ensure_ascii=False,indent=2)
    (out/"check.json").write_text(report+"\n",encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
