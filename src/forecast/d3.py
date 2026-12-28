"""Frozen full-model refit and independently verified result3 export."""
import argparse
import json
import re
import platform

import numpy as np
import torch

from .d2 import BASE, ROOT, SEEDS, ALL, CORE, digest, score, save_probs, training_labels
from .d2_data import Windows, fixtures
from .d2_scope import approved_rows, unique
from .d2_a2 import verified
from .d2_train import train, predict, save_json
from .protocol import history_keys, load_protocol, read_rows, weather_index, weather_batches, week


def validate_plan(cfg):
    mode = cfg["mode"]
    if mode not in ("real", "smoke") or (mode == "smoke") != (cfg["version"] == "synthetic"):
        raise ValueError("Inconsistent experiment mode")
    if mode == "real" and (cfg["version"] == "b2-interface-only" or cfg["limit"]):
        raise ValueError("Refusing pilot data or partial real runs")
    suite = cfg.get("suite", "standard")
    if suite not in ("core", "standard"):
        raise ValueError("Unknown experiment suite")
    if (cfg["folds"] != list(range(1,6)) or any(type(f) is not int for f in cfg["folds"])
            or any(type(s) is not int for s in cfg["seeds"])
            or cfg["seeds"] not in (([17], list(SEEDS)) if suite == "core" else (list(SEEDS),))
            or sorted(cfg["variants"]) != sorted(CORE if suite == "core" else ALL)):
        raise ValueError("Require the complete D2 experiment")


def check_refit_cache(data, meta, rows, target):
    """D3 uses B2 joint frames only, independently of the D2 validation layout."""
    if (meta.get("refit_approved") is not True or meta.get("final_variant") != "full"
            or meta.get("refit_layout") != "joint_npz"):
        raise ValueError("Require approved full refit with refit_layout=joint_npz")
    base = data / "fold_0"
    if (base / "index.json").exists() or (base / "b2/index.json").exists():
        raise ValueError("A2 indices cannot be used as fold_0 joint frames")
    if not rows or not target or {r["fruit_id"] for r in rows} & {r["fruit_id"] for r in target}:
        raise ValueError("Missing or overlapping refit and prediction cohorts")
    expected = {}
    for cohort, role in ((rows, "train"), (target, "inference")):
        for row in cohort:
            for fid, w in history_keys(row):
                path = base / row["origin"] / f"{fid}__{w}.npz"
                name = path.relative_to(data).as_posix()
                if not path.is_file() or path.resolve() != path.absolute():
                    raise ValueError(f"Missing or redirected joint frame: {path.name}")
                if name in expected:
                    raise ValueError("Duplicate refit frame")
                expected[name] = role
    audit = data / "refit_audit.json"
    if not audit.is_file() or audit.resolve() != audit.absolute():
        raise ValueError("Missing or redirected refit audit")
    raw = verified(audit, meta.get("refit_audit_sha256"))
    frames = json.loads(raw, object_pairs_hook=unique).get("frames")
    if not isinstance(frames, dict) or frames.keys() != expected.keys():
        raise ValueError("Inconsistent refit audit coverage")
    pins = {}
    for name, role in expected.items():
        record = frames[name]
        if not isinstance(record, dict) or record.get("role") != role:
            raise ValueError("Incorrect refit frame role")
        pins[name] = record.get("sha256")
        verified(data / name, pins[name])
    return pins


def refit(run):
    folder = BASE/"runs"/run
    cfg = json.loads((folder/"config.json").read_bytes())
    validate_plan(cfg)
    score(run)
    groups, rows, _, keys = load_protocol()
    target = [dict(fruit_id=f,origin=week(10),history=[week(i) for i in (8,9,10)])
              for f in sorted({r["fruit_id"] for r in keys})]
    data = pins = None
    if cfg["mode"] == "real":
        data = BASE/"inputs"/cfg["version"]
        rows = approved_rows(data,rows,training=True)
        manifest = data / "manifest.json"
        raw = verified(manifest, cfg["hashes"][manifest.relative_to(ROOT).as_posix()])
        meta = json.loads(raw, object_pairs_hook=unique)
        pins = check_refit_cache(data, meta, rows, target)
        labels = training_labels(data)
    else:
        labels = fixtures(rows)
    wx, wy = weather_batches(rows,target,weather_index(read_rows(ROOT/"local/weather_all.jsonl")))
    lock = digest(folder/"config.json")
    out = folder/"refit"
    device = torch.device(cfg["device"])
    torch.set_num_threads(2)
    predictions, weights = [], {}
    for seed in cfg["seeds"]:
        path = out/str(seed)
        args = (0,seed,"full",data,cfg["version"])
        model = train(Windows(rows,wx,*args,labels=labels,frame_pins=pins),path,device,epochs=cfg["epochs"],
                      batch_size=cfg["batch"],lr=cfg["lr"],lock=lock,resume=True)
        weights[str(seed)] = digest(path/"last.pt")
        predictions.append(predict(model,Windows(target,wy,*args,frame_pins=pins),cfg["batch"],device)[0])
    save_probs(out/"forecast.npz",target,np.mean(predictions,axis=0))
    save_json(out/"receipt.json",dict(config=lock,mode=cfg["mode"],weights=weights,seeds=cfg["seeds"],
              forecast=digest(out/"forecast.npz"),python=platform.python_version(),
              torch=str(torch.__version__),cuda=torch.version.cuda,variant="full",windows=len(rows)))


def export(run, *, verify_only=False):
    folder = BASE/"runs"/run
    out = folder/"refit"
    cfg = json.loads((folder/"config.json").read_bytes())
    validate_plan(cfg)
    receipt = json.loads((out/"receipt.json").read_bytes())
    if (receipt["variant"] != "full" or receipt["mode"] != cfg["mode"] or receipt["config"] != digest(folder/"config.json")
            or digest(out/"forecast.npz") != receipt["forecast"]
            or receipt.get("seeds", list(SEEDS)) != cfg["seeds"]
            or receipt["weights"] != {str(s):digest(out/str(s)/"last.pt") for s in cfg["seeds"]}):
        raise ValueError("Changed run, forecast or weights")
    real = cfg["mode"] == "real"
    if real:
        score(run)
    _workbook(out, real, verify_only)


def _workbook(out, real, verify_only):
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font, PatternFill

    keys = load_protocol()[3]
    with np.load(out/"forecast.npz",allow_pickle=False) as z:
        ids, p = z["fruit_id"].tolist(),z["prob"]
        if (len(ids)!=17 or set(ids)!={k["fruit_id"] for k in keys}
                or z["origin"].tolist()!=[week(10)]*17 or p.shape!=(17,4,3)
                or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(-1),1)):
            raise ValueError("Invalid target predictions")
    stages = ["健康期","初发期","发病期"]
    rows = [("周数","果实编号","病害阶段")]
    for k in keys:
        i,j = ids.index(k["fruit_id"]),int(k["week"][-2:])-11
        rows.append((k["week"],k["fruit_id"],stages[p[i,j].argmax()]))
    dest = ROOT/"final/result3.xlsx" if real else out/"SIMULATED-result3.xlsx"
    title = "四周预测" if real else "模拟测试禁止提交"
    if verify_only:
        book = load_workbook(dest, read_only=True)
        try:
            if book.sheetnames != [title] or list(book.active.values) != rows or len(rows) != 69:
                raise ValueError("Delivered workbook differs from frozen predictions")
        finally:
            book.close()
        print("Verified", dest, 68, digest(dest))
        return
    book = Workbook()
    sheet = book.active
    sheet.title = title
    for row in rows:
        sheet.append(row)
    for cell in sheet[1]:
        cell.font = Font(bold=True,color="FFFFFF")
        cell.fill = PatternFill("solid",fgColor="14685F")
    for col in "ABC":
        sheet.column_dimensions[col].width = 18
    sheet.freeze_panes = "A2"
    dest.parent.mkdir(exist_ok=True)
    from io import BytesIO
    buf = BytesIO()
    book.save(buf)
    buf.seek(0)
    if list(load_workbook(buf).active.values) != rows:
        raise ValueError("Workbook round trip failed")
    with dest.open("xb") as f:
        f.write(buf.getvalue())
    print(dest,68,digest(dest))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action",choices=["refit","export","verify"])
    cli.add_argument("--run",required=True)
    a = cli.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+",a.run):
        cli.error("Invalid run")
    if a.action == "refit":
        refit(a.run)
    else:
        export(a.run, verify_only=a.action == "verify")
