"""Future reconciliation of an authorized result1.xlsx with the approved pilot or extension scope."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import unicodedata
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from ..history import fruit_id, week_number
from .reviewed import ROOT, load_reviewed
from .stability import write

STAGES = ("健康期","初发期","发病期")


def agreement(cm, keys):
    """Summarize only the matched subset. An empty intersection is not 0% agreement."""
    n = int(cm.sum())
    exact = int(cm.trace())
    expected = np.outer(cm.sum(1),cm.sum(0))/n if n else np.zeros_like(cm)

    def kappa(w):
        denom = (w*expected).sum()
        return float(1-(cm*w).sum()/denom) if denom>0 else None

    return dict(approved=len(keys),matched=n,missing=len(keys)-n,
                confusion_reviewed_by_final=cm.tolist(),agreement=exact/n if n else None,
                exact=exact,different=n-exact,kappa=kappa(1-np.eye(3)),
                linear_kappa=kappa(np.abs(np.subtract.outer(range(3),range(3)))),
                all_confirmed=bool(n and len(keys)==exact),
                trees=len({f.split("_")[0] for f,_ in keys}),fruits=len({f for f,_ in keys}),
                pairs=sum((f,t-1) in keys for f,t in keys))


def table2(path, result, *, extension):
    if extension and result["through_week_10"]["approved"]!=result["approved"]:
        raise ValueError("Expansion is restricted to the first ten weeks")
    groups = ([("扩展前十周",result)] if extension else
              [("首轮全期",result),("首轮前十周",result["through_week_10"])])
    fields = ("trees","fruits","approved","pairs","matched","missing","different",
              "exact","agreement","linear_kappa","all_confirmed")
    with path.open("w",encoding="utf-8-sig",newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["mode","period",*fields])
        for label,r in groups:
            writer.writerow(["DRAFT",label,*(r[k] for k in fields)])


def reconcile(frame, raw, digest):
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("Wrong final workbook digest")
    if frame.empty or frame.duplicated(["fruit","week"]).any() or not frame.stage.isin([0,1,2]).all():
        raise ValueError("Invalid reference panel")
    ref = {(r.fruit,int(r.week)):int(r.stage) for r in frame.itertuples()}
    with ZipFile(BytesIO(raw)) as z:
        if sum(i.file_size for i in z.infolist())>32*1024**2 or any(
                "vbaProject" in i.filename or "externalLinks" in i.filename for i in z.infolist()):
            raise ValueError("Expected a static workbook")
    wb = load_workbook(BytesIO(raw),read_only=True,data_only=False,keep_links=False)
    cm = np.zeros((3,3),dtype=int)
    first = np.zeros_like(cm)
    seen,matched = set(),set()
    discrepancies = []
    try:
        if (len(wb.sheetnames)!=1 or not wb.worksheets or wb.active is None
                or wb.active.sheet_state!="visible"):
            raise ValueError("One visible worksheet required")
        sheet = wb.active
        title = "".join(unicodedata.normalize("NFKC",sheet.title).casefold().split())
        if any(x in title for x in ("模拟","禁止交付","禁止提交","mock","smoke","synthetic","simulat")):
            raise ValueError("Cannot reconcile a simulated A workbook")
        sheet.reset_dimensions()
        source = sheet.iter_rows()
        if [c.value for c in next(source,())]!=["周数","果实编号","果实阶段"]:
            raise ValueError("Wrong A result header")
        for row in source:
            if len(row)!=3 or any(c.data_type=="f" for c in row):
                raise ValueError("Unexpected columns or formula")
            k = fruit_id(row[1].value),week_number(row[0].value)
            if k in seen:
                raise ValueError("Repeated fruit-week")
            seen.add(k)
            if k not in ref:
                continue
            matched.add(k)
            if row[2].value not in STAGES:
                raise ValueError("Unknown A stage")
            a,b = ref[k],STAGES.index(row[2].value)
            cm[a,b]+=1
            if k[1]<=10:
                first[a,b]+=1
            if a!=b:
                discrepancies.append(dict(fruit_id=k[0],week=f"week_{k[1]:02d}",reviewed=a,final=b))
    finally:
        wb.close()
    n = int(cm.sum())
    if not n:
        raise ValueError("No overlapping authorized key")
    missing = sorted(set(ref)-matched)
    result = dict(agreement(cm,ref),excluded=len(seen)-n,
                  through_week_10=agreement(first,{k for k in ref if k[1]<=10}))
    return result,dict(differences=discrepancies,missing=missing)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--version",required=True)
    cli.add_argument("--manifest-sha256",required=True)
    cli.add_argument("--final-sha256",required=True)
    cli.add_argument("--workbook",type=Path,required=True)
    cli.add_argument("--extension",action="store_true",help="use the separately reviewed ten-week C scope")
    args = cli.parse_args()
    if args.extension:
        from .extension import load_extension
        panel = load_extension(args.version,args.manifest_sha256)
    else:
        panel,_ = load_reviewed(args.version,args.manifest_sha256)
    status,diff = reconcile(panel,args.workbook.read_bytes(),args.final_sha256)
    scope = "extension" if args.extension else "pilot"
    out = ROOT/"local/c2_overlap"/args.final_sha256[:16]/(scope+"-"+args.manifest_sha256[:16].lower())
    if out.resolve()!=out.absolute():
        raise ValueError("Redirected reconciliation output")
    out.mkdir(parents=True,exist_ok=True)
    write(out/"summary.json",dict(status,version=args.version,reference=args.manifest_sha256,
                                  workbook=args.final_sha256))
    write(out/"private_differences.json",diff)
    table2(out/"DRAFT-table2.csv",status,extension=args.extension)
    if not status["all_confirmed"]:
        raise SystemExit("Unresolved missing or conflicting keys. Preserve original stages.")
