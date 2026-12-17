"""python merge.py A.json B.json C.json D.json --out review_01
单人进度也能核对。每个成员只传最新的完整导出，不覆盖原记录。"""
from pathlib import Path
from collections import Counter
import json
import argparse

def read(path):
    return Path(path).read_text(encoding='utf-8-sig')

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files",type=Path,nargs="+")
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    key=lambda r:(r["fruit_id"],r["week"])
    plans=[json.loads(s) for s in read(Path(__file__).resolve().parents[1]/"protocol/labels_template.jsonl").splitlines()]
    lookup={key(r):r for r in plans}
    entries={}
    members=set()
    for f in args.files:
        data=json.loads(read(f))
        m=data["member"]
        if m not in ("A","B","C","D") or m in members:
            raise ValueError(f"成员重复或无效 {m}，每位成员只传最新完整导出")
        members.add(m)
        for r in data["rows"]:
            k=key(r)
            plan=lookup[k]
            expected="主标" if plan["owner"]==m else "复标" if plan["co_review"]==m else None
            if not expected or expected!=r.get('role') or (m,k) in entries:
                raise ValueError(f"分工、编号或重复项错误 {m} {k}")
            if r.get("stage") not in (None,"健康期","初发期","发病期","待复核") or r.get("scratch") not in (None,"无","有","待复核"):
                raise ValueError(f"标签值无效 {m} {k}")
            entries[m,k]=r
    all_rows=[]
    for r in plans:
        k=key(r)
        a=entries.get((r['owner'],k),{})
        b=entries.get((r['co_review'],k),{})
        pair=[a,b] if r["co_review"] else [a]
        state='已填'
        if not all(t.get(z) for t in pair for z in ('stage','scratch')):
            state='缺标'
        elif any(t[z]=="待复核" for t in pair for z in ('stage','scratch')):
            state='待复核'
        elif len(pair)==2 and any(a[z]!=b[z] for z in ('stage','scratch')):
            state='分歧'
        elif len(pair)==2:
            state='双人一致'
        all_rows.append(dict(fruit_id=k[0],week=k[1],owner=r["owner"],co_review=r["co_review"],
                             primary=a,secondary=b,status=state))
    args.out.mkdir(parents=True,exist_ok=False)
    subsets={'all':all_rows,'pilot':[r for r in all_rows if r['co_review']],
             'review':[r for r in all_rows if r['status'] in ('待复核','分歧')],
             'missing':[r for r in all_rows if r['status']=='缺标']}
    for name,records in subsets.items():
        (args.out/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf8')
        print(name,len(records),dict(Counter(r['status'] for r in records)))
    print('仅列出核查状态。分歧及疑难项需回看原图，不能直接当作最终标签。')
if __name__=="__main__":
    main()
