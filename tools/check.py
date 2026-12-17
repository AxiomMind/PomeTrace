"""离线验证数据协议、结果记录及已交的三个工作簿。只用 Python 标准库。"""
import argparse
import json
import re
from pathlib import Path
from collections import Counter
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from seed_issues import tickets, ROOT

def read(name):
    return [json.loads(line) for line in (ROOT/'protocol'/f'{name}.jsonl').read_text(encoding='utf8').splitlines()]

def key(row):
    return row['fruit_id'],row['week']

def validate_protocol():
    labels=read('labels_template')
    keys={key(r) for r in labels}
    assert len(labels)==len(keys)==2656 and Counter(r['owner'] for r in labels)==dict.fromkeys('ABCD',664)
    assert Counter(r['co_review'] for r in labels if r['co_review'])==dict.fromkeys('ABCD',70)
    for m in 'ABCD':
        assert len({r['fruit_id'] for r in labels if r['owner']==m})==54
    targets=read('targets_11_14')
    goal={key(r) for r in targets}
    ids={k for k,w in goal}
    assert len(ids)==17 and len(targets)==len(goal)==68
    assert goal=={(k,f'week_{i}') for k in ids for i in range(11,15)}
    assert ids.isdisjoint(k for k,w in keys)
    groups=json.loads((ROOT/'protocol/folds.json').read_text())
    assert sorted(sum(groups,[]))==list(range(1,11))
    for part,count,num in [('train_joint',1296,4032),('test_joint',183,708)]:
        windows=read(part)
        assert len(windows)==len({(r['fruit_id'],r['origin']) for r in windows})==count
        z=0
        for r in windows:
            k=r['fruit_id']
            assert r['tree']==int(k.split('_')[0]) and 1<=r['fold']<=5 and r['tree'] in groups[r['fold']-1]
            t=int(r['origin'][-2:])
            assert r['history']==[f'week_{i:02d}' for i in range(t-2,t+1)]
            assert all((k,w) in keys for w in r['history'])
            assert len(r['target_weeks'])==4 and any(r['target_weeks'])
            for h,w in enumerate(r['target_weeks'],1):
                if w is None:
                    continue
                assert w==f'week_{t+h:02d}' and (k,w) in keys
                assert (t+h<=10 if part=='train_joint' else t==10)
                z+=1
        assert z==num
    bad={key(r) for r in read('issues') if r['issue'].startswith('解码失败')}
    return keys,goal,bad

def workbook(path):
    with ZipFile(path) as z:
        def xml(p):
            if z.getinfo(p).file_size>16*1024*1024:
                raise ValueError('结果表 XML 超过检查上限')
            return ET.fromstring(z.read(p))
        ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
        def txt(el):
            return ''.join(t.text or '' for t in el.iter(ns+'t'))
        shared=[txt(x) for x in xml('xl/sharedStrings.xml')] if 'xl/sharedStrings.xml' in z.namelist() else []
        sheets=xml('xl/workbook.xml').find(ns+'sheets')
        assert sheets is not None and len(sheets)==1, '请仅保留一张提交表'
        rid=sheets[0].get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
        target=next(r.get('Target') for r in xml('xl/_rels/workbook.xml.rels') if r.get('Id')==rid)
        src=target.lstrip('/') if target.startswith('/') else 'xl/'+target
        out=[]
        for row in xml(src).iter(ns+'row'):
            vals=[]
            for c in row.iter(ns+'c'):
                assert c.find(ns+'f') is None,'请提交静态结果值'
                tag=c.get('t')
                v=txt(c) if tag=='inlineStr' else c.findtext(ns+'v','')
                if tag=='s':
                    v=shared[int(v)]
                if v:
                    assert re.sub('[0-9]+','',c.get('r'))==chr(65+len(vals)), '数据从 A 列起且不能为空'
                    vals.append(v)
            if vals:
                out.append(vals)
        return out

def validate_final(keys,goal,bad,strict):
    for i,cols in [(1,['周数','果实编号','果实阶段']),(3,['周数','果实编号','病害阶段']),(4,['周数','果实编号'])]:
        p=ROOT/'final'/f'result{i}.xlsx'
        if not p.exists() and not strict:
            continue
        assert p.is_file(),p
        rows=workbook(p)
        assert rows and rows[0]==cols, f'{p.name} 列错误，应为 {cols}'
        seen=set()
        for row in rows[1:]:
            assert len(row)==len(cols),row
            k=(row[1],row[0])
            assert k not in seen,k
            if i!=4:
                assert row[2] in ['健康期','初发期','发病期'],row
            seen.add(k)
        if i==3:
            assert seen==goal,'预测表的 68 个主键不匹配'
        elif i==1:
            assert keys<=seen<=keys|bad,'任务一存在未知或缺少的图像'
            if strict and seen!=keys|bad:
                assert (ROOT/'final/exceptions.md').is_file(),'未恢复的损坏图片需在 final/exceptions.md 说明'
        else:
            assert seen<=keys|bad,'任务四有未知图像'
        print(p.name,len(seen))
    if strict:
        assert (ROOT/'final/task2.md').is_file(),'任务二报告未交'

def check_results(ids,strict):
    for role in 'ABCD':
        for d in (ROOT/'results'/role).iterdir():
            if d.name=='.gitkeep':
                continue
            assert d.is_dir() and d.name in ids and d.name.startswith(role),d
            assert (d/'report.md').read_text(encoding='utf8').strip(),d
            record=json.loads((d/'run.json').read_text(encoding='utf8'))
            assert record['task']==d.name and re.fullmatch('[0-9a-f]{7,40}',record['commit']),d
            for name in ('command','environment','split','metrics','limitations'):
                assert record.get(name),f'{d.name} 缺少 {name}'
            assert isinstance(record['metrics'],dict) and isinstance(record['seed'],int)
    if strict:
        for code in ids:
            assert (ROOT/'results'/code[0]/code/'run.json').is_file(),code

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--final',action='store_true',help='要求所有任务与答题表已提交')
    args=p.parse_args()
    ids={t[0] for t in tickets()}
    assert len(ids)==12
    check_results(ids,args.final)
    if (ROOT/'protocol/labels_template.jsonl').exists() or args.final:
        validate_final(*validate_protocol(),args.final)
        print('OK: 12 issues, 2656 labels planned, 1296 training origins, 183 test origins, 68 targets.')
    else:
        print('OK: 12 issue specifications and submitted reports checked. No private dataset loaded.')
