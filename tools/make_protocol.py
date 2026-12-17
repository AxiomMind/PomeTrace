"""在本地生成分工、标注界面和预测窗口。只支持冻结的课程数据版本。"""
from pathlib import Path
import json,random,collections,itertools
root=Path(__file__).resolve().parents[1]
load=lambda path: [json.loads(x) for x in (root/path).read_text(encoding="utf8").splitlines()]
write=lambda path,rows: (root/path).write_text("".join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in rows),encoding="utf8")
img=load('local/attachment1_index.jsonl')
fail={r['path'] for r in img if not r['readable']}
assert len(img)==2659 and len(fail)==3, '请核对数据版本和图片可读性。新增或修复图像需另存协议版本。'
(root/'docs/assignments').mkdir(exist_ok=True,parents=True)
g=collections.defaultdict(dict)
for r in img:
 k=r['fruit_id'];i=int(r['week'][-2:]);assert i not in g[k];g[k][i]=r
 assert r['weather'] and r['weather']['image']==k+'.jpg'
 r['readable']=r['path'] not in fail
def valid(k):
 return {w for w,r in g[k].items() if r['readable']}
def val(k):return len(valid(k))
def num(k):return tuple(map(int,k.split('_')))
def w(i):return f"week_{i:02d}"
keys=sorted(g,key=num)
sample=random.Random(21)
pilot=[]
for tree in range(1,11):
 pilot.extend(sample.sample([k for k in g if val(k)==14 and num(k)[0]==tree],2))
assert all(val(k)==14 for k in pilot)
roles='ABCD'
broken=[k for k in keys if len(valid(k))<len(g[k])]
sets=[pilot[j::4]+broken[j:j+1] for j in range(4)]
rnd=random.Random(1217)
for k in sorted((k for k in keys if k not in pilot+broken),key=lambda k:(-val(k),rnd.random())):
 group=min((s for s in sets if len(s)<54),key=lambda s:(len(s),sum(map(val,s)),sum(num(x)[0]==num(k)[0] for x in s)))
 group.append(k)
cost=lambda:sum((sum(map(val,s))-664)**2 for s in sets)
for l in range(100):
 if not cost(): break
 best=(cost(),)
 for a,b in itertools.combinations(sets,2):
  n=sum(map(val,a))-sum(map(val,b))
  for k in a:
   if k in pilot+broken:continue
   for m in b:
    if m in pilot+broken:continue
    diff=val(k)-val(m)
    gain=2*diff*(n-diff)
    if gain>0 and cost()-gain<best[0]:best=(cost()-gain,a,b,k,m)
 if len(best)==1:break
 _,a,b,k,m=best;a.remove(k);b.remove(m);a.append(m);b.append(k)
print('cost',cost(),[sum(map(val,s)) for s in sets])
assert cost()==0 and set(sum(sets,[]))==set(keys)
owners={k:roles[j] for j,ss in enumerate(sets) for k in ss}
rev={k:roles[(roles.index(owners[k])+1)%4] for k in pilot}
print('roles',[(c,len(s),sum(len(g[k]) for k in s),sum(map(val,s)),[k for k in s if k in pilot],[k for k in rev if rev[k]==c]) for c,s in zip(roles,sets)])
for r in img:
 k=r['fruit_id'];r['owner']=owners[k];r['co_review']=rev.get(k)
write('protocol/targets_11_14.jsonl',load('local/targets_11_14.jsonl'))
missing=[{'fruit_id':k,'week':w(i),'owner':owners[k],'issue':'有气象记录但无图像'} for k in keys for i in range(1,max(g[k])+1) if i not in g[k]]
assert len(missing)==10
write('protocol/issues.jsonl',missing+[dict(fruit_id=r['fruit_id'],week=r['week'],owner=r['owner'],issue='解码失败，隔离复核' if not r['readable'] else '1200 像素，检查尺度',path=r['path']) for r in img if not r['readable'] or r['width']==1200])
write('protocol/labels_template.jsonl',[dict(fruit_id=r['fruit_id'],week=r['week'],owner=r['owner'],co_review=r['co_review'],stage=None,scratch=None,note='') for r in img if r['readable']])
tr=[];ev=[]
for k in keys:
 obs=valid(k)
 for h in range(1,5):
  for t in range(3,11):
   if not set(range(t-2,t+1))|{t+h}<=obs:continue
   if t+h>10 and t!=10:continue
   item=dict(fruit_id=k,tree=num(k)[0],origin=w(t),history=[w(i) for i in range(t-2,t+1)],horizon=h,target=w(t+h))
   (tr if t+h<=10 else ev).append(item)
for n,ls in [('train_windows',tr),('backtest_windows',ev)]:
 print(n,collections.Counter(r['horizon'] for r in ls))
 groups=json.loads((root/'protocol/folds.json').read_text(encoding='utf8'))
 by_key={}
 for item in ls:
  slot=(item['fruit_id'],item['origin'])
  if slot not in by_key:
   tree=item['tree']
   group=next(j for j,gp in enumerate(groups,1) if tree in gp)
   by_key[slot]=dict(fruit_id=item['fruit_id'],tree=tree,fold=group,origin=item['origin'],history=item['history'],target_weeks=[None]*4)
  by_key[slot]['target_weeks'][item['horizon']-1]=item['target']
 dest='train_joint' if n=='train_windows' else 'test_joint'
 write('protocol/'+dest+'.jsonl',by_key.values())
assert all(r['target']<='week_10' for r in tr)
assert all(max(r['history'])=='week_10' and r['target']>'week_10' for r in ev)
print('checks',len(fail),len(img),len(g))
jobs=['视觉分期','划痕识别','气象关联','融合预测']
bundle={'groups':{},'data':{},'jobs':dict(zip(roles,jobs))}
for c,s,job in zip(roles,sets,jobs):
 ids=sorted(s,key=num)
 out=[f'# {c} 组员｜{job}', '', '先完成下列双人试标。每颗果实只设一个主标人，另一人独立复标，统一判据后再展开。','',
 '主标试样  '+ '、'.join(k for k in ids if k in pilot),'',
 '独立复标  '+ '、'.join(k for k in pilot if rev[k]==c),'',
 '下表为本人主责。每周先判断可见病害阶段，再单独记录浅层划痕。通过“标注台.html”按编号读图和记录。','',
 '| 果实编号 | 可读张数 | 需要注意 |','|---|---:|---|']
 for k in ids:
  msg=[]
  if k in pilot:msg.append('试标，同 '+rev[k]+' 核对')
  if max(g[k])<14:msg.append(f'截至第 {max(g[k])} 周')
  if set(g[k])-valid(k):msg.append('第 9 周解码失败')
  if any(r['width']==1200 for r in g[k].values()):msg.append('有低分辨率照片')
  for i in range(1,max(g[k])+1):
   if i not in g[k]:msg.append(f'缺第 {i} 周')
  out.append(f"| {k} | {val(k)} | {'，'.join(msg) or '完整'} |")
 (root/f"docs/assignments/{c}.md").write_text('\n'.join(out)+'\n',encoding='utf8')
 bundle['groups'][c]={'primary':ids,'review':[k for k in pilot if rev[k]==c],'pilot':[k for k in ids if k in pilot]}
for k in keys:
 bundle['data'][k]=[None if i not in g[k] else g[k][i]['path'] if g[k][i]['readable'] else 'bad' for i in range(1,15)]
template=(root/'tools/label.template.html').read_text(encoding='utf8')
payload=json.dumps(bundle,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
(root/'tools/标注台.html').write_text(template.replace('__BUNDLE__',payload),encoding='utf8')
