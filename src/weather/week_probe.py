"""用其他树同一采集期的天气检索拍摄周。只诊断周次信息，不做病害预测。"""
from pathlib import Path
from collections import Counter
import numpy as np
import json

BASE = Path(__file__).resolve().parent
source = BASE.parents[1] / "local/attachment1_index.jsonl"

def evaluate(rows, fields, unique=False):
    examples = [(int(r["fruit_id"].split("_")[0]), int(r["week"][-2:]),
                 tuple(r["weather"][f] for f in fields)) for r in rows]
    if unique:
        examples = sorted(set(examples))
    trees = np.array([e[0] for e in examples])
    weeks = np.array([e[1] for e in examples])
    values = np.asarray([e[2] for e in examples],dtype=float)
    assert np.isfinite(values).all()
    folds = []
    # 分组只看测试气象向量是否出现在训练树，不能把真实拍摄周加入匹配键。
    exact_n = exact_correct = 0
    # 行为实际周，列为检索周。只保留聚合计数，便于检查跨周误差。
    confusion = np.zeros((10, 10), dtype=int)
    for tree in sorted(set(trees.tolist())):
        test = (trees == tree)
        train = ~test
        # 同一周的相同天气组合只保留一份参考，避免频数决定距离。
        v = np.unique(np.column_stack([weeks[train],values[train]]),axis=0)
        y = v[:,0].astype(int)
        ref = v[:,1:]
        seen = (values[test, None, :] == ref[None, :, :]).all(axis=2).any(axis=1)
        scale = ref.std(axis=0)
        scale[scale==0]=1
        dist = (((values[test,None,:]-ref[None,:,:])/scale)**2).sum(-1)
        pred = y[dist.argmin(axis=1)]
        np.add.at(confusion, (weeks[test] - 1, pred - 1), 1)
        n = int(test.sum())
        right = pred == weeks[test]
        hits = int(right.sum())
        exact_n += int(seen.sum())
        exact_correct += int((seen & right).sum())
        top = Counter(weeks[train]).most_common(1)[0][0]
        folds.append(dict(held_tree=tree,n=n,correct=hits,baseline_correct=int((weeks[test]==top).sum())))
    n = sum(x['n'] for x in folds)
    hits = sum(x['correct'] for x in folds)
    overlap = {}
    for group, count, correct in [
        ("exact", exact_n, exact_correct),
        ("non_exact", n - exact_n, hits - exact_correct),
    ]:
        overlap[group] = dict(n=count, correct=correct, share=count/n,
                              accuracy=correct/count if count else None)
    return dict(fields=fields,deduplicated_by_tree_week_weather=unique,n=n,correct=hits,accuracy=hits/n,
                baseline_accuracy=sum(x['baseline_correct'] for x in folds)/n,folds=folds,
                confusion=confusion.tolist(), training_vector_overlap=overlap)

def main():
    rows=[json.loads(l) for l in source.read_text(encoding='utf-8').splitlines()]
    rows=[r for r in rows if r['readable'] and r['week']<='week_10' and not r["in_target_set"]]
    f=['temp','rh','precip_rate','solar_rad']
    results=[evaluate(rows,fields,dedup) for fields in (f,['temp','rh']) for dedup in (False,True)]
    for r in results:
        print(r['fields'],r['deduplicated_by_tree_week_weather'],r['correct'],r['n'],f"{r['accuracy']:.2%}",f"{r['baseline_accuracy']:.2%}")
        for name, group in r["training_vector_overlap"].items():
            print(" ", name, group["correct"], "/", group["n"])
    out=dict(scope='附件1可读图，第1到10周。用天气检索周次，未使用病害标签。',results=results)
    (BASE.parents[1]/'local/week_probe.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
