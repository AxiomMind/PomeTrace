"""Paired tree-cluster inference from frozen out-of-fold probabilities."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.forecast.d2 import BASE, CORE, score, save_json, scoring_labels, training_labels
from src.forecast.d3 import validate_plan
from src.forecast.protocol import load_protocol, target_matrix
from src.forecast.d2_data import fixtures
from src.forecast.d2_scope import approved_rows
from src.forecast.evaluation import score_horizons


def macro(cm):
    support = cm.sum(-1)
    denom = support + cm.sum(-2)
    f = 2*np.diagonal(cm,axis1=-2,axis2=-1)/np.maximum(denom,1)
    return np.where((support>0).all(-1),f.mean(-1),np.nan)


def paired(y, probs, trees, draws=5000):
    # One draw samples whole trees, sharing the draw across models and horizons.
    unique = np.unique(trees)
    if len(unique)<2:
        raise ValueError("Need multiple independent trees")
    weights = np.random.default_rng(17).multinomial(len(unique),np.ones(len(unique))/len(unique),draws)
    stats = {}
    for v,p in probs.items():
        cm = np.array([[h["confusion"] for h in score_horizons(y[trees==t],p[trees==t])]
                       for t in unique])
        stats[v] = (macro(cm.sum(0)),macro((weights@cm.reshape(len(unique),-1)).reshape(-1,4,3,3)))
    records = []
    pairs = [('weather','calendar'),('weather','weather_shuffle'),('full','defects'),
             ('history','last'),('full','weather')]
    if set(probs) == set(CORE):
        pairs = [('full','defects'),('defects','history'),('history','persistence')]
    for a,b in pairs:
        diff = stats[a][0]-stats[b][0]
        sims = stats[a][1]-stats[b][1]
        for h,d in enumerate(diff):
            valid = sims[:,h][np.isfinite(sims[:,h])]
            lo,hi = np.quantile(valid,[.025,.975]) if len(valid) and np.isfinite(d) else (None,None)
            records.append([a,b,h+1,float(d) if np.isfinite(d) else None,lo,hi,len(valid),draws])
    return records


def analyze(run):
    import os
    os.environ.setdefault("MPLCONFIGDIR",str(BASE/"mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    folder = BASE/"runs"/run
    cfg = json.loads((folder/"config.json").read_bytes())
    validate_plan(cfg)
    score(run)
    _,tr,rows,_=load_protocol()
    smoke = cfg["mode"]=="smoke"
    if smoke:
        truth = fixtures(rows,scoring=True)[0]
        stages = fixtures(tr)[0]
    else:
        data = BASE/"inputs"/cfg["version"]
        rows = approved_rows(data,rows,training=False)
        truth, _ = scoring_labels(data, folder, rows)
        stages = training_labels(data)[0]
    batches = [[r for r in rows if r["fold"]==f][:cfg["limit"] or None] for f in cfg["folds"]]
    rows = sum(batches,[])
    trees = np.array([r["tree"] for r in rows])
    y = target_matrix(rows,truth)
    healthy = np.array([stages.get((r["fruit_id"],"week_10"))==0 for r in rows])
    def read(f,s,v):
        with np.load(folder/f"fold{f}/seed{s}/{v}.npz",allow_pickle=False) as z:
            return z["prob"].astype(float)
    probs = {v:np.concatenate([np.mean([read(f,s,v) for s in cfg["seeds"]],axis=0)
                                for f in cfg["folds"]]) for v in cfg["variants"]}
    scores = {v:score_horizons(y,p) for v,p in probs.items()}
    incident = []
    for h in range(4):
        known = healthy & (y[:,h]>=0)
        actual = y[known,h]>0
        guess = probs['full'][known,h].argmax(-1)>0
        incident.append(dict(horizon=h+1,n=int(known.sum()),cases=int(actual.sum()),
            detected=int((actual & guess).sum()),false_positive=int((~actual & guess).sum()),
            recall=float(guess[actual].mean()) if actual.any() else None))
    save_json(folder/'ensemble.json',dict(mode=cfg['mode'],seeds=cfg['seeds'],n_trees=len(set(trees)),scores=scores,
              healthy_at_origin=score_horizons(y[healthy],probs['full'][healthy]),incident=incident))
    records = paired(y,probs,trees)
    with (folder/'paired.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        writer = csv.writer(fp)
        writer.writerow(['mode','model','reference','horizon','delta_macro_f1','lo95','hi95','valid','draws'])
        writer.writerows([[cfg['mode'],*r] for r in records])
    cn = Path('C:/Windows/Fonts/msyh.ttc')
    if cn.exists():
        font_manager.fontManager.addfont(str(cn))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(cn)).get_name()
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
                         'axes.unicode_minus':False,'axes.titlepad':10})
    fig = plt.figure(figsize=(16,12))
    top = fig.add_gridspec(1,4,top=.89,bottom=.71,left=.06,right=.98,wspace=.45)
    mid = fig.add_gridspec(1,2,top=.61,bottom=.37,left=.07,right=.97,wspace=.50)
    bot = fig.add_gridspec(1,1,top=.21,bottom=.075,left=.07,right=.99)
    fig.text(.5,.935,'阶段编码    0 健康期     1 初发期     2 发病期',ha='center')
    label = '留出树回测 · 单种子 17' if len(cfg['seeds']) == 1 else '留出树回测 · 三种子概率均值'
    fig.suptitle(('模拟数据 · 仅验证流程，禁止作为研究结论' if smoke else label)+
                 '     |     D2    四周预测',fontsize=19,color='#84351d' if smoke else '#164e52')
    for h,item in enumerate(scores['full']):
        ax=fig.add_subplot(top[0,h])
        cm=np.array(item['confusion'])
        ax.imshow(cm,cmap='GnBu',vmin=0,vmax=max(1,max(max(map(max,x['confusion'])) for x in scores['full'])))
        for i,j in np.ndindex(3,3):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>40 else '#112731',fontsize=13)
        ax.set(xticks=range(3),yticks=range(3),xlabel='预测阶段',ylabel='真实阶段',
               title=f'第 {11+h} 周    n = {item["n"]}')
    ax=fig.add_subplot(mid[0,0])
    for v in cfg["variants"]:
        ax.plot(range(11,15),[r['macro_f1'] for r in scores[v]],'o-',label=v,lw=2 if v=='full' else 1)
    ax.set(xticks=range(11,15),title='对照实验 · Macro-F1',xlabel='预测周')
    ax.legend(fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.13),ncol=5)
    ax=fig.add_subplot(mid[0,1])
    ax.axvline(0,color='#8ba3aa',ls='--')
    for i,r in enumerate(records[:12]):
        _,_,h,d,lo,hi,*_=r
        if lo is not None:
            ax.plot([lo,hi],[i,i],color='#498886')
            ax.scatter(d,i,color='#143d4e')
    ax.set(yticks=range(12),yticklabels=[f'{a} − {b}   +{h}' for a,b,h,*_ in records[:12]],
           title='模型对照 · 按树配对的 95% 区间',xlabel='Macro-F1 差值')
    ax.invert_yaxis()
    ax=fig.add_subplot(bot[0,0])
    order=np.argsort(probs['full'][:,:,1:].sum((1,2)))
    im=ax.imshow(probs['full'][order,:,1:].sum(-1).T,aspect='auto',cmap='YlGnBu',vmin=0,vmax=1)
    ax.set(yticks=range(4),yticklabels=range(11,15),ylabel='预测周',
           xlabel='果实序号（按四周平均概率排序）',title='完整模型 · 初发期与发病期概率之和')
    fig.colorbar(im,ax=ax,shrink=.9)
    fig.savefig(folder/'dashboard.png',dpi=155)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument('--run',required=True)
    a=cli.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',a.run):
        cli.error('Invalid run')
    analyze(a.run)
