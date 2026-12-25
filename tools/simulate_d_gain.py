"""Offline synthetic test of the D2 five-fold contract. Never opens real labels or features."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np

from c_weather_plan import digest, filter_mock, synthetic_plan, validate_coverage


def need(row, training):
    weeks = row["history"] + (row["target_weeks"] if training else [])
    return {(row["fruit_id"], w) for w in weeks if w}


def choose(rows, test, excluded, omitted, target):
    """Synthesize one eligible subset consistent with counts, never infer a private whitelist."""
    available = defaultdict(set)
    windows = defaultdict(list)
    for train, batch in ((True, rows), (False, test)):
        for r in batch:
            if r["tree"] == omitted or r["fruit_id"] in excluded:
                continue
            fid = r["fruit_id"]
            keys = need(r, train)
            available[fid].update(keys)
            windows[fid].append((train, keys))
    if target is None:
        return set().union(*available.values())
    # Dynamic programming over synthetic history prefixes/suffixes. Keep one
    # construction per count pair. The first fruit on each tree contributes both.
    seen = set()
    states = {(0, 0): ()}
    for fid in sorted(available):
        keys = sorted(available[fid])
        tree = fid.split("_")[0]
        options = {}
        choices = [keys[:i] for i in range(len(keys)+1)]+[keys[i:] for i in range(len(keys))]
        for subset in choices:
            s = frozenset(subset)
            a, b = (sum(t == flag and s.issuperset(w) for t, w in windows[fid])
                    for flag in (True,False))
            if tree in seen or (a and b):
                options.setdefault((a,b),s)
        if tree not in seen and not options:
            continue
        seen.add(tree)
        update = {}
        for (x,y), path in states.items():
            for (a,b), block in options.items():
                if x+a<=target[0] and y+b<=target[1]:
                    update.setdefault((x+a,y+b),path+(block,))
        states = update
    if target not in states:
        raise ValueError("Infeasible synthetic cohort for these target counts")
    return set().union(*states[target])


def cohort(groups, train, test, labels, omitted, sizes=None):
    if omitted not in range(1,11):
        raise ValueError("Specify one protocol tree for the missing-tree simulation")
    excluded = {r["fruit_id"] for r in labels if r["co_review"] is not None}
    keys = set()
    if sizes:
        if (len(sizes)!=10 or sum(sizes[:5])%4 or any(type(x) is not int or x<=0 for x in sizes)):
            raise ValueError("Expected five training and five held counts")
        total = sum(sizes[:5])//4
    for i, group in enumerate(groups):
        target = (total-sizes[i],sizes[5+i]) if sizes else None
        keys.update(choose([r for r in train if r["tree"] in group],
                           [r for r in test if r["tree"] in group],excluded,omitted,target))
    return keys


def prepare(src, dest):
    # Private disposable work area with only code and protocol keys. No real weather or caches.
    dest.mkdir(exist_ok=False,parents=True)
    for name in ("src","tools"):
        shutil.copytree(src/name,dest/name,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    (dest/"protocol").mkdir()
    for name in ("folds.json","train_joint.jsonl","test_joint.jsonl",
                 "labels_template.jsonl","targets_11_14.jsonl"):
        shutil.copyfile(src/"protocol"/name,dest/"protocol"/name)
    (dest/"local").mkdir()
    rng = np.random.default_rng(17)
    labels = [json.loads(s) for s in (dest/"protocol/labels_template.jsonl").read_bytes().splitlines()]
    with (dest/"local/weather_all.jsonl").open("w",encoding="utf8") as out:
        for i,r in enumerate(labels):
            t = int(r["week"][-2:])
            record = dict(fruit_id=r["fruit_id"],week=r["week"],temp=float(t+rng.normal()),
                          rh=None if i%41==0 else float(rng.uniform(30,90)),
                          precip_rate=float(rng.binomial(1,.12)*rng.exponential()),
                          solar_rad=float(rng.uniform(0,900)))
            out.write(json.dumps(record)+"\n")
    # D3 input validation needs the last three observed weeks of each inference
    # fruit too. These rows are never D2 fitting inputs.
    targets = {json.loads(r)["fruit_id"] for r in
               (dest/"protocol/targets_11_14.jsonl").read_bytes().splitlines()}
    with (dest/"local/weather_all.jsonl").open("a",encoding="utf8") as out:
        for fid in sorted(targets):
            for t in (8,9,10):
                out.write(json.dumps(dict(fruit_id=fid,week=f"week_{t:02}",temp=28.0,
                                          rh=60.0,precip_rate=0.0,solar_rad=400.0))+"\n")
    return labels


def simulate(src, dest, omitted, sizes, epochs=1, batch=128):
    labels = prepare(src,dest)
    sys.path.insert(0,str(dest))
    from src.forecast import d2, d2_scope, protocol
    from tools import d2_analysis
    if d2.ROOT.resolve()!=dest or d2_analysis.BASE.resolve()!=dest/"local/d2":
        raise ValueError("Expected the isolated D checkout")
    groups,train,test,targets = protocol.load_protocol()
    keys = cohort(groups,train,test,labels,omitted,sizes)
    scoped = [r for r in test if keys.issuperset(need(r,False))]
    splits,coverage,counts = synthetic_plan(d2,d2_scope,groups,train,test,range(1,6),keys)
    sizes_out = [len(splits[i][j]) for j in (0,1) for i in range(1,6)]
    if sizes and sizes!=sizes_out:
        raise ValueError("Count mismatch")
    if len({r["tree"] for r in scoped})!=9:
        raise ValueError("Missing or extra tree")
    for fold,(tr,te) in splits.items():
        if (tr!=[r for r in train if r["fold"]!=fold and need(r,True)<=keys]
                or te!=[r for r in scoped if r["fold"]==fold]):
            raise ValueError("Permission filtering changed windows")
    info = dict(mode="smoke",notice="Synthetic scope, labels, weather and patches. No real gain.",
                omitted=omitted,matched_counts=bool(sizes),sizes=sizes_out,keys=sorted(keys),
                tree_windows=coverage,counts=counts,api="plan_folds" if hasattr(d2,"plan_folds")
                else "prepare_splits")
    (dest/"local/mock_scope.json").write_text(json.dumps(info),encoding="utf8")
    print(info["notice"], sizes_out, flush=True)
    opts = argparse.Namespace(mode="smoke",version="synthetic",device="cpu",epochs=epochs,
            batch=batch,lr=.001,folds=list(range(1,6)),seeds=list(d2.SEEDS),variants=list(d2.ALL),
            limit=0,run="sim9",resume=False,next_fold=False)
    # D's smoke CLI has no policy files. Restrict its synthetic inputs at the same
    # boundary in fit and score. The role counts are kept outside D's config.
    def score_scope():
        return groups,train,scoped,targets
    if hasattr(d2,"plan_folds"):
        original_plan = d2.plan_folds
        seen = []
        def mock_plan(folds,data):
            if data is not None or list(folds)!=opts.folds:
                raise ValueError("No private inputs or partial folds in this simulation")
            all_parts,empty = original_plan(folds,None)
            if empty:
                raise ValueError("Unexpected real scope in smoke mode")
            computed,counts = filter_mock(d2_scope,all_parts,keys)
            validate_coverage(counts,coverage)
            if computed!=splits:
                raise ValueError("Window plan changed during mock fit or scoring")
            seen.append(1)
            return computed,{}
        with patch.object(d2,"plan_folds",mock_plan):
            d2.fit(opts)
            with patch.object(d2_analysis,"load_protocol",score_scope):
                d2_analysis.analyze(opts.run)
        if len(seen)!=2:
            raise ValueError("Fit and score did not both check the same split")
        record = dest/"local/d2/runs"/opts.run/"simulation.json"
        record.write_text(json.dumps(dict(mode="smoke",scope_sha256=digest(info),
                                         plan_calls=len(seen))),encoding="utf8")
        return
    original = d2.prepare_splits
    def restricted(a,b,folds,scope):
        if scope is not None or a!=train or b!=test:
            raise ValueError("Synthetic run only")
        return original(a,b,folds,keys)
    with patch.object(d2,"prepare_splits",restricted):
        d2.fit(opts)
    with patch.object(d2,"load_protocol",score_scope), patch.object(d2_analysis,"load_protocol",score_scope):
        d2_analysis.analyze(opts.run)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkout",type=Path)
    cli.add_argument("new_folder",type=Path)
    cli.add_argument("--omit",type=int,required=True)
    cli.add_argument("--counts",type=int,nargs=10)
    cli.add_argument("--epochs",type=int,default=1)
    cli.add_argument("--batch",type=int,default=128)
    a=cli.parse_args()
    simulate(a.checkout.resolve(),a.new_folder.resolve(),a.omit,a.counts,a.epochs,a.batch)
