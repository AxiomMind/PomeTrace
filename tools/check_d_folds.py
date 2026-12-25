"""C verification against a separate checkout of D. No label values or model training."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from c_weather_plan import filter_mock, reconstruct, synthetic_plan, validate_coverage


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_scale(weather, table, train, held, fold, protocol):
    scale = weather.fit(train, held_fold=fold)
    def history(row):
        end = int(row["origin"][-2:])
        return [(row["fruit_id"], f"week_{week:02}") for week in range(end-2, end+1)]
    keys = sorted({key for row in train for key in history(row)})
    require(max(k[1] for k in keys) < "week_10", "cutoff leak")
    require(len(keys)==scale.n_keys, "wrong reference key count")
    raw = np.array([table[k] for k in keys], float)
    mean, sd = np.nanmean(raw,axis=0), np.nanstd(raw,axis=0)
    sd[sd==0] = 1
    np.testing.assert_allclose(scale.mean, mean, atol=1e-10)
    np.testing.assert_allclose(scale.std, sd, atol=1e-10)
    other = protocol.weather_batches(train, held, table)
    for rows, ref in zip((train, held), other):
        spectral, mask = weather.batch(rows, scale=scale, held_fold=fold)
        x = np.array([[table[k] for k in history(r)] for r in rows],float)
        np.testing.assert_array_equal(mask, np.isnan(x))
        np.testing.assert_allclose(spectral, (x-mean)/sd, atol=1e-6)
        np.testing.assert_allclose(spectral, ref, atol=1e-6)
    return scale


def expected(rows, group, keys, training):
    result = []
    for row in rows:
        if (row["tree"] in group) == training:
            continue
        end = int(row["origin"][-2:])
        need = {f"week_{i:02}" for i in range(end-2,end+1)}
        if training:
            need.update(w for w in row["target_weeks"] if w is not None)
        if all((row["fruit_id"],w) in keys for w in need):
            result.append(row)
    return result


def check_shuffle(module, rows, x, seed):
    # Reconstruct the null distribution at the fruit-week level. Repeated rows
    # must receive the same vector, including its missing cells.
    shuffled = module.permute_weather(rows,x,seed)
    np.testing.assert_array_equal(shuffled,module.permute_weather(rows,x,seed))
    def by_week(values):
        by = {}
        for row,block in zip(rows,values,strict=True):
            for w,vec in zip(row["history"],block,strict=True):
                items = by.setdefault(w,{})
                val = tuple(None if np.isnan(i) else float(i) for i in vec)
                require(items.setdefault(row["fruit_id"],val)==val,"inconsistent repeated key")
        return by
    from hashlib import sha256
    orig,actual = by_week(x),by_week(shuffled)
    require(orig.keys()==actual.keys(),"mismatched shuffle weeks")
    for week,values in orig.items():
        require(Counter(values.values())==Counter(actual[week].values()),
                "shuffle moved a vector outside its week or role")
        # Marginal equality alone would also accept an identity/no-op transform.
        ids = sorted(values)
        raw = sha256(f"weather|{seed}|{week}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(raw[:8],"little"))
        permuted = rng.permutation(ids)
        require(actual[week]=={fid:values[src] for fid,src in zip(ids,permuted,strict=True)},
                "different seed, ordering or permutation")
    return shuffled


def policy_test(tmp, groups, keys, labels, scope):
    from hashlib import sha256
    # Synthetic policies only. Neither policy includes any pilot observations.
    others = sorted({(r["fruit_id"],r["week"]) for r in labels
                     if not r["co_review"] and r["week"]<="week_10"}-keys)
    pins = []
    for i in (0,1):
        allowed = {}
        for fid,w in sorted(keys|{others[i]}):
            allowed.setdefault(fid,[]).append(w)
        file = tmp/f"mock{i}.json"
        file.write_text(json.dumps(dict(groups=groups,allowed=allowed,version="B1-holdout-v1")),
                        encoding="utf8")
        pins.append((file,sha256(file.read_bytes()).hexdigest()))
    require(scope.development_keys(pins,None,10)==keys,"wrong policy intersection")
    return pins


def check_variants(module,rows,x,shuffled,fold,seed,training):
    """Compare visual, calendar and training targets before any optimizer step."""
    import torch
    from src.forecast.d2_train import USE_WEEK, USE_WEATHER
    from src.forecast.research_head import ForecastHead
    names = ("calendar","weather","weather_shuffle")
    require(set(names)<=USE_WEEK and set(names)&USE_WEATHER==set(names[1:]),"variant mismatch")
    ids = list(range(min(10,len(rows))))
    labels = module.fixtures(rows) if training else None
    base = None
    for name in names:
        ds = module.Windows(rows,x,fold,seed,name,labels=labels)
        inputs,targets = ds.batch(ids,torch.device("cpu"))
        require((targets is not None)==training,"training labels in held inputs")
        if base is None:
            base,truth = inputs,targets
        for k in ("patch","keep","observed","origin"):
            torch.testing.assert_close(inputs[k],base[k],rtol=0,atol=0)
        if training:
            for actual,ref in zip(targets,truth,strict=True):
                torch.testing.assert_close(actual,ref)
        expected_met = shuffled if name=="weather_shuffle" else x
        np.testing.assert_array_equal(ds.met,expected_met)
        np.testing.assert_array_equal(inputs["met"].numpy(),expected_met[ids])
    torch.manual_seed(seed)
    model = ForecastHead(1025,calendar=True).eval()
    changed = dict(base,met=torch.full_like(base["met"],123.0))
    with torch.no_grad():
        def calc(data,flag):
            return model(**data,use_weather=flag)["prob"]
        torch.testing.assert_close(calc(base,False),calc(changed,False),rtol=0,atol=0)
        require(not torch.equal(calc(base,True),calc(changed,True)),"weather branch disconnected")


def check_refit(protocol,train,targets,table,keys):
    tr = expected(train,[],keys,True)
    pred = [dict(fruit_id=f,origin="week_10",history=["week_08","week_09","week_10"])
            for f in sorted({r["fruit_id"] for r in targets})]
    require(not {r["fruit_id"] for r in tr}&{r["fruit_id"] for r in pred},"external overlap")
    hist = {k for r in tr for k in protocol.history_keys(r)}
    keep = hist | {k for r in pred for k in protocol.history_keys(r)}
    raw = np.asarray([table[k] for k in sorted(hist)],float)
    mean,std = np.nanmean(raw,0),np.nanstd(raw,0)
    std[std==0] = 1.
    x,y = protocol.weather_batches(tr,pred,table)
    for rows,batch in ((tr,x),(pred,y)):
        w = np.asarray([[table[k] for k in protocol.history_keys(r)] for r in rows],float)
        np.testing.assert_allclose((w-mean)/std,batch,rtol=1e-6,atol=1e-6)
    stripped = {k:table[k] for k in keep}
    a,b = protocol.weather_batches(tr,pred,stripped)
    np.testing.assert_array_equal(x,a)
    np.testing.assert_array_equal(y,b)
    return dict(training_windows=len(tr),target_windows=len(pred),scale_keys=len(hist))


def check_holds(d2,scope,protocol,weather,table,keys,pins):
    """Test whole-fruit holds on generated policies, including retained held histories."""
    groups,train,test,targets = protocol.load_protocol()
    tr = expected(train,[],keys,True)
    te = expected(test,range(1,11),keys,False)
    fitting = {r["fruit_id"] for r in tr}
    by_tree = {}
    for r in te:
        if r["fruit_id"] in fitting:
            by_tree.setdefault(r["tree"],r["fruit_id"])
    require(by_tree,"no overlapping synthetic histories to hold")
    cases = [{f} for f in by_tree.values()]
    if len(by_tree)>1:
        cases.append(set(by_tree.values()))
    folds = range(1,6)
    total = 0
    for excluded in cases:
        subset = {k for k in keys if k[0] not in excluded}
        parts,counts,overview = synthetic_plan(d2,scope,groups,train,test,folds,keys,
                                                supervision=subset)
        validate_coverage(scope.preview_counts(folds,pins,supervision=subset),counts)
        require(overview["held_windows"]==len(te) and overview["training_windows"]<len(tr),
                "whole-fruit hold changed the wrong population")
        require(check_refit(protocol,train,targets,table,subset)["training_windows"]
                ==overview["training_windows"],"refit scope disagrees")
        altered = {k:([987654.]*4 if k[0] in excluded else v) for k,v in table.items()}
        for fold,(fit,held) in parts.items():
            require(fit==[r for r in tr if r["fold"]!=fold and r["fruit_id"] not in excluded]
                    and held==[r for r in te if r["fold"]==fold],"supervision leaked into history")
            check_scale(weather,table,fit,held,fold,protocol)
            x,y = protocol.weather_batches(fit,held,table)
            a,b = protocol.weather_batches(fit,held,altered)
            np.testing.assert_array_equal(x,a)
            affected = [r["fruit_id"] in excluded for r in held]
            np.testing.assert_array_equal(y[np.logical_not(affected)],b[np.logical_not(affected)])
            if any(affected):
                require(not np.array_equal(y[affected],b[affected],equal_nan=True),"held probe inactive")
            total += 1
    return dict(cases=len(cases),fold_checks=total,retained_held_windows=len(te))


def run(d_root, synthetic=False):
    sys.path.insert(0,str(d_root.resolve()))
    from src.forecast import protocol, d2, d2_data, d2_scope
    from src.weather.history import WeatherHistory, FIELDS
    require(protocol.ROOT.resolve()==d_root.resolve(), "wrong checkout")
    require(FIELDS==protocol.WEATHER==("temp","rh","precip_rate","solar_rad"),"field order")
    groups, train, test, targets = protocol.load_protocol()
    raw = protocol.read_rows(d_root/"local/weather_all.jsonl")
    table = protocol.weather_index(raw)
    weather = WeatherHistory()
    universe = {k for row in train+test for k in protocol.history_keys(row)}
    universe |= {(r["fruit_id"],w) for r in train for w in r["target_weeks"] if w}
    split, sizes, errors = Counter(), Counter(), Counter()
    modern = hasattr(d2,"plan_folds")
    fixed = modern or hasattr(d2,"prepare_splits")
    if modern:
        complete,meta = d2.plan_folds(range(1,6),None)
        require(not meta,"expected smoke mode")
    def choose(fold,keys):
        if modern:
            # Only synthetic keys. Never use this harness for private policies.
            part,counts = filter_mock(d2_scope,{fold:complete[fold]},keys)
            a,b = part[fold]
            per_tree = Counter(r["tree"] for r in a+b)
            ref = {str(t):dict(role="test" if t in groups[fold-1] else "train",n=per_tree[t])
                   for t in range(1,11)}
            validate_coverage(counts,{str(fold):ref})
            return a,b
        if fixed:
            return d2.prepare_splits(train,test,[fold],keys)[fold]
        # Pre-fix: emulate approval first, then pass only eligible windows to split_fold.
        tr = expected(train,[],keys,True)
        te = expected(test,range(1,11),keys,False)
        return protocol.split_fold(tr,te,fold)
    count, summary, refit, holds = 0,[],None,None
    with TemporaryDirectory() as td:
        tmp = Path(td)
        cohorts = [("ten",universe)]
        cohorts += [("nine",{k for k in universe if int(k[0].split("_")[0])!=omit})
                    for omit in range(1,11)]
        if synthetic:
            spec = json.loads((d_root/"local/mock_scope.json").read_bytes())
            require(fixed and spec["mode"]=="smoke","requires repaired D smoke fixture")
            mock = set(map(tuple,spec["keys"]))
            require(mock<=universe,"unknown synthetic key")
            labels = protocol.read_rows(d_root/"protocol/labels_template.jsonl")
            pins = policy_test(tmp,groups,mock,labels,d2_scope)
            if modern:
                _,expected_counts,overview = reconstruct(groups,train,test,mock)
                validate_coverage(d2_scope.preview_counts(range(1,6),pins),expected_counts)
                validate_coverage(spec["tree_windows"],expected_counts)
                require(spec["counts"]==overview,"synthetic denominator drift")
                if hasattr(d2_scope,"supervision_subset"):
                    holds = check_holds(d2,d2_scope,protocol,weather,table,mock,pins)
            cohorts.append(("mock",mock))
            refit = check_refit(protocol,train,targets,table,mock)
            require(len({r["tree"] for r in expected(test,range(1,11),mock,False)})==9,
                    "not a nine-tree fixture")
        for fold, trees in enumerate(groups,1):
            if fixed:
                for invalid in (set(),{k for k in universe if int(k[0].split("_")[0]) not in trees},
                                {k for k in universe if int(k[0].split("_")[0]) in trees}):
                    try:
                        choose(fold,invalid)
                    except ValueError:
                        continue
                    raise AssertionError("empty role was accepted")
                # A missing future training stage must exclude a window even if all history is present.
                example = next(r for r in train if r["tree"] not in trees)
                key = example["fruit_id"],next(w for w in example["target_weeks"] if w)
                reduced = universe-{key}
                require(choose(fold,reduced)==(expected(train,trees,reduced,True),
                                               expected(test,trees,reduced,False)),"target permission leak")
            for tag,keys in cohorts:
                a,b = expected(train,trees,keys,True),expected(test,trees,keys,False)
                size = len({r["tree"] for r in a}), len({r["tree"] for r in b})
                require(not {r["tree"] for r in a} & {r["tree"] for r in b},"tree overlap")
                if tag!="mock":
                    sizes[str(size)] += 1
                try:
                    tr,te = choose(fold,keys)
                except ValueError as exc:
                    errors[str(exc)] += 1
                    split[tag+"_rejected"] += 1
                else:
                    require(tr==a and te==b,"changed row identity/order or membership")
                    split[tag+"_ok"] += 1
                original = check_scale(weather,table,a,b,fold,protocol)
                train_keys = {key for r in a for key in protocol.history_keys(r)}
                altered = tmp/"altered.jsonl"
                with altered.open("w",encoding="utf8") as fp:
                    for row in raw:
                        if (row["fruit_id"],row["week"]) not in train_keys:
                            row = dict(row, **{f:987654.0 for f in protocol.WEATHER})
                        fp.write(json.dumps(row)+"\n")
                changed = WeatherHistory(altered)
                alt = changed.fit(a,held_fold=fold)
                for field in ("mean","std"):
                    np.testing.assert_array_equal(getattr(alt,field),getattr(original,field))
                np.testing.assert_array_equal(weather.batch(a,scale=original,held_fold=fold)[0],
                                              changed.batch(a,scale=alt,held_fold=fold)[0])
                if tag=="mock":
                    approved = d2_scope.development_keys(pins,fold,10)
                    require(train_keys<=approved,"non-training key in standardization")
                    for rows in (a,b):
                        x,_ = weather.batch(rows,scale=original,held_fold=fold)
                        for seed in (17,29,43):
                            shuffled = check_shuffle(d2_data,rows,x,seed)
                            check_variants(d2_data,rows,x,shuffled,fold,seed,rows is a)
                    summary.append(dict(fold=fold,train=len(a),held=len(b),tree_counts=size,
                                        scale_keys=original.n_keys,eval_history_keys=3*len(b)))
                count += 1
    api = "plan_folds" if modern else "prepare_splits" if fixed else "split_fold"
    return dict(subsets="synthetic permissions only",api=api,paired_role_seed_checks=6*len(summary),
                sizes=dict(sizes),split=dict(split),scale_and_perturbation_ok=count,
                mock=summary,refit_weather=refit,whole_fruit_holds=holds,errors=dict(errors))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("checkout",type=Path)
    cli.add_argument("--synthetic",action="store_true")
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    report=run(args.checkout,args.synthetic)
    info=json.dumps(report,ensure_ascii=False,indent=2)
    print(info)
    if args.out:
        args.out.write_text(info+"\n",encoding="utf8")
    if report["errors"]:
        raise SystemExit(1)
