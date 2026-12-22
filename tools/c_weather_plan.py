"""Independent five-fold counts and time checks. Only protocol keys are used."""
from collections import Counter
from hashlib import sha256
import json


def require(ok,why):
    if not ok:
        raise ValueError(why)


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def check_replay_config(cfg):
    """Before reading a mock subset, require a complete synthetic CPU experiment."""
    require(cfg["mode"]=="smoke" and cfg["version"]=="synthetic" and cfg["device"]=="cpu"
            and type(cfg["epochs"]) is int and cfg["epochs"]>=1
            and type(cfg["batch"]) is int and cfg["batch"]>=1
            and type(cfg["limit"]) is int and cfg["limit"]==0
            and cfg["folds"]==list(range(1,6)) and cfg["seeds"]==[17,29,43]
            and all(type(x) is int for x in cfg["folds"]+cfg["seeds"]),
            "Only the complete CPU simulation is accepted")


def validate_coverage(actual,expected):
    """A missing zero, swapped role or a bool in place of a count must fail."""
    require(isinstance(actual,dict) and set(actual)==set(expected),"wrong coverage folds")
    for fold,trees in expected.items():
        observed = actual[fold]
        require(isinstance(observed,dict) and set(observed)==set(trees),"incomplete ten-tree coverage")
        for t,v in trees.items():
            entry = observed[t]
            require(isinstance(entry,dict) and type(entry.get("n")) is int and entry==v,
                    "wrong per-tree role or window count")


def window(row,training,groups):
    fid,tree,fold = row["fruit_id"],row["tree"],row["fold"]
    require(type(tree) is int and type(fold) is int and fold in range(1,6)
            and tree==int(fid.split("_")[0]) and tree in groups[fold-1],"tree or fold mismatch")
    end = int(row["origin"][-2:])
    require((3<=end<=9 if training else end==10) and row["origin"]==f"week_{end:02}",
            "wrong origin for role")
    times = [f"week_{i:02}" for i in range(end-2,end+1)]
    require(row["history"]==times,"history is not the last three weeks")
    future = row["target_weeks"]
    require(len(future)==4 and any(future) and all(
        w is None or (w==f"week_{end+i:02}" and end+i<=(10 if training else 14))
        for i,w in enumerate(future,1)),"invalid target mask")
    hist = {(fid,w) for w in times}
    needed = hist | ({(fid,w) for w in future if w is not None} if training else set())
    return hist,needed


def reconstruct(groups,train,test,keys):
    """Recreate train and held membership independently, before any real scoring."""
    require(len(groups)==5 and all(len(g)==2 for g in groups)
            and all(type(t) is int for g in groups for t in g)
            and sorted(sum(groups,[]))==list(range(1,11)),"invalid frozen groups")
    history = {}
    roles = []
    for is_train,rows in ((True,train),(False,test)):
        chosen = []
        ids = set()
        for r in rows:
            k = r["fruit_id"],r["origin"]
            require(k not in ids,"duplicate origin")
            ids.add(k)
            hist,needed = window(r,is_train,groups)
            if keys is None or needed<=keys:
                chosen.append(r)
                history[k] = hist
        roles.append(chosen)
    tr,te = roles
    summary,coverage,parts = [],{},{}
    for f,group in enumerate(groups,1):
        a = [r for r in tr if r["tree"] not in group]
        b = [r for r in te if r["tree"] in group]
        require(a and b,"entire training or evaluation role missing")
        parts[f] = a,b
        counts = Counter(r["tree"] for r in a+b)
        coverage[str(f)] = {str(t):{"role":"test" if t in group else "train","n":counts[t]}
                            for t in range(1,11)}
        def pool(rows):
            return set().union(*(history[r["fruit_id"],r["origin"]] for r in rows))
        ref,held = pool(a),pool(b)
        require(not ref&held and len(held)==3*len(b) and max(w for _,w in ref)<"week_10"
                and {w for _,w in held}=={"week_08","week_09","week_10"},"history isolation")
        summary.append(dict(fold=f,training=len(a),held=len(b),train_trees=len({r["tree"] for r in a}),
                            held_trees=len({r["tree"] for r in b}),weather_scale_keys=len(ref),
                            eval_history_keys=len(held)))
    total = sum(f["training"] for f in summary)
    require(total==4*len(tr) and sum(f["held"] for f in summary)==len(te),"fold totals disagree")
    overview = dict(training_fold_memberships=total,training_windows=len(tr),held_windows=len(te),
                    eval_history_keys=3*len(te),trees=len({r["tree"] for r in te}),folds=summary)
    return parts,coverage,overview


def synthetic_plan(d2,scope,groups,train,test,folds,keys):
    """Use D's smoke partitions only. No manifest, training grant or real labels."""
    folds = tuple(folds)
    if hasattr(d2,"plan_folds"):
        all_parts,empty = d2.plan_folds(folds,None)
        require(not empty,"nonempty real metadata in smoke mode")
        parts,coverage = scope._filter_partitions(all_parts,keys)
    else:
        parts = d2.prepare_splits(train,test,folds,keys)
        coverage = None
    expected,counts,overview = reconstruct(groups,train,test,keys)
    require(parts=={i:expected[i] for i in folds},"simulation window order changed")
    if coverage is not None:
        validate_coverage(coverage,{str(i):counts[str(i)] for i in folds})
    return parts,counts,overview
