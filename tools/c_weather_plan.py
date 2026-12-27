"""Independent five-fold counts and time checks. Only protocol keys are used."""
from collections import Counter
from hashlib import sha256
import json
import re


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


def check_a1_support(entries, held, frozen_support, *, inner=None):
    """Check a fold's separate A1 support keys, never infer them from the query scope.

    The caller must authenticate the A1 source and separately check query permissions.
    A provisional inner tree is diagnostic only. It must not change the outer fold.
    """
    require(len(held)==2 and len(set(held))==2 and
            all(type(t) is int and 1<=t<=10 for t in held),"Invalid outer trees")
    if inner is not None:
        require(type(inner) is int and 1<=inner<=10 and inner not in held,"Invalid inner tree")

    def key(fid,w):
        require(isinstance(fid,str) and re.fullmatch(r"(?:10|[1-9])_[1-9][0-9]*",fid)
                and isinstance(w,str) and re.fullmatch(r"week_(?:0[1-9]|10)",w),
                "Invalid A1 support or query key")
        return fid,w

    def tree(fid):
        return int(fid.split("_")[0])

    support = {key(f,w) for f,w in frozen_support}
    require(support and len(support)==len(frozen_support)
            and all(tree(f) not in held for f,_ in support),"Invalid or held-out A1 support")
    seen = set()
    references = touching = outside = 0
    for row in entries:
        fid,w = key(row["fruit_id"],row["week"])
        role = "eval" if tree(fid) in held else "train"
        require((fid,w) not in seen and row["role"]==role
                and (role=="train" or w>="week_08"),"Wrong query role or repeated query")
        seen.add((fid,w))
        refs = [key(r["fruit_id"],r["week"]) for r in row["support"]]
        expected = {(f,t) for f,t in support if f!=fid and t<=w}
        require(refs and len(refs)==len(expected) and set(refs)==expected,
                "Missing, extra, duplicate or ineligible frozen A1 support")
        references += len(refs)
        if role=="train" and inner is not None and any(tree(f)==inner for f,_ in refs):
            touching += 1
            outside += tree(fid)!=inner
    require(seen,"Empty query index")
    return dict(queries=len(seen),support_keys=len(support),references=references,
                inner_support_queries=touching if inner is not None else None,
                other_train_tree_queries=outside if inner is not None else None)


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


def check_supervision(history, supervision):
    """A temporary hold removes a fruit's whole supervised history only."""
    require(history and supervision and supervision<=history,"invalid supervision subset")
    admitted = {fid for fid,_ in supervision}
    require(supervision=={k for k in history if k[0] in admitted},
            "supervision must retain every eligible week of an admitted fruit")


def supervision_keys(history,meta):
    selected = meta.get("training_fruits")
    require(isinstance(selected,list) and selected and all(type(f) is str for f in selected)
            and len(set(selected))==len(selected) and set(selected)<={f for f,_ in history},
            "expected approved whole-fruit training subset")
    selected = set(selected)
    supervision = {k for k in history if k[0] in selected}
    require(digest(sorted(supervision))==meta.get("training_keys_sha256"),
            "supervision keys differ from the frozen approval")
    return supervision


def window_digests(parts):
    """Hash the identities independently, including origin, for each role."""
    return {str(f):{role:digest(sorted((r["fruit_id"],r["origin"]) for r in rows))
                    for role,rows in zip(("fit","held"),pair,strict=True)}
            for f,pair in parts.items()}


def reconstruct(groups,train,test,keys,*,supervision=None,first_only=False):
    """Recreate train and held membership independently, before any real scoring."""
    require(len(groups)==5 and all(len(g)==2 for g in groups)
            and all(type(t) is int for g in groups for t in g)
            and sorted(sum(groups,[]))==list(range(1,11)),"invalid frozen groups")
    if supervision is not None:
        check_supervision(keys,supervision)
    history = {}
    roles = []
    for is_train,rows in ((True,train),(False,test)):
        allowed = supervision if is_train and supervision is not None else keys
        chosen = []
        ids = set()
        for r in rows:
            k = r["fruit_id"],r["origin"]
            require(k not in ids,"duplicate origin")
            ids.add(k)
            hist,needed = window(r,is_train,groups)
            if allowed is None or needed<=allowed:
                chosen.append(r)
                history[k] = hist
        roles.append(chosen)
    tr,te = roles
    summary,coverage,parts = [],{},{}
    # F1 has its own frozen outer run. A role in another fold can be empty.
    for f,group in enumerate(groups[:1] if first_only else groups,1):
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
    if first_only:
        tr,te = parts[1]
    else:
        require(total==4*len(tr) and sum(f["held"] for f in summary)==len(te),"fold totals disagree")
    overview = dict(training_fold_memberships=total,training_windows=len(tr),held_windows=len(te),
                    eval_history_keys=3*len(te),trees=len({r["tree"] for r in te}),folds=summary)
    return parts,coverage,overview


def filter_mock(scope,parts,keys,*,supervision=None):
    """Bridge the two D smoke APIs. Never silently discard a supervision hold."""
    if supervision is not None:
        check_supervision(keys,supervision)
    if hasattr(scope,"supervision_subset"):
        return scope._filter_partitions(parts,keys,keys if supervision is None else supervision)
    require(supervision is None,"this D version cannot simulate separate supervision")
    return scope._filter_partitions(parts,keys)


def synthetic_plan(d2,scope,groups,train,test,folds,keys,*,supervision=None):
    """Use D's smoke partitions only. No manifest, training grant or real labels."""
    folds = tuple(folds)
    if hasattr(d2,"plan_folds"):
        all_parts,empty = d2.plan_folds(folds,None)
        require(not empty,"nonempty real metadata in smoke mode")
        parts,coverage = filter_mock(scope,all_parts,keys,supervision=supervision)
    else:
        require(supervision is None,"separate supervision requires the updated D API")
        parts = d2.prepare_splits(train,test,folds,keys)
        coverage = None
    expected,counts,overview = reconstruct(groups,train,test,keys,supervision=supervision)
    require(parts=={i:expected[i] for i in folds},"simulation window order changed")
    if coverage is not None:
        validate_coverage(coverage,{str(i):counts[str(i)] for i in folds})
    if hasattr(d2,"window_digests"):
        require(d2.window_digests(parts)==window_digests(parts),"different window digests")
    return parts,counts,overview
