"""Independent, paired OOF scoring. No training and no dependence on D's metric code."""
import numpy as np

SEEDS = (17,29,43)
VARIANTS = ("persistence","week_only","last","history","order_shuffle","calendar",
            "weather","weather_shuffle","defects","full")
CORE = ("persistence","history","defects","full")
CORE_PAIRS = (("full","defects"),("defects","history"),("history","persistence"))
CONTRASTS = (("weather","calendar"),("weather","weather_shuffle"),
             ("weather_shuffle","calendar"),("full","defects"),
             ("history","last"),("full","weather"))


# Outer D2 --variants batches. Never join scores from independent run locks.
BASE_ARMS = frozenset(("last","history","order_shuffle","calendar","weather"))
RESIDUAL_ARMS = frozenset(("defects","full"))
STAGED_SETS = (frozenset(("week_only",)), BASE_ARMS, BASE_ARMS | {"week_only"},
               RESIDUAL_ARMS, BASE_ARMS | RESIDUAL_ARMS,
               BASE_ARMS | RESIDUAL_ARMS | {"week_only"})
STAGED_PAIRS = (("weather","calendar"), ("full","defects"), ("history","last"),
                ("history","order_shuffle"), ("calendar","history"),
                ("calendar","week_only"), ("defects","calendar"), ("full","weather"))


def staged_pairs(names):
    """Return only joint comparisons from a complete, recognized batch."""
    names = frozenset(names)
    require(names in STAGED_SETS, "unexpected staged model set")
    return tuple((a,b) for a,b in STAGED_PAIRS if {a,b} <= names)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(y, p):
    require(y.ndim==2 and y.shape[1]==4 and y.dtype.kind in "iu"
            and np.isin(y,[-1,0,1,2]).all(),"unexpected truth code or dimension")
    require(p.shape==(*y.shape,3) and p.dtype.kind=="f" and np.isfinite(p).all()
            and (p>=0).all() and np.allclose(p.sum(-1),1,rtol=0,atol=2e-5),
            "invalid probabilities")


def scores(y,p):
    validate(y,p)
    pred = p.argmax(-1)
    result = []
    for h in range(4):
        keep = y[:,h]>=0
        a,b = y[keep,h],pred[keep,h]
        cm = np.zeros((3,3),int)
        np.add.at(cm,(a,b),1)
        n = cm.sum(1)
        f1 = [float(2*cm[k,k]/(n[k]+cm[:,k].sum())) if n[k] else None for k in range(3)]
        result.append(dict(horizon=h+1,n=len(a),missing=len(y)-len(a),
                           support=n.tolist(),confusion=cm.tolist(),class_f1=f1,
                           macro_f1=float(np.mean(f1)) if n.all() else None,
                           onset_recall=float(cm[1,1]/n[1]) if n[1] else None,
                           stage_mae=float(np.abs(a-b).mean()) if len(a) else None))
    return result


def _macro(c):
    n = c.sum(-1)
    denom = n+c.sum(-2)
    # Equal-tree weighting gives a rare class positive mass below one.
    # Only replace zero denominators. The support test below still rejects
    # a draw missing any true class.
    f1 = 2*np.diagonal(c,axis1=-2,axis2=-1)/np.where(denom>0,denom,1)
    return np.where((n>0).all(-1),f1.mean(-1),np.nan)


def _bootstrap(y, probs, trees, unique, draws):
    # Draw once for all models and horizons, resampling complete tree clusters.
    k = len(unique)
    if k<2 or not draws:
        return {name:np.full((draws,4),np.nan) for name in probs}
    weights = np.random.default_rng(17).multinomial(k,np.full(k,1/k),draws)
    output = {}
    for name,p in probs.items():
        cms = np.array([[s["confusion"] for s in scores(y[trees==tree],p[trees==tree])]
                        for tree in unique])
        output[name] = _macro(np.einsum("dt,thij->dhij",weights,cms))
    return output


def _ci(diff, delta):
    values = diff[np.isfinite(diff)]
    if delta is None or not len(values):
        return dict(valid=len(values),lo95=None,hi95=None)
    lo,hi = np.quantile(values,[.025,.975])
    return dict(valid=len(values),lo95=float(lo),hi95=float(hi))


def paired(y, by_seed, trees, *, draws=5000, contrasts=CONTRASTS, audit_pooled=None, core=False,
           staged=False):
    """Average probabilities first. Optionally retain D's raw pooled statistics for reconciliation."""
    require(y.shape[0]==len(trees) and trees.ndim==1 and trees.dtype.kind in "iu"
            and np.isin(trees,range(1,11)).all(),"bad tree assignment")
    require(not (core and staged), "choose one suite")
    flexible = core or staged
    require(type(draws) is int and (draws>0 or (flexible and draws==0)),"bad draw count")
    unique = np.unique(trees)
    seeds = (17,) if flexible and set(by_seed)=={17} else SEEDS
    require(len(unique)>=(1 if flexible else 2) and set(by_seed)==set(seeds)
            and all(type(s) is int for s in by_seed),"unexpected seeds or tree count")
    names = set(by_seed[seeds[0]])
    if staged:
        require(contrasts==staged_pairs(names), "incorrect staged comparisons")
    if core:
        require(names==set(CORE) and contrasts==CORE_PAIRS,"expected the four D core arms")
    require(all(set(d)==names for d in by_seed.values()) and
            all({a,b}<=names for a,b in contrasts),"unpaired model sets")
    for d in by_seed.values():
        for p in d.values():
            validate(y,p)
    means = {name:np.mean([by_seed[s][name].astype(float) for s in seeds],axis=0)
             for name in sorted(names)}
    point = {name:scores(y,p) for name,p in means.items()}
    per_seed = {s:{name:scores(y,p) for name,p in d.items()} for s,d in by_seed.items()}
    pooled = _bootstrap(y,means,trees,unique,draws)
    table = []
    for h in range(4):
        contributing = np.unique(trees[y[:,h]>=0])
        active = pooled if len(contributing)==len(unique) else _bootstrap(
            y,means,trees,contributing,draws)
        for a,b in contrasts:
            def difference(m):
                x,z = m[a][h]["macro_f1"],m[b][h]["macro_f1"]
                return x-z if None not in (x,z) else None
            delta = difference(point)
            ref = _ci(pooled[a][:,h]-pooled[b][:,h],delta)
            sens = _ci(active[a][:,h]-active[b][:,h],delta)
            if audit_pooled is not None:
                # D resamples all held trees, even if only one carries labels
                # at this horizon. Compare that output before suppressing CIs.
                audit_pooled.append(dict(model=a,reference=b,horizon=h+1,
                                         delta_macro_f1=delta,draws=draws,**ref))
            if len(contributing)<2:
                ref = dict(valid=0,lo95=None,hi95=None)
            stable = draws>0 and len(contributing)>=2 and min(ref["valid"],sens["valid"])>=.9*draws
            check = point[a][h]
            table.append(dict(model=a,reference=b,horizon=h+1,week=h+11,draws=draws,
                n=check["n"],missing=check["missing"],support=check["support"],
                all_trees=len(unique),trees=len(contributing),macro_f1=check["macro_f1"],
                reference_f1=point[b][h]["macro_f1"],delta_macro_f1=delta,**ref,
                active=sens,stable_interval=bool(stable),
                seed_delta=[difference(per_seed[s]) for s in seeds]))
    return point,table


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _secondary(cm,metric):
    if metric=="mae":
        num = (cm*np.abs(np.subtract.outer(range(3),range(3)))).sum((-1,-2))
        den = cm.sum((-1,-2))
    else:
        num = cm[...,1,1]
        den = cm[...,1,:].sum(-1)
    return np.divide(num,den,out=np.full(np.shape(num),np.nan),where=den>0)


def sensitivity(y,by_seed,trees,*,draws=5000,contrasts=CONTRASTS[:3]):
    """Secondary checks at fixed probabilities, without refitting or identifying trees.

    Recompute rather than average F1 when a tree is omitted or all trees are
    given equal weight. Keep only summaries of the deletion distribution.
    """
    unique = np.unique(trees)
    k = len(unique)
    require(k>=2 and trees.shape==(len(y),) and set(by_seed)==set(SEEDS),"bad paired cohorts")
    require(type(draws) is int and draws>0,"invalid draws")
    names = sorted({v for p in contrasts for v in p})
    complete = np.all(y>=0,axis=1)
    weights = np.random.default_rng(17).multinomial(k,np.full(k,1/k),draws)
    totals,common,results = {},{},[]
    for name in names:
        ps = [by_seed[s][name] for s in SEEDS]
        for p in ps:
            validate(y,p)
        forecast = np.mean([p.astype(float) for p in ps],axis=0)
        totals[name] = np.array([[s["confusion"] for s in scores(y[trees==t],forecast[trees==t])]
                                 for t in unique])
        common[name] = np.array([s["confusion"] for s in scores(y[complete],forecast[complete])])
    for h in range(4):
        mats = {n:totals[n][:,h] for n in names}
        support = mats[names[0]].sum((0,2))
        counts = mats[names[0]].sum((1,2))
        used = counts>0
        draws_by_tree = {name:np.einsum("dt,tij->dij",weights,m) for name,m in mats.items()}
        for a,b in contrasts:
            c,d = mats[a],mats[b]
            full_c,full_d = c.sum(0),d.sum(0)
            delta = _finite(_macro(full_c)-_macro(full_d))
            drops = _macro(full_c-c[used])-_macro(full_d-d[used])
            drops = drops[np.isfinite(drops)]
            # Each tree contributes mass one, independent of its number of fruits.
            def balanced(m):
                return _macro((m[used]/counts[used,None,None]).sum(0))
            equal = _finite(balanced(c)-balanced(d))
            fixed = _finite(_macro(common[a][h])-_macro(common[b][h]))
            record = dict(model=a,reference=b,horizon=h+1,week=h+11,n=int(counts.sum()),
                          trees=int(used.sum()),delta_macro_f1=delta,equal_tree_delta=equal,
                          common_n=int(complete.sum()),common_trees=len(np.unique(trees[complete])),
                          common_delta=fixed,drop_valid=len(drops),
                          drop_min=float(drops.min()) if len(drops) else None,
                          drop_max=float(drops.max()) if len(drops) else None,
                          drop_negative=int((drops<0).sum()),drop_positive=int((drops>0).sum()),
                          drop_zero=int((drops==0).sum()),onset_support=int(support[1]),draws=draws)
            for metric in ("mae","onset_recall"):
                point = _finite(_secondary(full_c,metric)-_secondary(full_d,metric))
                diffs = _secondary(draws_by_tree[a],metric)-_secondary(draws_by_tree[b],metric)
                ntrees = int(used.sum() if metric=="mae" else (c[:,1,:].sum(-1)>0).sum())
                ci = _ci(diffs,point) if ntrees>=2 else dict(valid=0,lo95=None,hi95=None)
                record.update({metric+"_delta":point,metric+"_trees":ntrees})
                record.update({metric+"_"+key:value for key,value in ci.items()})
            results.append(record)
    return results
