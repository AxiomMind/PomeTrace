"""Independent, paired OOF scoring. No training and no dependence on D's metric code."""
import numpy as np

SEEDS = (17,29,43)
VARIANTS = ("persistence","week_only","last","history","order_shuffle","calendar",
            "weather","weather_shuffle","defects","full")
CONTRASTS = (("weather","calendar"),("weather","weather_shuffle"),
             ("weather_shuffle","calendar"),("full","defects"),
             ("history","last"),("full","weather"))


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
    f1 = 2*np.diagonal(c,axis1=-2,axis2=-1)/np.maximum(1,denom)
    return np.where((n>0).all(-1),f1.mean(-1),np.nan)


def _bootstrap(y, probs, trees, unique, draws):
    # Draw once for all models and horizons, resampling complete tree clusters.
    k = len(unique)
    if k<2:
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


def paired(y, by_seed, trees, *, draws=5000, contrasts=CONTRASTS):
    """Average probabilities first. Keep both D's pooled and horizon-active tree intervals."""
    require(y.shape[0]==len(trees) and trees.ndim==1 and trees.dtype.kind in "iu"
            and np.isin(trees,range(1,11)).all(),"bad tree assignment")
    require(type(draws) is int and draws>0,"bad draw count")
    unique = np.unique(trees)
    require(len(unique)>=2 and set(by_seed)==set(SEEDS),"expected three seeds and multiple trees")
    names = set(by_seed[SEEDS[0]])
    require(all(set(d)==names for d in by_seed.values()) and
            all({a,b}<=names for a,b in contrasts),"unpaired model sets")
    for d in by_seed.values():
        for p in d.values():
            validate(y,p)
    means = {name:np.mean([by_seed[s][name].astype(float) for s in SEEDS],axis=0)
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
            check = point[a][h]
            table.append(dict(model=a,reference=b,horizon=h+1,week=h+11,draws=draws,
                n=check["n"],missing=check["missing"],support=check["support"],
                all_trees=len(unique),trees=len(contributing),macro_f1=check["macro_f1"],
                reference_f1=point[b][h]["macro_f1"],delta_macro_f1=delta,**ref,
                active=sens,stable_interval=bool(len(contributing)>=2 and sens["valid"]>=.9*draws),
                seed_delta=[difference(per_seed[s]) for s in SEEDS]))
    return point,table
