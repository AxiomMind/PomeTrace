"""Exploratory worsening risks within (response week, previous stage) strata.

Pure calculation on an already approved retrospective frame or a synthetic one.
No label, forecast or file access. All outputs are aggregate statistics.
"""
from math import comb

import numpy as np

from .data import FIELDS, consecutive


def _valid_probability(active):
    """Exact probability that a tree resample has a nonconstant stratum.

    With at most ten trees, enumerate the sets of trees drawn, irrespective
    of multiplicity. The number of draws with exactly a given set of size k
    is the count of onto maps from T draws to k elements.
    """
    trees = len(active)
    k = np.arange(1 << trees)[:, None]
    present = (k >> np.arange(trees)) & 1
    possible = ((present @ active) * present).sum(1) > 0
    ways = np.array([sum((-1)**(i-j)*comb(i,j)*j**trees for j in range(i+1))
                     for i in range(trees+1)], dtype=np.int64)
    return int(ways[present[possible].sum(1)].sum()) / trees**trees


def _range(x):
    valid = x[np.isfinite(x)]
    return dict(attempted=len(x), valid=len(valid),
                bounds=[float(valid.min()), float(valid.max())] if len(valid) else None)


def _estimate(p, x, *, continuous, calendar, draws, seed):
    """Slope with stratum intercepts. For binary x this is an overlap-weighted RD."""
    if p.empty:
        return dict(eligible=0, reason="no eligible adjacent pairs")
    trees, indices = np.unique(p.tree.to_numpy(), return_inverse=True)
    nt = len(trees)
    week = p.week.to_numpy(int)
    previous = p.stage_lag.to_numpy(int)
    y = (p.stage.to_numpy() > previous).astype(float)
    strata, membership = np.unique(week*2+previous, return_inverse=True)
    # Per stratum, sum (x_i-x_j)*(y_i-y_j) and (x_i-x_j)^2 over i<j.
    # Dividing these sums by the stratum size yields the centered cross-
    # product and sum of squares. The same identity holds with tree counts.
    sizes = np.zeros((nt, len(strata)))
    products = np.zeros((2, nt*nt, len(strata)))
    np.add.at(sizes, (indices, membership), 1)
    for h in range(len(strata)):
        ix = np.flatnonzero(membership == h)
        i, j = np.triu_indices(len(ix), 1)
        a, b = ix[i], ix[j]
        diff = x[a] - x[b]
        pos = nt*indices[a] + indices[b]
        np.add.at(products[0, :, h], pos, diff*(y[a]-y[b]))
        np.add.at(products[1, :, h], pos, diff*diff)
    varied = products[1].sum(0) > 0
    if not varied.any():
        return dict(eligible=len(p), total_strata=len(strata), supported=0,
                    reason="no within-stratum variation")
    included = varied[membership]
    support = p.loc[included]
    contributing = int(support.tree.nunique())
    nw = int(support.week.nunique())

    rng = np.random.default_rng(seed)
    sample = rng.multinomial(nt, np.full(nt, 1/nt), draws)
    weights = np.vstack([np.ones(nt), sample, 1-np.eye(nt)])
    pair_weights = (weights[:, :, None]*weights[:, None, :]).reshape(len(weights), -1)
    # Empty strata have zero numerator and denominator and contribute zero.
    mass = np.maximum(weights @ sizes, 1)
    numerator = (pair_weights @ products[0])/mass
    denom = (pair_weights @ products[1])/mass
    by_week = strata//2
    keep = np.array([~np.isin(by_week, (t,t+1)) for t in calendar])
    scale = float(np.sqrt(denom[0].sum()/len(support))) if continuous else 1.
    num = np.r_[numerator.sum(1), keep @ numerator[0]]
    den = np.r_[denom.sum(1), keep @ denom[0]]
    stats = np.divide(100*scale*num, den, out=np.full_like(den, np.nan), where=den>0)
    boot = stats[1:draws+1]
    valid = boot[np.isfinite(boot)]
    if contributing < 2:
        reason = "one contributing tree"
    elif nw < 2:
        reason = "one contributing week"
    elif len(valid) < .9*draws:
        reason = "low valid fraction"
    else:
        reason = None
    probability = _valid_probability((products[1].sum(1)>0).reshape(nt,nt))
    return dict(eligible=len(p), sampled_trees=nt, total_strata=len(strata),
                supported=int(varied.sum()), n=len(support), events=int(y[included].sum()),
                trees=contributing, fruits=int(support.fruit.nunique()), weeks=nw,
                scale=scale, estimate_pp=float(stats[0]), valid=len(valid),
                valid_probability=probability, interval_reason=reason,
                ci95_pp=np.quantile(valid,[.025,.975]).tolist() if reason is None else None,
                max_week_share=float(np.bincount(by_week,weights=denom[0]).max()/den[0]),
                omit_tree=_range(stats[draws+1:draws+1+nt]), omit_week=_range(stats[draws+1+nt:]))


def stratified(frame, *, draws=5000, seed=17):
    """Make eight matched estimates. No reference to a fixed number of fruits or trees.

    Binary group cutpoints and pooled within-stratum SDs are held fixed for
    resampling and deletions. For cross-sample continuous comparisons, scale
    estimates and interval endpoints by the reference SD / reported scale.
    """
    if (type(draws) is not int or draws<=0 or type(seed) is not int or seed<0
            or frame.empty or frame.columns.duplicated().any()
            or frame[["fruit","week","tree","stage"]].isna().any().any()
            or not frame.week.isin(range(1,15)).all()
            or not frame.tree.isin(range(1,11)).all()
            or (frame.groupby("fruit").tree.nunique()!=1).any()
            or any(not np.isfinite(frame[f].dropna().to_numpy(float)).all() for f in FIELDS)):
        raise ValueError("Invalid retrospective panel or resampling parameters")
    pairs = consecutive(frame)
    calendar = sorted(map(int,frame.week.unique()))
    terms = {}
    for f in FIELDS:
        p = pairs.loc[pairs.stage_lag<2].dropna(subset=[f,f+"_lag"])
        for mode,col in (("now",f),("lag",f+"_lag")):
            x = p[col].to_numpy(float)
            cut = float(np.median(x)) if len(x) else None
            group = (x>cut).astype(float) if len(x) else x
            opts = dict(calendar=calendar, draws=draws, seed=seed)
            terms[f+"/"+mode] = dict(cut=cut,
                grouped=_estimate(p,group,continuous=False,**opts),
                continuous=_estimate(p,x,continuous=True,**opts))
    return dict(draws=draws, seed=seed, calendar=calendar, terms=terms)
