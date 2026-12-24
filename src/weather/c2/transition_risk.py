"""Aggregate stage transitions for an already authorized retrospective panel.

The caller supplies one panel at a time. No file access or predictive use.
"""
import numpy as np

from .data import consecutive


def _risk(pairs, draws, seed):
    trees, idx = np.unique(pairs.tree.to_numpy(), return_inverse=True)
    n_trees = len(trees)
    event = (pairs.stage > pairs.stage_lag).to_numpy(int)
    result = dict(n=len(pairs), cases=int(event.sum()), trees=n_trees,
                  fruits=int(pairs.fruit.nunique()), weeks=int(pairs.week.nunique()),
                  pct=float(100*event.mean()) if len(event) else None,
                  ci_pct=None, valid=0)
    if not n_trees:
        return dict(result, reason="no eligible pair")
    if n_trees == 1:
        return dict(result, reason="one contributing tree")
    # Each selected tree retains all of its eligible pairs and all its fruits.
    totals = np.bincount(idx)
    events = np.bincount(idx, weights=event)
    weights = np.random.default_rng(seed).multinomial(n_trees, np.full(n_trees, 1/n_trees), draws)
    rates = (weights @ events) / (weights @ totals)
    return dict(result, ci_pct=(100*np.quantile(rates, [.025, .975])).tolist(), valid=draws)


def transition_risks(frame, *, draws=5000, seed=17):
    """Keep all adjacent pairs, at-risk pairs and the two starting stages separate."""
    if (type(draws) is not int or draws<=0 or type(seed) is not int or seed<0
            or frame.empty or frame.columns.duplicated().any()
            or frame[["tree","fruit","week","stage"]].isna().any().any()
            or any(frame[c].dtype.kind=="b" for c in ("tree","week","stage"))
            or not frame.week.isin(range(1,15)).all() or not frame.tree.isin(range(1,11)).all()
            or (frame.groupby("fruit").tree.nunique()!=1).any()):
        raise ValueError("Expected one complete reviewed panel with valid tree and calendar IDs")
    p = consecutive(frame)
    matrix = np.zeros((3,3), dtype=int)
    np.add.at(matrix, (p.stage_lag.to_numpy(int), p.stage.to_numpy(int)), 1)
    groups = {"all":p, "at_risk":p[p.stage_lag<2],
              "healthy":p[p.stage_lag==0], "early":p[p.stage_lag==1]}
    results = {name:_risk(rows,draws,seed) for name,rows in groups.items()}
    if (results["all"]["cases"]!=int(np.triu(matrix,1).sum())
            or any(results["at_risk"][k]!=results["healthy"][k]+results["early"][k]
                   for k in ("cases","n"))):
        raise ValueError("Inconsistent transition counts")
    return dict(draws=draws, seed=seed, matrix=matrix.tolist(),
                nonadjacent=int(len(frame)-frame.fruit.nunique()-len(p)), **results)
