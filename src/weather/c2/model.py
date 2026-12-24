"""One PyMC graph reused for matched panel designs. Each NUTS fit starts afresh."""
import arviz as az
import numpy as np
import nutpie
import pymc as pm
import pytensor.tensor as pt

from .data import design


def inputs(p, x):
    # Zero columns have independent, prior-only coefficients; omit them from output.
    if (x.ndim != 2 or x.shape[0] != len(p) or not 1 <= x.shape[1] <= 4
            or not np.isfinite(x).all()):
        raise ValueError("设计矩阵形状或取值错误")
    if p.empty or not p.tree.isin(range(1,11)).all() or p.tree.nunique() > 10:
        raise ValueError("面板为空或超过 10 棵协议树")
    if not p.stage.isin([0, 1, 2]).all() or not p.stage_lag.isin([0, 1, 2]).all():
        raise ValueError("阶段编码错误，不能截断为整数")
    if p.fruit.isna().any() or p.tree.isna().any() or (p.groupby("fruit").tree.nunique() != 1).any():
        raise ValueError("果实与树必须严格嵌套")
    return dict(X=np.pad(x, ((0, 0), (0, 4-x.shape[1]))),
                ti=np.unique(p.tree, return_inverse=True)[1].astype("int32"),
                fi=np.unique(p.fruit, return_inverse=True)[1].astype("int32"),
                y=p.stage.to_numpy(dtype="int32"))


def compile_model(p):
    arrays = inputs(p, np.zeros((len(p), 4)))
    # Preserve the 20-fruit pilot graph. A larger panel needs one index per fruit.
    capacity = max(20, p.fruit.nunique())
    with pm.Model() as model:
        data = {name: pm.Data(name, v) for name, v in arrays.items()}
        beta = pm.Normal("beta", 0, .75, shape=4)
        # Noncentred intercepts. Fruit IDs already contain the tree number.
        tree = pm.HalfNormal("sd_tree", .5) * pm.Normal("z_tree", 0, 1, shape=10)
        fruit = pm.HalfNormal("sd_fruit", .5) * pm.Normal("z_fruit", 0, 1, shape=capacity)
        eta = pt.dot(data["X"], beta) + tree[data["ti"]] + fruit[data["fi"]]
        mid = pm.Normal("mid", 0, 1.5)
        half = pm.LogNormal("half", 0, .5)
        cuts = pt.stack([mid-half, mid+half])
        pm.OrderedLogistic("stage", eta=eta, cutpoints=cuts,
                           observed=data["y"], compute_p=False)
    return nutpie.compile_pymc_model(model, freeze_model=False)


def diagnostics(samples, divergences):
    posterior = az.from_dict(posterior=samples)
    def extreme(ds, op):
        vec = np.concatenate([np.asarray(v).ravel() for v in ds.data_vars.values()])
        if not np.isfinite(vec).all():
            raise ValueError("采样诊断非有限，不能确认收敛")
        return float(op(vec))

    rhat = extreme(az.rhat(posterior), np.max)
    ess = {method: extreme(az.ess(posterior, method=method), np.min)
           for method in ("bulk", "tail")}
    return dict(rhat_max=rhat, ess_bulk_min=ess["bulk"], ess_tail_min=ess["tail"],
                divergences=divergences, passed=bool(
                    rhat < 1.01 and min(ess.values()) >= 400 and divergences == 0))


def fit(compiled, p, factor, spec, *, draws, tune, seed):
    x, cols, checks = design(p, spec, factor)
    model = compiled.with_data(**inputs(p, x))
    trace = nutpie.sample(model, seed=seed, chains=4, cores=4, tune=tune, draws=draws,
                          target_accept=.93, progress_bar=False, save_warmup=False)
    post = trace.posterior
    samples = {k: np.asarray(post[k]) for k in ("sd_tree", "sd_fruit", "mid", "half")}
    samples["beta"] = np.asarray(post["beta"])[..., :len(cols)]
    samples["z_tree"] = np.asarray(post["z_tree"])[..., :p.tree.nunique()]
    samples["z_fruit"] = np.asarray(post["z_fruit"])[..., :p.fruit.nunique()]
    samples["cut1"] = samples["mid"] - samples["half"]
    samples["cut2"] = samples["mid"] + samples["half"]
    diag = diagnostics(samples, int(np.asarray(trace.sample_stats["diverging"]).sum()))
    values = {name: samples["beta"][..., i].ravel() for i, name in enumerate(cols)}
    for k in ("sd_tree", "sd_fruit", "cut1", "cut2"):
        values[k] = samples[k].ravel()
    stats = {k: np.quantile(v, [.025, .5, .975]).tolist() for k, v in values.items()}
    return dict(spec=spec, factor=factor, seed=seed, pairs=len(p), weeks=p.week.nunique(),
                trees=p.tree.nunique(), fruits=p.fruit.nunique(), design=checks,
                diagnostic=diag, intervals=stats), values
