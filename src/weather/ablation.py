"""Fixed, paired ablations of the ten D2 arms. Aggregate projections only."""
import numpy as np

from .gain import SEEDS, VARIANTS, _bootstrap, _ci, require, scores, validate

# A-B compares model A with its control B. The four-arm term is (A-B)-(C-D).
# The residual package includes auxiliary scratch supervision. It is not a
# one-variable perturbation of the residual itself.
EFFECTS = (
    ("weather", ("weather", "calendar")),
    ("within_week", ("weather", "weather_shuffle")),
    ("shuffled_vs_calendar", ("weather_shuffle", "calendar")),
    ("weather_with_defects", ("full", "defects")),
    ("defects", ("defects", "calendar")),
    ("defects_with_weather", ("full", "weather")),
    ("weather_by_defects", ("full", "defects", "weather", "calendar")),
    ("calendar", ("calendar", "history")),
    ("history", ("history", "last")),
    ("order", ("history", "order_shuffle")),
    ("vs_week_only", ("calendar", "week_only")),
    ("vs_persistence", ("last", "persistence")),
)


def effect(values):
    if any(v is None for v in values):
        return None
    a, b, *second = values
    return (a-b)-(second[0]-second[1]) if second else a-b


def ablations(y, by_seed, trees, *, draws=5000):
    """One ensemble, shared bootstrap draws, no stacking of seeds or folds.

    Pooling includes all held trees for comparison with D. Active intervals
    resample only trees contributing outcomes at that horizon. With one
    effective tree the point estimate remains descriptive and both CIs are
    suppressed. Missing classes invalidate the entire paired draw.
    """
    require(type(draws) is int and draws > 0, "Invalid bootstrap count")
    require(trees.shape == (len(y),) and trees.dtype.kind in "iu"
            and np.isin(trees, range(1,11)).all() and len(np.unique(trees)) >= 2,
            "Unpaired tree identifiers")
    require(set(by_seed) == set(SEEDS) and all(set(m) == set(VARIANTS) for m in by_seed.values()),
            "All seeds and ten arms are required")
    for models in by_seed.values():
        for p in models.values():
            validate(y, p)
    means = {name:np.mean([by_seed[s][name].astype(float) for s in SEEDS], axis=0)
             for name in VARIANTS}
    point = {name:scores(y, p) for name, p in means.items()}
    one = {s:{name:scores(y, p) for name, p in by_seed[s].items()} for s in SEEDS}
    unique = np.unique(trees)
    pooled = _bootstrap(y, means, trees, unique, draws)
    output = []
    for h in range(4):
        active = np.unique(trees[y[:, h] >= 0])
        n = len(active)
        restricted = pooled if n == len(unique) else _bootstrap(y, means, trees, active, draws)
        ref = point["calendar"][h]
        for name, arms in EFFECTS:
            def estimate(m):
                return effect([m[v][h]["macro_f1"] for v in arms])

            def interval(samples):
                if n < 2:
                    return dict(valid=0, lo95=None, hi95=None)
                # Subtract inside each draw, including the full 2-by-2 contrast.
                return _ci(effect([samples[v][:,h] for v in arms]), delta)

            delta = estimate(point)
            ci, alt = interval(pooled), interval(restricted)
            if delta is None:
                state = "missing_class"
            elif n < 2:
                state = "one_tree"
            elif min(ci["valid"], alt["valid"]) < .9*draws:
                state = "low_valid_fraction"
            else:
                state = "report_interval"
            output.append(dict(effect=name, horizon=h+1, week=h+11, n=ref["n"],
                               missing=ref["missing"], trees=n, all_trees=len(unique),
                               n0=ref["support"][0], n1=ref["support"][1], n2=ref["support"][2],
                               **dict(zip("abcd", [*arms]+[None]*(4-len(arms)))),
                               delta_macro_f1=delta, draws=draws, **ci,
                               active_valid=alt["valid"], active_lo95=alt["lo95"],
                               active_hi95=alt["hi95"], state=state,
                               **{f"delta_seed{s}":estimate(one[s]) for s in SEEDS}))
    return output
