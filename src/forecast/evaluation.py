"""Four-horizon controls and scoring. Missing truth is -1, undefined metrics are None."""
import numpy as np

from .protocol import week


def _probabilities(values, shape):
    p = np.asarray(values, dtype=float)
    if (p.shape != shape or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=-1), 1.0, atol=1e-5)):
        raise ValueError(f"Expected normalized probabilities of shape {shape}")
    return p


def persistence(current):
    """Repeat a fold-safe visual estimate, never a human label."""
    p = _probabilities(current, (len(current), 3))
    return np.repeat(p[:, None, :], 4, axis=1)


def _design(weeks):
    return np.stack([np.ones_like(weeks), (weeks - 7) / 3], axis=-1)


def _softmax(logits):
    z = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def fit_week_only(fit, stages):
    """Regularized multinomial trend. A repeated target counts just once."""
    keys = set()
    for row in fit:
        origin = int(row["origin"][-2:])
        if not 3 <= origin < 10 or len(row["target_weeks"]) != 4:
            raise ValueError("Expected training origins only")
        for h, w in enumerate(row["target_weeks"], 1):
            if w is None:
                continue
            if w != week(origin+h) or origin+h > 10:
                raise ValueError("Training cannot access future labels")
            keys.add((row["fruit_id"], w))
    samples = [(int(w[-2:]), stages.get((k, w), -1)) for k, w in sorted(keys)]
    if any(y not in (-1, 0, 1, 2) for _, y in samples):
        raise ValueError("Invalid training stage")
    known = [(t, int(y)) for t, y in samples if y != -1]
    if not known:
        raise ValueError("No reviewed training targets")
    ts, ys = np.array(known).T
    x, one_hot = _design(ts), np.eye(3)[ys]
    weights = np.zeros((2, 3))
    for _ in range(500):
        grad = x.T @ (_softmax(x @ weights) - one_hot) / len(ys)
        weights -= 0.5 * (grad + 0.01 * weights)
    return weights


def week_only(weights, origins):
    """Only origin week and horizon are available at inference."""
    t = np.asarray(origins)
    if t.ndim != 1 or not np.isin(t, range(3, 11)).all():
        raise ValueError("Origin weeks must be integers from 3 to 10")
    return _softmax(_design(t[:, None] + np.arange(1, 5)) @ weights)


def score_horizons(truth, probabilities):
    y = np.asarray(truth)
    if y.ndim != 2 or y.shape[1] != 4 or not np.isin(y, [-1, 0, 1, 2]).all():
        raise ValueError("Expected [N,4] stages in {-1,0,1,2}")
    pred = _probabilities(probabilities, (*y.shape, 3)).argmax(axis=-1)
    scores = []
    for step, (actual, guess) in enumerate(zip(y.astype(int).T, pred.T), 1):
        valid = actual != -1
        a, b = actual[valid], guess[valid]
        cm = np.bincount(3*a + b, minlength=9).reshape(3, 3)
        support = cm.sum(axis=1)
        f1 = [float(2*cm[c,c] / (support[c]+cm[:,c].sum())) if support[c] else None
              for c in range(3)]
        scores.append(dict(
            horizon=step, n=len(a), missing=len(y)-len(a), support=support.tolist(),
            confusion=cm.tolist(), class_f1=f1,
            macro_f1=float(np.mean(f1)) if all(support) else None,
            onset_recall=float(cm[1,1]/support[1]) if support[1] else None,
            stage_mae=float(np.abs(a-b).mean()) if len(a) else None))
    return scores
