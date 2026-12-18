"""Run the D1 audit with private protocol files and synthetic visual inputs."""
import json

import numpy as np

from .evaluation import fit_week_only, persistence, score_horizons, week_only
from .protocol import (ROOT, load_protocol, read_rows, split_fold, target_matrix,
                       weather_batches, weather_index, week)

SEEDS = (17, 29, 43)


def evaluate_controls(fit, holdout, training_stages, estimates, scoring_stages):
    """Score paired controls for one outer fold. Estimates must come from held-out trees."""
    if {r["tree"] for r in fit} & {r["tree"] for r in holdout}:
        raise ValueError("Tree overlap in baseline evaluation")
    keys = [(r["fruit_id"], r["origin"]) for r in holdout]
    visual = persistence([estimates[key] for key in keys])
    weights = fit_week_only(fit, training_stages)
    calendar = week_only(weights, [int(w[-2:]) for _, w in keys])
    truth = target_matrix(holdout, scoring_stages)
    return {name: score_horizons(truth, prob)
            for name, prob in (("persistence", visual), ("week_only", calendar))}


def check_forecast(fit, holdout, weather, perturbed, seed):
    import torch
    from .research_head import ForecastHead, ordinal_prob

    torch.manual_seed(seed)
    before = weather_batches(fit, holdout, weather)
    after = weather_batches(fit, holdout, perturbed)
    for a, b in zip(before, after):
        np.testing.assert_array_equal(a, b)
    input_delta = max(float(np.nanmax(np.abs(a-b))) for a, b in zip(before, after))
    model = ForecastHead(1025).eval()
    n = len(holdout)
    patch = torch.randn(n, 3, 4, 1025)
    keep = torch.ones(n, 3, 4, dtype=torch.bool)
    keep[:, :, -1] = False

    @torch.inference_mode()
    def predict(met):
        output = model(patch, keep, torch.from_numpy(met), keep.any(-1))
        return output["prob"], ordinal_prob(output["stage_logits"][:, -1])

    probs, current = predict(before[1])
    other, _ = predict(after[1])
    torch.testing.assert_close(probs, other, rtol=0, atol=0)
    if probs.shape != (n, 4, 3) or not torch.isfinite(probs).all():
        raise ValueError("Invalid forecast")
    torch.testing.assert_close(probs.sum(-1), torch.ones(n, 4))

    # Positive control: a disabled weather path must not pass the negative test.
    changed = before[1].copy()
    changed[:, -1, 0] += 2
    responsive = (predict(changed)[0] != probs).any(dim=-1).any(dim=-1).sum().item()
    if not responsive:
        raise ValueError("Historical temperature has no effect on the probe")
    return current.numpy(), responsive, input_delta, (probs-other).abs().max().item()


def audit():
    import torch
    torch.set_num_threads(1)
    groups, train, test, targets = load_protocol()
    weather = weather_index(read_rows(ROOT / "local/weather_all.jsonl"))
    perturbed = dict(weather)
    future = {week(i) for i in range(11, 15)}
    for key in weather:
        if key[1] in future:
            perturbed[key] = [1e6, -1e6, 1e6, -1e6]
    affected = sum(k[1] in future for k in weather)
    if {w for _, w in weather if w in future} != future:
        raise ValueError("Future weather perturbation requires all four weeks")

    deltas = []
    report = dict(training_origins=len(train), backtest_origins=len(test),
                  external_keys=len(targets), perturbed_rows=affected, folds=[], seeds=SEEDS)
    for fold, trees in enumerate(groups, 1):
        fit, held = split_fold(train, test, fold)
        responsive = []
        for seed in SEEDS:
            current, n, dx, dp = check_forecast(fit, held, weather, perturbed, seed)
            responsive.append(n)
            deltas.append((dx, dp))
        estimates = {(r["fruit_id"], r["origin"]): p for r, p in zip(held, current)}

        # Exercise both scoring paths with fixtures only. No private stages are read.
        def mock_labels(rows):
            return {(r["fruit_id"], w): (r["tree"] + int(w[-2:])) % 3
                    for r in rows for w in r["target_weeks"] if w}

        controls = evaluate_controls(fit, held, mock_labels(fit), estimates, mock_labels(held))
        counts = [sum(w is not None for w in step) for step in zip(*(r["target_weeks"] for r in held))]
        for scores in controls.values():
            if [s["n"] for s in scores] != counts:
                raise ValueError("Score denominators do not match the protocol")
        report["folds"].append(dict(fold=fold, trees=trees, fit=len(fit), held=len(held),
                                    targets=counts, responsive=responsive))
    report.update(max_abs_input_change=max(x for x, _ in deltas),
                  max_abs_prediction_change=max(p for _, p in deltas),
                  controls_checked=len(controls))
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
