"""Fixed-budget head-only continuation for a separate development run.

Supply attention pools from the matching frozen full model, fold and seed.
Only the fit partition is accepted. No holdout scores, early stopping,
probability overrides or updates to the original model.
"""
import copy

import numpy as np
import torch
from torch.nn import functional as F


def class_weights(target):
    """One weight per ordinal class from supervised slots in this fit fold."""
    known = target[target >= 0]
    if target.dtype != torch.long or (target < -1).any() or (known > 2).any():
        raise ValueError("Expected stages 0..2 or missing (-1)")
    counts = torch.bincount(known, minlength=3)
    if (counts == 0).any():
        raise ValueError("All three stages are required for class balancing")
    return known.numel() / (3 * counts.float())


def forecast_loss(logits, target, weights):
    """Weight the complete conditional NLL once per target, masking missing weeks."""
    if logits.shape != (*target.shape, 2) or weights.shape != (3,):
        raise ValueError("Invalid ordinal loss dimensions")
    if target.dtype != torch.long or ((target < -1) | (target > 2)).any():
        raise ValueError("Invalid ordinal target")
    k = torch.arange(2, device=logits.device)
    y = target.unsqueeze(-1)
    loss = F.binary_cross_entropy_with_logits(logits, (y > k).to(logits), reduction="none")
    nll = (loss * (y >= k)).sum(-1)
    return (nll * weights[target.clamp_min(0)]).sum() / (target >= 0).sum().clamp_min(1)


def refine_full(model, pool, met, origin, target, *, seed, balanced, epoch_offset=2,
                extra_epochs=10, batch_size=16, lr=0.001):
    """Train only downstream layers on fully observed three-frame fit histories."""
    n = len(pool)
    if (not n or pool.shape != (n, 3, model.lags.embedding_dim) or met.shape != (n, 3, 4)
            or origin.shape != (n,) or target.shape != (n, 4) or model.calendar is None):
        raise ValueError("Expected full model and three-frame fitting windows")
    if (origin.dtype != torch.long or ((origin < 3) | (origin >= 10)).any()
            or not torch.isfinite(pool).all() or torch.isinf(met).any()):
        raise ValueError("Invalid fit inputs")
    horizon = torch.arange(1, 5, device=origin.device)
    if ((origin[:, None] + horizon > 10) & (target >= 0)).any():
        raise ValueError("A fit target goes beyond week 10")
    if min(extra_epochs, batch_size, lr) <= 0 or epoch_offset < 0:
        raise ValueError("Invalid continuation budget")
    weights = class_weights(target)
    if not balanced:
        weights = torch.ones_like(weights)
    net = copy.deepcopy(model).train()
    for layer in (net.encode, net.attn, net.scratch, net.visible):
        layer.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    observed = torch.ones((n, 3), dtype=torch.bool, device=pool.device)
    losses = []
    pool, met = pool.detach(), met.detach()
    for epoch in range(epoch_offset, epoch_offset + extra_epochs):
        torch.manual_seed(seed + epoch)
        order = np.random.default_rng(seed + epoch).permutation(n)
        total, slots = 0., 0
        for start in range(0, n, batch_size):
            ids = order[start:start + batch_size]
            y = target[ids]
            known = int((y >= 0).sum())
            if not known:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = net.temporal_logits(pool[ids], met[ids], observed[ids], origin=origin[ids])
            loss = forecast_loss(logits, y, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite forecast loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * known
            slots += known
        losses.append(total / slots)
    return net.eval(), losses
