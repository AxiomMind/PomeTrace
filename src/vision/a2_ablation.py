"""Synthetic integration interface for B3. No cache, labels or training entry point."""
import torch
from torch import nn
from torch.nn import functional as F

from .a2_models import A2Model, DIM, INTS

FLAGS = {"full": (True, True), "no_residual": (False, True), "no_scratch": (True, False)}


class AblationHead(nn.Module):
    """Same multi-scale MIL and stage head for all variants."""

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        use_residual, use_scratch = FLAGS[variant]
        self.stage = A2Model("A2-4")
        self.scratch = nn.Linear(DIM, 1) if use_scratch else None
        self.residual = nn.Linear(1, DIM, bias=False) if use_residual else None

    def forward(self, patches, valid, xy, *, residual=None, residual_xy=None):
        if (patches.ndim != 3 or patches.shape[-1] != DIM or valid.dtype != torch.bool
                or valid.shape != patches.shape[:2] or xy.shape != (*valid.shape, 4)
                or not torch.isfinite(xy[valid]).all()):
            raise ValueError("Expected aligned patches and [view, cell, x, y]")
        ids = xy[valid][:, :2]
        if ((ids != ids.long()).any() or (ids < 0).any()
                or (ids[:, 0] >= 5).any() or (ids[:, 1] >= 1024).any()):
            raise ValueError("Invalid view or patch index")
        x = patches.float().masked_fill(~valid.unsqueeze(-1), 0)
        if self.residual is None:
            if residual is not None or residual_xy is not None:
                raise ValueError("no_residual must not receive B2 data")
        else:
            if (residual is None or residual_xy is None or residual.shape != (*valid.shape, 1)
                    or residual_xy.shape != xy.shape or not torch.equal(residual_xy[valid], xy[valid])
                    or not torch.isfinite(residual[valid]).all() or (residual[valid] < 0).any()):
                raise ValueError("Missing, invalid or misaligned residuals")
            x = x + self.residual(residual.float().masked_fill(~valid.unsqueeze(-1), 0))
        out = self.stage(x, valid, xy[..., 0].long(), x.new_zeros((len(x), DIM)))
        scratch = None
        if self.scratch is not None:
            pooled = torch.bmm(out["attention"].unsqueeze(1), x).squeeze(1)
            scratch = self.scratch(pooled).squeeze(-1)
        return dict(**out, scratch_logits=scratch)

    def losses(self, out, stage, scratch=None):
        stage_loss = self.stage.loss(out["logits"], stage)
        if self.scratch is None:
            if scratch is not None or out["scratch_logits"] is not None:
                raise ValueError("no_scratch must not receive scratch supervision")
            return stage_loss, None
        logits = out["scratch_logits"]
        if (scratch is None or scratch.shape != logits.shape or scratch.dtype not in INTS
                or ((scratch.long() < -1) | (scratch.long() > 1)).any()):
            raise ValueError("Expected scratch labels -1, 0 or 1")
        observed = scratch != -1
        loss = (F.binary_cross_entropy_with_logits(logits[observed], scratch[observed].float())
                if observed.any() else logits[observed].sum())
        return stage_loss, loss

    def fields(self, out, *, threshold=None):
        """Caller supplies the threshold. Do not fit it on evaluation data."""
        result = out["scratch_logits"]
        if self.scratch is None:
            if threshold is not None or result is not None:
                raise ValueError("Unexpected scratch output")
            scratch = [None] * len(out["prob"])
        else:
            if (type(threshold) not in (int, float) or not 0 <= threshold <= 1
                    or not torch.isfinite(result).all()):
                raise ValueError("Provide a fixed threshold and finite logits")
            scratch = (result.sigmoid() >= threshold).long().tolist()
        return [dict(stage=s, scratch=t) for s, t in
                zip(out["prob"].argmax(-1).tolist(), scratch, strict=True)]
