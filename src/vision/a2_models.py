"""A2 四个分期头。输入为冻结的 DINOv3 特征，注意力仅用于聚合。"""
import torch
from torch import nn
from torch.nn import functional as F

from src.forecast.research_head import ordinal_loss, ordinal_prob

METHODS = ("A2-1", "A2-2", "A2-3", "A2-4")
DIM = 1024
INTS = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)


def stage_loss(logits, stage):
    """按有标签样本数取均值。CORN 第二个条件损失只对阶段 1 和 2 计算。"""
    if (logits.ndim != 2 or logits.shape[1] not in (2, 3)
            or stage.shape != logits.shape[:1] or stage.dtype not in INTS
            or ((stage.long() < -1) | (stage > 2)).any()):
        raise ValueError("需要两列条件或三列分类 logits，标签为 -1/0/1/2")
    known = stage != -1
    logits, stage = logits[known], stage[known].long()
    if not stage.numel():
        return logits.sum()
    if logits.shape[1] == 2:
        return ordinal_loss(logits, stage)
    return F.cross_entropy(logits, stage)


class A2Model(nn.Module):
    """A2-1 用全果 CLS。A2-2 仅池化全果块。A2-3/4 池化全部有效块，4 用 CORN。"""
    loss = staticmethod(stage_loss)

    def __init__(self, method: str, width=64):
        super().__init__()
        if method not in METHODS:
            raise ValueError("不支持的 A2 方法")
        self.method = method
        if method != "A2-1":
            self.value = nn.Linear(DIM, width)
            self.gate = nn.Linear(DIM, width)
            self.score = nn.Linear(width, 1, bias=False)
        self.head = nn.Linear(DIM, 2 if method == "A2-4" else 3)

    def forward(self, patches, valid, view_id, global_cls):
        if (patches.ndim != 3 or patches.shape[-1] != DIM
                or valid.shape != patches.shape[:2] or valid.dtype != torch.bool
                or view_id.shape != valid.shape or view_id.dtype not in INTS
                or global_cls.shape != (patches.shape[0], DIM)):
            raise ValueError("请检查 [N,K,1024] 图块、有效掩码、视图和全果向量")
        weights = None
        if self.method == "A2-1":
            pooled = global_cls.float()
        else:
            if (valid & ((view_id < 0) | (view_id > 4))).any():
                raise ValueError("有效图块的视图编号应为 0 至 4")
            keep = valid & (view_id == 0) if self.method == "A2-2" else valid
            if not keep.any(dim=1).all():
                raise ValueError("存在没有可用果皮图块的样本")
            x = patches.float().masked_fill(~keep.unsqueeze(-1), 0)
            h = self.value(x).tanh() * self.gate(x).sigmoid()
            scores = self.score(h).squeeze(-1).masked_fill(~keep, -torch.inf)
            weights = scores.softmax(dim=1)
            pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
        logits = self.head(pooled)
        if not torch.isfinite(logits).all():
            raise ValueError("特征或分期输出出现非有限值")
        prob = ordinal_prob(logits) if self.method == "A2-4" else logits.softmax(-1)
        return {"logits": logits, "prob": prob, "attention": weights}
