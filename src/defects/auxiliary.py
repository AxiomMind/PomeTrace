"""B2 历史监督。按视觉批次同一果实顺序、同一三周网格传入已对齐的训练标签。"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AuxiliaryTargets:
    stage: np.ndarray
    scratch: np.ndarray

    @property
    def hard_negative(self):
        """单纯划痕在阶段分支保留健康负例，在划痕分支保留正例。"""
        return (self.stage == 0) & (self.scratch == 1)

    @property
    def mixed(self):
        return (self.stage > 0) & (self.scratch == 1)

    def torch_kwargs(self, device=None):
        """仅传给 research_head.joint_loss，禁止传给 ForecastHead.forward。"""
        import torch

        return {name: torch.as_tensor(value, dtype=torch.long, device=device)
                for name, value in (("stage", self.stage), ("scratch", self.scratch))}


def auxiliary_targets(stage, scratch, *, observed, stage_reviewed, scratch_reviewed):
    """构造 [B,3] 训练目标。上游先排除留出树、目标果、预留样本和超期记录。

    stage 取 0/1/2，scratch 取 0/1，缺标均填 -1。observed 对应 A2 history_valid。
    两个 reviewed 分别表示该字段已审定且准许监督。不得用已收件或初判代替审定。
    未审定、缺标、不可见均只屏蔽相应监督，不能将未知划痕当作无划痕。
    """
    # 缺失的可见性和审核标记不能授权使用对应标签。
    visible = np.ma.asarray(observed).filled(False)
    if (visible.dtype != np.bool_ or visible.ndim != 2 or visible.shape[0] == 0
            or visible.shape[1] != 3):
        raise ValueError("observed must be a nonempty [B,3] boolean array")

    def mask(values, reviewed, name, maximum):
        if not isinstance(values, np.ndarray):
            # 先查原始标量，以免 [[False, 1, 2]] 被自动提升成整数数组。
            if not isinstance(values, (list, tuple)) or any(
                not isinstance(row, (list, tuple, np.ndarray)) or np.ma.isMaskedArray(row)
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                       for v in row) for row in values
            ):
                raise ValueError(f"{name} requires integer labels, not booleans")
        labels = np.ma.asarray(values)
        approved = np.ma.asarray(reviewed).filled(False)
        if approved.dtype != np.bool_ or approved.shape != visible.shape:
            raise ValueError(f"{name}_reviewed must match observed and be boolean")
        if (labels.shape != visible.shape or labels.dtype.kind not in "iu"
                or ((labels < -1) | (labels > maximum)).filled(False).any()):
            raise ValueError(f"{name} must have shape [B,3] and integer values -1..{maximum}")
        return np.where(visible & approved, labels.astype(np.int64).filled(-1), -1)

    return AuxiliaryTargets(mask(stage, stage_reviewed, "stage", 2),
                            mask(scratch, scratch_reviewed, "scratch", 1))
