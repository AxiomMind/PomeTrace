"""单折划痕消融拟合核心。数据许可、特征和残差来源由调用方的读取器核验。"""
import math
import random

from .subspace import require, tree, week_number


def fit_fold(head_cls, origins, labels, read, *, approvals, variant, seed, lr, epochs):
    """Return the fitted CPU head and mean loss per epoch.

    origins maps each approved training (fruit_id, week) to its earliest
    approved three-frame window end. read(key, end) returns aligned NumPy
    patches, coordinates and a residual vector (None for no_residual).
    approvals maps each frame to its checked per-frame release permission.
    Only the full set of approved fit histories may be used in each arm.
    """
    require(variant in ("full", "no_residual", "no_scratch"), "未知消融分支")
    require(type(seed) is int and seed in (17, 29, 43), "模型种子不在计划内")
    require(type(epochs) is int and epochs > 0 and type(lr) in (int, float)
            and math.isfinite(lr) and lr > 0, "轮数和学习率须为正数")
    permitted = {key for key, r in approvals.items() if r.get("model_fit_allowed") is True}
    require(origins and set(origins) == permitted, "拟合范围为空或与逐帧许可不一致")
    for key, end in origins.items():
        fruit, week = key
        tree(fruit)
        require(type(end) is int and 3 <= end <= 10 and end - 2 <= week_number(week) <= end,
                "训练帧超出三周历史")
        permission = approvals[key]
        require((permission.get("fruit_id"), permission.get("week")) == key
                and permission.get("allowed_use") == "fit_history"
                and permission.get("validation_allowed") is False
                and all(permission.get(k) is True for k in ("approved", "quality_accepted", "time_verified",
                                                            "training_allowed", "history"))
                and (variant == "no_residual" or permission.get("residual_export_allowed") is True),
                "图像未获拟合许可或缺少质量、时序依据")
        row = labels.get(key)
        require(row and (row.get("fruit_id"), row.get("week")) == key
                and row.get("inner_role") == "development" and row.get("training_allowed") is True
                and row.get("reviewed") is True, "仅使用已审定且获准拟合的开发标签")
        require(type(row.get("stage")) is int and row["stage"] in (0, 1, 2), "病害阶段错误")
        if variant != "no_scratch":
            require(type(row.get("scratch")) is int and row["scratch"] in (0, 1), "划痕标签错误")

    import torch

    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = head_cls(variant).cpu().train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    order = sorted(origins)
    losses = []
    for _ in range(epochs):
        # Shuffle the previous epoch's permutation, starting from sorted keys once.
        rng.shuffle(order)
        total = 0.0
        for key in order:
            x, xy, r = read(key, origins[key])
            require((r is None) == (variant == "no_residual"), "消融分支与残差输入不符")
            mask = torch.ones((1, len(x)), dtype=torch.bool)
            coords = torch.from_numpy(xy)[None]
            extra = {} if r is None else dict(residual=torch.from_numpy(r)[None, :, None], residual_xy=coords)
            opt.zero_grad(set_to_none=True)
            pred = model(torch.from_numpy(x)[None], mask, coords, **extra)
            scratch = None if variant == "no_scratch" else torch.tensor([labels[key]["scratch"]])
            a, b = model.losses(pred, torch.tensor([labels[key]["stage"]]), scratch)
            loss = a if b is None else a + b
            require(torch.isfinite(loss).item(), "损失非有限")
            loss.backward()
            opt.step()
            total += loss.detach().item()
        losses.append(total / len(order))
    return model, losses
