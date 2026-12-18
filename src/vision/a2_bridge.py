"""单折 FeatureStore 到 A2 分期头的只读接口。"""
from itertools import islice

import numpy as np

from .a2_train import collate


def feature_reader(store):
    """供 fit_fold(..., load_features=feature_reader(store)) 使用。"""
    index = {(e["fruit_id"], e["week"]): (e["role"], e["is_pilot"])
             for e in store.entries if e["status"] == "ready"}

    def read(row):
        fruit, week = row.get("fruit_id"), row.get("week")
        if (type(row.get("fold")) is not int or row["fold"] != store.fold
                or type(row.get("cutoff")) is not int or row["cutoff"] != store.cutoff
                or type(row.get("is_pilot")) is not bool
                or not isinstance(fruit, str) or not isinstance(week, str)
                or index.get((fruit, week)) != (row.get("role"), row["is_pilot"])
                or ("key" in row and row["key"] != f"{week}__{fruit}")):
            raise ValueError("折号、截止周、样本键、角色或试标标记与可用缓存不匹配")
        import torch
        data = store.load(fruit, week, role=row["role"])
        # 与 FeatureStore.history 一样，按视图、行、列依次取出有效格点。
        views, cells = np.nonzero(data["valid"])
        return dict(patches=torch.from_numpy(data["patches"][views, cells]),
                    valid=torch.ones(len(views), dtype=torch.bool),
                    view_id=torch.from_numpy(views.astype(np.int64, copy=False)),
                    global_cls=torch.from_numpy(data["global_cls"]))

    return read


def check_forward(store, *, batch_size=4, device="cpu", role="train"):
    """用未训练的四个分期头检查一批缓存。只返回数量和接口检查状态。"""
    if type(batch_size) is not int or batch_size < 1 or role not in ("train", "eval"):
        raise ValueError("批大小或角色无效")
    ready = (e for e in store.entries if e["status"] == "ready" and e["role"] == role)
    entries = list(islice(ready, batch_size))
    if not entries:
        raise ValueError("指定角色没有可读取的缓存")

    import torch
    from .a2_models import A2Model, METHODS

    read = feature_reader(store)
    samples = [read(dict(fold=store.fold, cutoff=store.cutoff, role=role,
                         fruit_id=e["fruit_id"], week=e["week"], is_pilot=e["is_pilot"]))
               for e in entries]
    batch = {k: v.to(device) for k, v in collate(samples).items()}
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        for name in METHODS:
            model = A2Model(name).to(device).eval()
            prob = model(**batch)["prob"]
            if (prob.shape != (len(entries), 3) or not torch.isfinite(prob).all()
                    or (prob < 0).any() or (prob > 1).any()
                    or not torch.allclose(prob.sum(-1), torch.ones_like(prob[:, 0]), atol=1e-6)):
                raise ValueError(f"{name} 三类概率校验失败")
    return dict(batch_size=len(entries), valid_patches=int(batch["valid"].sum()),
                methods=list(METHODS), probabilities_valid=True, trained=False)
