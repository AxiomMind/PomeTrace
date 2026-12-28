"""实验组件，不含预训练权重、分割前端、标注或已拟合参数。直接运行仅作合成张量测试。"""
import torch
from torch import nn
from torch.nn import functional as F


def fit_normal_space(patches, rank=16):
    """仅传入当前训练折中经过复核的健康果皮特征 [n, d]，应平衡取样各果实。"""
    if patches.ndim != 2 or not 0 < rank < min(patches.shape):
        raise ValueError("PCA rank must be below both n and d")
    x = F.normalize(patches.detach().float(), dim=-1)
    mean = x.mean(0)
    # 限制每次拟合的健康块数量，避免对整个图像库做 SVD。
    axes = torch.linalg.svd(x - mean, full_matrices=False).Vh[:rank]
    return mean, axes


def residual(patches, space):
    """借鉴 SubspaceAD 的投影残差。输出异常强度，不直接判病。"""
    mean, axes = space
    x = F.normalize(patches.float(), dim=-1) - mean
    return (x - (x @ axes.T) @ axes).norm(dim=-1, keepdim=True)


def ordinal_prob(logits):
    """依次表示 P(已初发或更严重) 和 P(发病|已初发或更严重)。"""
    a, b = logits.sigmoid().unbind(-1)
    return torch.stack([1 - a, a * (1 - b), a * b], dim=-1)


def ordinal_loss(logits, labels):
    """有序条件似然。标签 -1 表示暂无真值或不允许用作训练目标。"""
    known = labels >= 0
    if (labels[known] > 2).any():
        raise ValueError('stage must be 0/1/2, or -1 if unknown')
    thresholds = torch.arange(2,device=labels.device)
    y = labels.unsqueeze(-1)
    loss = F.binary_cross_entropy_with_logits(logits, (y > thresholds).to(logits), reduction='none')
    return (loss * (y >= thresholds)).sum() / known.sum().clamp_min(1)


class ForecastHead(nn.Module):
    """DINO 局部特征+可选异常残差 → 双路注意力聚合 → 天气门控 → 四个跨度查询。

    patch [B,T,K,P] 有效果皮块，P 包含异常分数。keep [B,T,K] 为有效块。
    met [B,T,F] 为仅按训练集标准化的观测值，可用 NaN 表示缺测。
    observed [B,T] 指当周是否有图，固定周网格右对齐。末周必须可见。
    只能传入截至预测起点的窗口。网络不会用未来天气、未观测图或历史人工阶段作输入。
    """
    def __init__(self, patch_dim, met_dim=4, width=32, max_len=10, *, calendar=False):
        super().__init__()
        self.encode = nn.Sequential(nn.LayerNorm(patch_dim), nn.Linear(patch_dim, width), nn.GELU())
        self.attn = nn.Linear(width, 2)
        self.scratch = nn.Linear(width, 1)
        self.visible = nn.Linear(width, 2)
        self.met = nn.Sequential(nn.Linear(2 * met_dim, width), nn.GELU())
        self.gate = nn.Linear(width * 2, width)
        self.lags = nn.Embedding(max_len, width)
        self.horizons = nn.Embedding(4, width)
        self.cross = nn.MultiheadAttention(width, 2, batch_first=True)
        self.predict = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                     nn.Dropout(0.15), nn.Linear(width, 2))
        # A continuous covariate permits week 10 even though training ends at origin 9.
        self.calendar = nn.Linear(1, width, bias=False) if calendar else None

    def forward(self, patch, keep, met, observed, use_weather=True, *, origin=None):
        b, t, _, _ = patch.shape
        if t > self.lags.num_embeddings or not observed[:, -1].all():
            raise ValueError('invalid length or missing origin image')
        keep = keep & observed.unsqueeze(-1)
        if (keep.any(-1) != observed).any():
            raise ValueError('an observed image needs at least one valid patch')
        v = self.encode(patch.masked_fill(~keep.unsqueeze(-1), 0))
        score = self.attn(v).masked_fill(~keep.unsqueeze(-1), torch.finfo(v.dtype).min)
        weights = score.softmax(dim=2) * keep.unsqueeze(-1)
        local = torch.einsum('btka,btkd->btad', weights, v)
        disease, scratch = local.unbind(dim=2)
        raw = self.temporal_logits(disease, met, observed, use_weather, origin=origin)
        return dict(forecast_logits=raw, prob=ordinal_prob(raw),
                    stage_logits=self.visible(disease), scratch_logits=self.scratch(scratch).squeeze(-1),
                    patch_weights=weights)

    def temporal_logits(self, disease, met, observed, use_weather=True, *, origin=None):
        """Forecast from the disease attention pool with the visual encoder frozen."""
        b, t, _ = disease.shape
        if t > self.lags.num_embeddings or observed.shape != (b, t) or not observed[:, -1].all():
            raise ValueError("Invalid pooled history")
        z = disease
        if self.calendar is not None:
            if origin is None or origin.shape != (b,) or not ((origin >= 3) & (origin <= 10)).all():
                raise ValueError("expected one valid origin per sample")
            z = z + self.calendar((origin.float()[:, None, None] - 6) / 3)
        if use_weather:
            mask = torch.isfinite(met)
            h = self.met(torch.cat([met.masked_fill(~mask, 0), mask.to(met)], dim=-1))
            gate = self.gate(torch.cat([z, h], dim=-1)).sigmoid()
            z = z + gate * h * mask.any(dim=-1,keepdim=True)
        age = torch.arange(t-1,-1,-1,device=disease.device)
        memory = z + self.lags(age)
        q = self.horizons.weight.unsqueeze(0).expand(b,-1,-1) + z[:, -1:]
        summary, _ = self.cross(q, memory, memory, key_padding_mask=~observed, need_weights=False)
        return self.predict(summary + q)


def joint_loss(out, future, stage, scratch, observed):
    """起点后的四个阶段 [B,4]，历史分期和划痕 [B,T]。缺标签填 -1。"""
    target = stage.masked_fill(~observed, -1)
    use = (scratch >= 0) & observed
    binary = F.binary_cross_entropy_with_logits(out['scratch_logits'],scratch.clamp_min(0).float(),reduction='none')
    return (ordinal_loss(out['forecast_logits'],future)
            + 0.5 * ordinal_loss(out['stage_logits'], target)
            + 0.5 * (binary * use).sum() / use.sum().clamp_min(1))


if __name__ == '__main__':
    torch.manual_seed(17)
    x = torch.randn(3,3,12,1024)
    space = fit_normal_space(torch.randn(48,1024), rank=8)
    patches = torch.cat([x,residual(x,space)],dim=-1)
    obs = torch.tensor([[1,1,1],[1,0,1],[0,1,1]],dtype=torch.bool)
    keep = obs.unsqueeze(-1).expand(-1,-1,12).clone()
    keep[:,:,0] = False
    weather = torch.randn(3,3,4)
    weather[0,0,1] = float('nan')
    model = ForecastHead(1025)
    model.eval()
    out = model(patches,keep,weather,obs)
    p = out['prob']
    assert p.shape == (3,4,3) and (p >= 0).all()
    torch.testing.assert_close(p.sum(-1),torch.ones(3,4))
    changed = patches.clone()
    changed[~keep] = 100
    torch.testing.assert_close(p,model(changed,keep,weather,obs)['prob'])
    off = model(patches,keep,weather,obs,use_weather=False)['prob']
    torch.testing.assert_close(off,model(patches,keep,torch.full_like(weather,float('nan')),obs)['prob'])
    model.train()
    out = model(patches,keep,weather,obs)
    loss = joint_loss(out,torch.tensor([[0,1,2,-1],[1,2,-1,-1],[2,2,2,2]]),
                      torch.tensor([[0,0,1],[1,-1,1],[-1,1,2]]),torch.tensor([[0,0,1],[1,-1,0],[-1,0,0]]),obs)
    loss.backward()
    assert torch.isfinite(loss) and all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())
    print('Synthetic checks passed. Output',tuple(p.shape),'trainable parameters',sum(v.numel() for v in model.parameters()))
