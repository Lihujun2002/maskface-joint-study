from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MaskAdapter(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.residual = nn.Sequential(nn.Linear(512, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 512))
        self.mask_head = nn.Linear(512, 1)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, features):
        logits = self.mask_head(features).squeeze(-1)
        gate = logits.sigmoid().unsqueeze(-1)
        corrected = F.normalize(features + gate * self.residual(features), dim=-1)
        return corrected, logits


def restore_adapter(cfg, data=None):
    path = cfg["paths"]["checkpoint"]
    if not path.exists():
        raise FileNotFoundError("缺少轻量模型，请先运行 python -m maskface train。")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if data is not None:
        for key in ["manifest_sha256", "weights_sha256"]:
            if saved[key] != str(data[key]):
                raise ValueError("模型与当前数据或人脸权重不匹配，请重新训练。")
    model = MaskAdapter(saved["hidden_dim"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved
