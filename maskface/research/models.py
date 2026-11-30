from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50


class ChannelAttention(nn.Module):
    """同一组可学习变换处理全局平均值与最大值，产生各通道的权重。"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(),
                                 nn.Conv2d(hidden, channels, 1, bias=False))

    def forward(self, features):
        average = features.mean(dim=(2, 3), keepdim=True)
        # Global amax supports deterministic CUDA backward; adaptive max pooling does not.
        maximum = features.amax(dim=(2, 3), keepdim=True)
        weights = torch.sigmoid(self.mlp(average) + self.mlp(maximum))
        return features * weights


class SpatialAttention(nn.Module):
    """对通道做平均与最大汇总，学习特征图不同位置的权重。"""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, features):
        pooled = torch.cat([features.mean(dim=1, keepdim=True), features.amax(dim=1, keepdim=True)], dim=1)
        return features * torch.sigmoid(self.conv(pooled))


class CBAM(nn.Sequential):
    def __init__(self, channels, variant="cbam"):
        if variant not in {"baseline", "ca", "sa", "cbam"}:
            raise ValueError(f"不支持的变体：{variant}")
        layers = []
        if variant in {"ca", "cbam"}:
            layers.append(ChannelAttention(channels))
        if variant in {"sa", "cbam"}:
            layers.append(SpatialAttention())
        super().__init__(*layers)


class FaceResNet50(nn.Module):
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.backbone = resnet50(weights=None)
        self.backbone.fc = nn.Identity()
        self.projection = nn.Linear(2048, embedding_dim, bias=False)
        self.embedding_bn = nn.BatchNorm1d(embedding_dim)
        self.after_stage3 = nn.Identity()
        self.after_stage4 = nn.Identity()
        self.frozen_backbone = False
        self.quantize_stage3 = False

    def stage3_features(self, images):
        net = self.backbone
        features = net.maxpool(net.relu(net.bn1(net.conv1(images))))
        features = net.layer2(net.layer1(features))
        return net.layer3(features)

    def from_stage3(self, features):
        net = self.backbone
        features = self.after_stage3(features)
        features = self.after_stage4(net.layer4(features))
        features = features.mean(dim=(2, 3))
        return F.normalize(self.embedding_bn(self.projection(features)), dim=1)

    def forward(self, images):
        features = self.stage3_features(images)
        if self.quantize_stage3:
            features = features.half().float()
        return self.from_stage3(features)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen_backbone:
            self.backbone.eval()  # Frozen BatchNorm statistics are part of the cache contract.
        return self


class ArcFaceHead(nn.Module):
    """训练阶段使用已知训练身份的类别标签；验证与测试不使用此分类头。"""

    def __init__(self, embedding_dim, num_classes, scale=64.0, margin=0.5):
        super().__init__()
        if num_classes < 2:
            raise ValueError("身份训练至少需要两类。")
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.cos_m, self.sin_m = math.cos(margin), math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.fallback = math.sin(math.pi - margin) * margin

    def forward(self, embeddings, labels):
        if labels.dtype != torch.long or labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
            raise ValueError("ArcFace 标签必须是与批大小一致的一维整数标签。")
        if labels.min() < 0 or labels.max() >= self.weight.shape[0]:
            raise ValueError("ArcFace 分类头只能接收训练身份编号，不能接收未见过的验证身份。")
        # Angular operations remain float32 even under mixed-precision training.
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            cosine = F.linear(F.normalize(embeddings.float()), F.normalize(self.weight.float())).clamp(-1 + 1e-7, 1 - 1e-7)
            sine = torch.sqrt((1.0 - cosine.square()).clamp_min(0))
            phi = cosine * self.cos_m - sine * self.sin_m
            phi = torch.where(cosine > self.threshold, phi, cosine - self.fallback)
            one_hot = F.one_hot(labels, self.weight.shape[0]).to(cosine.dtype)
            return self.scale * (one_hot * phi + (1 - one_hot) * cosine)


def build_experiment(cfg, variant, num_classes, seed, load_pretrained=True):
    # Build all shared layers and the ArcFace head before attention modules.
    # This keeps shared initialization identical across baseline/CA/SA/CBAM.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = FaceResNet50(cfg["embedding_dim"])
        head = ArcFaceHead(cfg["embedding_dim"], num_classes,
                           cfg["train"]["arcface_scale"], cfg["train"]["arcface_margin"])
        if load_pretrained:
            path = cfg["paths"]["initial_weights"]
            if not path.exists():
                raise FileNotFoundError("缺少 ResNet50 ImageNet 初始权重，请先运行 research assets。")
            weights = torch.load(path, map_location="cpu", weights_only=True)
            model.backbone.load_state_dict({k: v for k, v in weights.items() if not k.startswith("fc.")})
        torch.manual_seed(seed + 3000)
        model.after_stage3 = CBAM(1024, variant)
        torch.manual_seed(seed + 4000)
        model.after_stage4 = CBAM(2048, variant)
        if cfg["train"].get("mode", "full") == "frozen_backbone":
            model.frozen_backbone = True
            model.backbone.requires_grad_(False)
            model.backbone.eval()
            model.quantize_stage3 = cfg.get("cache_stage3", False)
    return model, head
