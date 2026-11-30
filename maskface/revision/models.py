from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from maskface.common import ROOT
from maskface.research.models import CBAM, ArcFaceHead

VARIANTS = {"B": (False, False, False), "A": (True, False, False),
            "AT": (True, False, True), "AR": (True, True, False), "ART": (True, True, True)}


class IdentityEncoder(nn.Module):
    def __init__(self, attention=False, pretrained=True):
        super().__init__()
        self.backbone = resnet18(weights=None)
        if pretrained:
            weights = torch.load(ROOT / "models/resnet18-f37072fd.pth", map_location="cpu", weights_only=True)
            self.backbone.load_state_dict(weights)
        self.backbone.fc = nn.Identity()
        self.embedding = nn.Linear(512, 512, bias=False)
        nn.init.eye_(self.embedding.weight)
        self.attention = CBAM(512) if attention else nn.Identity()
        if attention:
            # Standard sigmoid equations. Constant initial gates cancel under L2
            # normalization; no 2*sigmoid, residual attention, or extra location.
            nn.init.zeros_(self.attention[0].mlp[-1].weight)
            nn.init.zeros_(self.attention[1].conv.weight)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.configure_trainable()

    def configure_trainable(self, head_only=False):
        self.backbone.requires_grad_(False)
        if not head_only:
            self.backbone.layer3.requires_grad_(True)
            self.backbone.layer4.requires_grad_(True)
        self.embedding.requires_grad_(True)
        self.attention.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        # Fixed running statistics in every variant. Affine parameters in layer3
        # and layer4 remain trainable; early affine parameters remain frozen.
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, image):
        net = self.backbone
        x = (image - self.mean) / self.std
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        x = net.layer4(net.layer3(net.layer2(net.layer1(x))))
        pooled = self.attention(x).mean((2, 3))
        return F.normalize(self.embedding(pooled), dim=1), pooled


def conv_block(source, target):
    return nn.Sequential(nn.Conv2d(source, target, 3, padding=1), nn.GroupNorm(4, target), nn.SiLU(),
                         nn.Conv2d(target, target, 3, padding=1), nn.GroupNorm(4, target), nn.SiLU())


class Restorer(nn.Module):
    """RGB and soft region predicted from the input alone; no oracle inference."""

    def __init__(self):
        super().__init__()
        widths = [16, 32, 64, 128, 128]
        self.down = nn.ModuleList([conv_block(a, b) for a, b in zip([3] + widths[:-1], widths)])
        self.up = nn.ModuleList([conv_block(a + b, b) for a, b in zip(widths[:0:-1], widths[-2::-1])])
        self.output = nn.Conv2d(16, 4, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        with torch.no_grad():
            self.output.bias[3] = -2

    def forward(self, image):
        skips, x = [], image
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        for block, skip in zip(self.up, skips[-2::-1]):
            x = block(torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1))
        output = self.output(x)
        rgb, region = output[:, :3].sigmoid(), output[:, 3:].sigmoid()
        restored = image * (1 - region) + rgb * region
        return {"image": restored, "region": region, "region_logits": output[:, 3:], "rgb": rgb}


class RecognitionModel(nn.Module):
    def __init__(self, variant="B", seed=42, pretrained=True):
        super().__init__()
        attention, restoration, attribute = VARIANTS[variant]
        self.variant = variant
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.encoder = IdentityEncoder(attention, pretrained)
            torch.manual_seed(seed + 2000)
            self.restorer = Restorer() if restoration else None
            torch.manual_seed(seed + 3000)
            self.attribute = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 1)) if attribute else None

    def forward(self, image):
        restored = self.restorer(image) if self.restorer is not None else None
        identity_input = restored["image"] if restored is not None else image
        embedding, pooled = self.encoder(identity_input)
        attribute = None
        if self.attribute is not None:
            if restored is not None:
                _, pooled = self.encoder(image)
            attribute = self.attribute(pooled).flatten()
        return {"embedding": embedding, "attribute": attribute, "restoration": restored}


def make_head(classes, seed=42, margin=.3, scale=32):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 1000)
        return ArcFaceHead(512, classes, scale=scale, margin=margin)


def set_margin(head, margin):
    head.cos_m, head.sin_m = math.cos(margin), math.sin(margin)
    head.threshold = math.cos(math.pi - margin)
    head.fallback = math.sin(math.pi - margin) * margin
