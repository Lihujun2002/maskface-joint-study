from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50

from maskface.common import ROOT
from maskface.research.models import ArcFaceHead


class IdentityInitializedAttention(nn.Module):
    """CBAM channel/spatial statistics with 2*sigmoid gates, initialized to identity.

    This residual gate parameterization is explicitly different from the legacy
    standard CBAM; the legacy CA/SA ablation results remain a separate experiment.
    """

    def __init__(self, channels):
        super().__init__()
        self.channel = nn.Sequential(nn.Conv2d(channels, channels // 16, 1, bias=False),
                                     nn.ReLU(), nn.Conv2d(channels // 16, channels, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        nn.init.zeros_(self.channel[-1].weight)
        nn.init.zeros_(self.spatial.weight)

    def forward(self, x):
        gate = 2 * torch.sigmoid(self.channel(x.mean((2, 3), keepdim=True))
                                 + self.channel(x.amax((2, 3), keepdim=True)))
        x = x * gate
        spatial = torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), 1)
        return x * (2 * torch.sigmoid(self.spatial(spatial)))


class PixelDecoder(nn.Module):
    def __init__(self, channels=1024):
        super().__init__()
        self.start = nn.Sequential(nn.AdaptiveAvgPool2d(7), nn.Conv2d(channels, 32, 1), nn.GroupNorm(4, 32), nn.SiLU())
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU())
            for a, b in [(32, 32), (32, 16), (16, 12), (12, 8)]
        ])
        self.output = nn.Conv2d(8, 4, 3, padding=1)

    def forward(self, spatial, image):
        x = self.start(spatial)
        for block in self.blocks:
            x = block(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        raw = self.output(x)
        generated = raw[:, :3].sigmoid()
        mask_logit = raw[:, 3:4]
        mask = mask_logit.sigmoid()
        restored = image * (1 - mask) + generated * mask
        return restored, mask_logit


class SpatialRestorer(nn.Module):
    """Predict a residual in spatial face features, without an oracle mask."""

    def __init__(self, channels=896):
        super().__init__()
        self.correction = nn.Sequential(nn.Conv2d(channels, 128, 1), nn.SiLU(),
                                        nn.Conv2d(128, 128, 3, padding=1), nn.SiLU(),
                                        nn.Conv2d(128, channels, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, x):
        return x + self.correction(x)


class ResNetJointModel(nn.Module):
    def __init__(self, variant, seed, ridge=None):
        super().__init__()
        self.variant = variant
        self.use_attention = variant in {"attention", "attention_restoration", "joint"}
        self.use_restoration = variant in {"restoration", "attention_restoration", "joint"}
        self.use_attribute = variant == "joint"
        # Construct shared modules before variant-specific ones for paired initialization.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.backbone = resnet50(weights=None)
            self.backbone.fc = nn.Identity()
            weights = torch.load(ROOT / "models/resnet50-11ad3fa6.pth", map_location="cpu", weights_only=True)
            self.backbone.load_state_dict({k: v for k, v in weights.items() if not k.startswith("fc.")})
            self.projection = nn.Linear(2048, 512)
            if ridge is not None:
                with torch.no_grad():
                    self.projection.weight.copy_(ridge["weight"])
                    self.projection.bias.copy_(ridge["bias"])
            torch.manual_seed(seed + 10000)
            self.att3 = IdentityInitializedAttention(1024) if self.use_attention else nn.Identity()
            self.att4 = IdentityInitializedAttention(2048) if self.use_attention else nn.Identity()
            torch.manual_seed(seed + 20000)
            self.decoder = PixelDecoder() if self.use_restoration else None
            torch.manual_seed(seed + 30000)
            self.attribute = nn.Sequential(nn.Linear(2048, 64), nn.ReLU(), nn.Linear(64, 1)) if self.use_attribute else None
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def stage3(self, images):
        x = (images - images.new_tensor([.485, .456, .406])[None, :, None, None])
        x = x / x.new_tensor([.229, .224, .225])[None, :, None, None]
        n = self.backbone
        return n.layer3(n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x))))))).half().float()

    def forward(self, inputs, image, cached=True):
        spatial = self.att3(inputs if cached else self.stage3(inputs))
        pool = self.att4(self.backbone.layer4(spatial)).mean((2, 3))
        embedding = F.normalize(self.projection(pool), dim=1)
        restored, mask_logit = self.decoder(spatial, image) if self.decoder else (image, None)
        attribute = self.attribute(pool).squeeze(1) if self.attribute else None
        return {"embedding": embedding, "restored": restored, "mask_logit": mask_logit, "attribute": attribute}


def make_head(prototypes):
    head = ArcFaceHead(512, len(prototypes), scale=32.0, margin=0.3)
    with torch.no_grad():
        head.weight.copy_(prototypes)
    return head


class FaceJointModel(nn.Module):
    """Reuse the project's face-specific pretrained backbone for the final pilot.

    Prefix/suffix boundaries follow the MIT-licensed facenet-pytorch implementation
    (InceptionResnetV1, timesler/facenet-pytorch). Frozen prefix tensors are cached;
    gradients through the frozen suffix still update the inserted attention.
    """

    def __init__(self, variant, seed, ridge=None):
        super().__init__()
        from maskface.vision import FaceEncoder

        self.variant = variant
        self.use_attention = variant in {"attention", "attention_restoration", "joint"}
        self.use_restoration = variant in {"restoration", "attention_restoration", "joint"}
        self.use_attribute = variant == "joint"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.backbone = FaceEncoder(ROOT / "models/20180402-114759-vggface2.pt").model
            self.backbone.logits = nn.Identity()  # Unused pretrained 8631-class classifier is not part of inference.
            self.residual = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 512))
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)
            torch.manual_seed(seed + 10000)
            self.att3 = IdentityInitializedAttention(896) if self.use_attention else nn.Identity()
            self.att4 = IdentityInitializedAttention(1792) if self.use_attention else nn.Identity()
            torch.manual_seed(seed + 20000)
            self.decoder = PixelDecoder(896) if self.use_restoration else None
            self.repair = SpatialRestorer(896) if self.use_restoration else nn.Identity()
            torch.manual_seed(seed + 30000)
            self.attribute = nn.Sequential(nn.Linear(1792, 64), nn.ReLU(), nn.Linear(64, 1)) if self.use_attribute else None
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def stage3(self, images):
        x = F.interpolate(images, size=(160, 160), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        x = (x * 255 - 127.5) / 128
        n = self.backbone
        x = n.conv2d_2b(n.conv2d_2a(n.conv2d_1a(x)))
        x = n.conv2d_4b(n.conv2d_4a(n.conv2d_3b(n.maxpool_3a(x))))
        x = n.repeat_1(x)
        return n.repeat_2(n.mixed_6a(x)).half().float()

    def forward(self, inputs, image, cached=True):
        n = self.backbone
        spatial = self.att3(inputs if cached else self.stage3(inputs))
        spatial = self.repair(spatial)
        features = self.att4(n.block8(n.repeat_3(n.mixed_7a(spatial))))
        pool = n.avgpool_1a(features).flatten(1)
        native = F.normalize(n.last_bn(n.last_linear(n.dropout(pool))), dim=1)
        embedding = F.normalize(native + self.residual(native), dim=1)
        restored, mask_logit = self.decoder(spatial, image) if self.decoder else (image, None)
        attribute = self.attribute(pool).squeeze(1) if self.attribute else None
        return {"embedding": embedding, "restored": restored, "mask_logit": mask_logit,
                "attribute": attribute, "repaired_spatial": spatial}


def JointModel(variant, seed, ridge=None):
    from .data import settings

    cls = FaceJointModel if settings().get("backbone") == "face_pretrained" else ResNetJointModel
    return cls(variant, seed, ridge)
