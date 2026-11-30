"""A spatial attribute head on the same required ResNet18/CBAM features."""
from __future__ import annotations

import torch
from torch import nn

from .models import RecognitionModel as OriginalRecognitionModel


class RecognitionModel(OriginalRecognitionModel):
    def __init__(self, variant="B", seed=42, pretrained=True):
        super().__init__(variant, seed, pretrained)
        self._attribute_features = None
        if self.attribute is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 3000)
                self.attribute = nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.LayerNorm(2048),
                                               nn.Linear(2048, 128), nn.SiLU(), nn.Dropout(.1), nn.Linear(128, 1))
            self.encoder.attention.register_forward_hook(self._capture_features)

    def _capture_features(self, module, inputs, output):
        self._attribute_features = output

    def forward(self, image):
        restored = self.restorer(image) if self.restorer is not None else None
        embedding, _ = self.encoder(restored["image"] if restored is not None else image)
        attribute = None
        if self.attribute is not None:
            if restored is not None:
                self.encoder(image)
            attribute = self.attribute(self._attribute_features).flatten()
        self._attribute_features = None
        return {"embedding": embedding, "attribute": attribute, "restoration": restored}
