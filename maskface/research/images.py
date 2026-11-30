from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from maskface.common import stable_seed

STYLES = ("cloth", "surgical", "N95", "KN95")


class MaskRenderer:
    """同一算法、同一参数分布；训练/验证/测试使用独立的确定性随机样本。"""

    def __init__(self, folder):
        self.templates = {}
        for name in STYLES:
            path = folder / f"{name}.png"
            if not path.exists():
                raise FileNotFoundError(f"缺少口罩模板：{path}；先运行 research assets。")
            with Image.open(path) as source:
                template = source.convert("RGBA")
            alpha = template.getchannel("A")
            if alpha.getextrema()[0] == 255 or alpha.getbbox() is None:
                raise ValueError(f"口罩模板必须有透明背景：{path}")
            self.templates[name] = template.crop(alpha.getbbox())

    def render(self, image, style, target_rate, seed):
        rng = np.random.default_rng(seed)
        width, height = image.size
        angle = float(rng.uniform(-5, 5))
        base_width = width * float(rng.uniform(0.93, 0.99))
        center_x = width * (0.5 + float(rng.uniform(-0.02, 0.02)))
        center_y = height * 0.80
        template = self.templates[style]

        def layer_for(scale):
            mask_width = max(2, round(base_width * scale))
            mask_height = max(2, round(mask_width * template.height / template.width))
            resized = template.resize((mask_width, mask_height), Image.Resampling.BILINEAR)
            layer = Image.new("RGBA", image.size)
            layer.paste(resized, (round(center_x - mask_width / 2), round(center_y - mask_height / 2)))
            return layer.rotate(angle, resample=Image.Resampling.BICUBIC)

        low, high = 0.05, 5.0
        best_layer, best_error, measured = None, float("inf"), 0.0
        for _ in range(14):
            middle = (low + high) / 2
            layer = layer_for(middle)
            current = float((np.asarray(layer.getchannel("A")) >= 128).mean())
            if abs(current - target_rate) < best_error:
                best_layer, best_error, measured = layer, abs(current - target_rate), current
            if current < target_rate:
                low = middle
            else:
                high = middle
        if best_error > 0.025:
            raise ValueError(f"模板 {style} 无法达到目标覆盖率 {target_rate:.0%}，实际 {measured:.1%}。")
        rgb = ImageEnhance.Brightness(best_layer.convert("RGB")).enhance(float(rng.uniform(0.9, 1.1)))
        rgb.putalpha(best_layer.getchannel("A"))
        return Image.alpha_composite(image.convert("RGBA"), rgb).convert("RGB"), measured


def to_tensor(image, cfg):
    array = np.asarray(image.convert("RGB").resize((cfg["image_size"], cfg["image_size"])), dtype=np.float32) / 255.0
    array = array.transpose(2, 0, 1).copy()
    mean = np.asarray(cfg["normalization_mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(cfg["normalization_std"], dtype=np.float32)[:, None, None]
    return torch.from_numpy((array - mean) / std)


class FaceDataset(Dataset):
    def __init__(self, cfg, rows, indices, training=False, epoch=0, rate=0.0, class_ids=None):
        self.cfg, self.rows, self.indices = cfg, rows, list(indices)
        self.training, self.epoch, self.rate = training, epoch, rate
        self.class_ids = class_ids
        self.renderer = MaskRenderer(cfg["paths"]["assets"]) if training or rate else None
        self.weights = np.asarray([cfg["mask_style_weights"][s] for s in STYLES], dtype=float)
        self.weights /= self.weights.sum()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        row = self.rows[index]
        with Image.open(self.cfg["paths"]["prepared"] / row["image_path"]) as source:
            image = source.convert("RGB")
        # Evaluation seed deliberately excludes rate: style/rotation stay the same across occlusion levels.
        tag = f"{row['split']}:{row['original_id']}:{self.epoch if self.training else 'evaluation'}"
        seed = stable_seed(tag, self.cfg["augmentation_seed"])
        rng = np.random.default_rng(seed)
        rate = self.rate
        if self.training:
            rate = 0.0 if rng.random() < self.cfg["clean_probability"] else float(rng.choice(self.cfg["mask_rates"]))
        style_id = 0
        if rate:
            style_id = int(rng.choice(len(STYLES), p=self.weights)) + 1
            image, _ = self.renderer.render(image, STYLES[style_id - 1], rate, seed)
        if self.training and rng.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        tensor = to_tensor(image, self.cfg)
        if self.training:
            return tensor, self.class_ids[row["person"]], style_id
        return tensor, index
