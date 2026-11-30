from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageEnhance

from maskface.research.images import STYLES


def pixel_box(box, size):
    """Clip to image bounds, then rasterize once; this exact ROI is the denominator."""
    width, height = size
    x0, y0, x1, y1 = box
    result = [max(0, math.floor(x0)), max(0, math.floor(y0)), min(width, math.ceil(x1)), min(height, math.ceil(y1))]
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError("Empty face detection box")
    return result


def alignment_matrix(landmarks):
    source = np.asarray(landmarks, dtype=np.float64)
    target = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                       [41.5493, 92.3655], [70.7299, 92.2041]])
    if source.shape != (5, 2) or not np.isfinite(source).all():
        raise ValueError("Invalid five-point landmarks")
    design = np.zeros((10, 4))
    design[::2] = np.column_stack((source[:, 0], -source[:, 1], np.ones(5), np.zeros(5)))
    design[1::2] = np.column_stack((source[:, 1], source[:, 0], np.zeros(5), np.ones(5)))
    a, b, tx, ty = np.linalg.lstsq(design, target.ravel(), rcond=None)[0]
    if a * a + b * b < 1e-8:
        raise ValueError("Degenerate alignment")
    return np.array([[a, -b, tx], [b, a, ty], [0, 0, 1]])


def align(image, matrix):
    inverse = np.linalg.inv(np.asarray(matrix))
    return image.transform((112, 112), Image.Transform.AFFINE, inverse[:2].ravel(), resample=Image.Resampling.BILINEAR)


class BBoxMaskRenderer:
    def __init__(self, folder):
        self.templates = {}
        for style in STYLES:
            with Image.open(folder / f"{style}.png") as f:
                template = f.convert("RGBA")
            bounds = template.getchannel("A").getbbox()
            if bounds is None or template.getchannel("A").getextrema()[0] == 255:
                raise ValueError(f"Template must have foreground and transparent background: {style}")
            self.templates[style] = template.crop(bounds)

    def render(self, image, box, landmarks, rate, seed, style=None):
        if not 0 <= rate <= .8:
            raise ValueError("Occlusion must be between zero and 0.8")
        roi = pixel_box(box, image.size)
        if rate == 0:
            return image.copy(), Image.new("L", image.size), {"target": 0., "measured_bbox_rate": 0., "bbox_pixels": roi}
        rng = np.random.default_rng(seed)
        style = style or str(rng.choice(STYLES, p=[.4, .4, .1, .1]))
        template = self.templates[style]
        points = np.asarray(landmarks)
        eye_line = points[1] - points[0]
        angle = math.atan2(eye_line[1], eye_line[0]) + float(rng.uniform(-5, 5)) * math.pi / 180
        center = points[3:].mean(0) + np.array([rng.uniform(-.02, .02), .08]) * [roi[2] - roi[0], roi[3] - roi[1]]
        base_width = (roi[2] - roi[0]) * float(rng.uniform(.93, .99))
        brightness = float(rng.uniform(.9, 1.1))

        def layer_for(scale):
            size_factor = base_width * scale / template.width
            a, b = math.cos(angle) * size_factor, math.sin(angle) * size_factor
            tx = center[0] - a * template.width / 2 + b * template.height / 2
            ty = center[1] - b * template.width / 2 - a * template.height / 2
            matrix = np.array([[a, -b, tx], [b, a, ty], [0, 0, 1]])
            inverse = np.linalg.inv(matrix)
            return template.transform(image.size, Image.Transform.AFFINE, inverse[:2].ravel(),
                                      resample=Image.Resampling.BILINEAR)

        low, high, best_error, best_layer, measured = .02, 8., float("inf"), None, 0.
        for _ in range(18):
            middle = (low + high) / 2
            layer = layer_for(middle)
            alpha = np.asarray(layer.getchannel("A"))
            current = float((alpha[roi[1]:roi[3], roi[0]:roi[2]] >= 128).mean())
            if abs(current - rate) < best_error:
                best_error, best_layer, measured = abs(current - rate), layer, current
            if current < rate:
                low = middle
            else:
                high = middle
        if best_error > .01:
            raise ValueError(f"BBox coverage error {best_error:.4f} for target {rate} and {style}")
        alpha = best_layer.getchannel("A")
        color = ImageEnhance.Brightness(best_layer.convert("RGB")).enhance(brightness)
        color.putalpha(alpha)
        output = Image.alpha_composite(image.convert("RGBA"), color).convert("RGB")
        return output, alpha, {"target": float(rate), "measured_bbox_rate": measured, "bbox_pixels": roi,
                               "style": style, "angle_radians": angle, "brightness": brightness, "seed": int(seed)}
