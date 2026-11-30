from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def open_rgb(source):
    image = Image.open(source) if not isinstance(source, Image.Image) else source
    return ImageOps.exif_transpose(image).convert("RGB")


def align_by_landmarks(image, landmarks, size=160):
    source = np.asarray(landmarks, dtype=np.float64)
    target = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                       [56.0252, 71.7366], [41.5493, 92.3655],
                       [70.7299, 92.2041]], dtype=np.float64) * (size / 112)
    if source.shape != (5, 2) or not np.isfinite(source).all():
        raise ValueError("人脸关键点无效。")
    design = np.zeros((10, 4))
    design[0::2] = np.column_stack((source[:, 0], -source[:, 1], np.ones(5), np.zeros(5)))
    design[1::2] = np.column_stack((source[:, 1], source[:, 0], np.zeros(5), np.ones(5)))
    a, b, tx, ty = np.linalg.lstsq(design, target.ravel(), rcond=None)[0]
    if a * a + b * b < 1e-8:
        raise ValueError("人脸关键点无法稳定对齐。")
    matrix = np.array([[a, -b, tx], [b, a, ty], [0, 0, 1]])
    inverse = np.linalg.inv(matrix)
    return image.transform((size, size), Image.Transform.AFFINE, inverse[:2].ravel(),
                           resample=Image.Resampling.BILINEAR)


class FaceDetector:
    def __init__(self, min_probability=0.9):
        from facenet_pytorch import MTCNN

        self.model = MTCNN(keep_all=True, device="cpu", min_face_size=20)
        self.min_probability = min_probability

    def face(self, image):
        image = open_rgb(image)
        if min(image.size) < 20:
            raise ValueError("图片太小，请使用清晰的人脸照片。")
        image.thumbnail((1280, 1280))
        boxes, probabilities, landmarks = self.model.detect(image, landmarks=True)
        if boxes is None:
            raise ValueError("未检测到人脸，请换用清晰、正面或轻微侧脸的照片。")
        valid = np.flatnonzero(np.asarray(probabilities) >= self.min_probability)
        if len(valid) == 0:
            raise ValueError("人脸检测不够可靠，请换一张更清晰的照片。")
        if len(valid) > 1:
            raise ValueError("检测到多张人脸，请先裁剪为只包含一人的照片。")
        index = valid[0]
        face = align_by_landmarks(image, landmarks[index])
        return face, image, boxes[index].tolist(), float(probabilities[index])


def synthetic_mask(image, target_rate, seed):
    """Opaque lower-face occlusion. Coverage is measured on the entire aligned crop."""
    image = open_rgb(image)
    width, height = image.size
    rng = np.random.default_rng(seed)
    angle = float(rng.uniform(-5, 5))
    shift = float(rng.uniform(-0.03, 0.03)) * width

    def silhouette(top):
        layer = Image.new("L", image.size)
        points = [(0.02 * width + shift, top + 0.04 * height),
                  (0.50 * width + shift, top),
                  (0.98 * width + shift, top + 0.04 * height),
                  (0.90 * width + shift, 1.04 * height),
                  (0.10 * width + shift, 1.04 * height)]
        ImageDraw.Draw(layer).polygon(points, fill=255)
        return layer.rotate(angle, resample=Image.Resampling.NEAREST)

    low, high = -0.3 * height, height
    for _ in range(22):
        top = (low + high) / 2
        alpha = silhouette(top)
        measured = float(np.mean(np.asarray(alpha) >= 128))
        if measured > target_rate:
            low = top
        else:
            high = top
    alpha = silhouette((low + high) / 2)
    measured = float(np.mean(np.asarray(alpha) >= 128))
    colors = [(120, 185, 215), (224, 223, 214), (65, 71, 83), (153, 184, 155)]
    color = np.clip(np.array(colors[int(rng.integers(len(colors)))]) + rng.integers(-12, 13, 3), 0, 255)
    cloth = Image.new("RGB", image.size, tuple(int(c) for c in color))
    draw = ImageDraw.Draw(cloth)
    for y in range(int((low + high) / 2) + 10, height, 13):
        draw.line((0, y, width, y + 2), fill=tuple(int(c * 0.88) for c in color), width=2)
    return Image.composite(cloth, image, alpha), measured


class FaceEncoder:
    def __init__(self, weights):
        import torch
        from facenet_pytorch import InceptionResnetV1

        if not weights.exists():
            raise FileNotFoundError("缺少预训练权重，请先运行 python -m maskface download。")
        self.model = InceptionResnetV1(classify=True, num_classes=8631).eval()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.classify = False
        self.model.requires_grad_(False)

    def encode(self, images):
        import torch

        arrays = np.stack([np.asarray(open_rgb(image).resize((160, 160)), dtype=np.float32) for image in images])
        batch = torch.from_numpy(arrays.transpose(0, 3, 1, 2).copy())
        batch = (batch - 127.5) / 128.0
        with torch.inference_mode():
            return self.model(batch).cpu().numpy()
