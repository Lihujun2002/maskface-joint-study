from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("GRADIO_TEMP_DIR", str(ROOT / ".cache" / "gradio"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))


def load_config(path=None):
    import yaml

    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if cfg["image_size"] != 160:
        raise ValueError("本项目固定使用 160×160 输入，请勿混用预处理结果。")
    if abs(sum(cfg["split_fractions"]) - 1) > 1e-6:
        raise ValueError("身份划分比例之和必须为 1。")
    if not all(0 < rate <= 0.8 for rate in cfg["mask_rates"]):
        raise ValueError("合成遮挡比例必须在 0 与 0.8（含）之间。")
    for key, value in cfg["paths"].items():
        value = Path(value)
        cfg["paths"][key] = value if value.is_absolute() else ROOT / value
    cfg["config_file"] = str(path.resolve())
    return cfg


def seed_everything(seed, threads=4):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(text, seed=42):
    return int(hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()[:8], 16)


def json_dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def json_load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def config_signature(cfg):
    # Settings that affect the prepared data, independent of training parameters.
    keys = ["seed", "image_size", "mask_rates", "split_fractions", "image_limits",
            "max_images_per_identity", "min_detection_probability"]
    return hashlib.sha256(json.dumps({k: cfg[k] for k in keys}, sort_keys=True).encode()).hexdigest()
