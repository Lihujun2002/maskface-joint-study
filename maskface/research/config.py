from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from maskface.common import ROOT


def load_config(path=None):
    source = Path(path) if path else ROOT / "configs" / "cbam_research.yaml"
    cfg = yaml.safe_load(source.read_text(encoding="utf-8"))
    if cfg.get("protocol", "casia_lfw") not in {"casia_lfw", "lfw_identity_holdout_local"}:
        raise ValueError("未知的数据协议，不能混用正式跨库协议与本机课程实验。")
    if cfg.get("cache_stage3") and cfg["train"].get("mode") != "frozen_backbone":
        raise ValueError("只有冻结主干及其 BatchNorm 时才能缓存 stage3 空间特征。")
    if cfg["backbone"] != "resnet50" or cfg["initialization"] != "imagenet1k_v2":
        raise ValueError("本实验固定 torchvision ResNet50 / ImageNet1K V2，不能混用人脸预训练权重。")
    if cfg["attention_stages"] != [3, 4]:
        raise ValueError("本方案固定在 layer3、layer4 后加入注意力。")
    if not {"baseline", "cbam"}.issubset(cfg["variants"]):
        raise ValueError("正式对照必须包含 baseline 和 cbam。")
    if not set(cfg["variants"]).issubset({"baseline", "cbam", "ca", "sa"}):
        raise ValueError("不支持的注意力变体。")
    if not 0 < cfg["validation_identity_fraction"] < 1:
        raise ValueError("验证身份比例必须在 0 和 1 之间。")
    if cfg["mask_style_weights"] != {"cloth": 4, "surgical": 4, "N95": 1, "KN95": 1}:
        raise ValueError("当前预注册方案的四种模板抽样权重固定为 4:4:1:1。")
    if cfg["train"]["batch_size"] < 2:
        raise ValueError("含 BatchNorm 的训练批大小至少为 2。")
    if cfg["train"].get("gradient_clip_norm", 1) <= 0:
        raise ValueError("梯度裁剪范数必须大于 0。")
    if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("随机种子必须非空且不能重复。")
    if len(set(cfg["variants"])) != len(cfg["variants"]):
        raise ValueError("实验变体不能重复登记。")
    if not cfg["mask_rates"] or len(set(cfg["mask_rates"])) != len(cfg["mask_rates"]) or not all(
            0 < rate <= 0.8 for rate in cfg["mask_rates"]):
        raise ValueError("遮挡率必须非空、无重复且在 0 与 0.8（含）之间。")
    if not 0 <= cfg["clean_probability"] <= 1 or cfg["train"]["epochs"] < 1:
        raise ValueError("干净图片概率必须在 [0,1] 内，训练轮数至少为 1。")
    if not 0 < cfg["evaluation"]["far_target"] < 1:
        raise ValueError("目标 FAR 必须在 0 和 1 之间。")
    for key, value in cfg["paths"].items():
        value = Path(value)
        cfg["paths"][key] = value if value.is_absolute() else ROOT / value
    cfg["config_file"] = str(source.resolve())
    return cfg


def signature(cfg):
    # All declared conditions, including training/evaluation settings, are versioned.
    values = {k: v for k, v in cfg.items() if k not in {"config_file", "paths"}}
    return hashlib.sha256(json.dumps(values, default=str, sort_keys=True).encode()).hexdigest()


def data_signature(cfg):
    values = {key: cfg[key] for key in ["image_size", "split_seed", "validation_identity_fraction"]}
    values["alignment"] = "mtcnn-five-point-similarity-v1"
    values["protocol"] = cfg.get("protocol", "casia_lfw")
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
