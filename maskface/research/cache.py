from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from maskface.common import json_dump, json_load, seed_everything, sha256, stable_seed

from .assets import verify_assets
from .data import load_manifest
from .images import STYLES, FaceDataset
from .models import build_experiment


def cache_record(cfg, metadata):
    keys = ["backbone", "initialization", "image_size", "mask_rates", "mask_style_weights", "augmentation_seed",
            "normalization_mean", "normalization_std"]
    settings_hash = hashlib.sha256(json.dumps({k: cfg[k] for k in keys}, sort_keys=True).encode()).hexdigest()
    return {"cache_settings_sha256": settings_hash, "manifest_sha256": metadata["manifest_sha256"],
            "initial_weights_sha256": sha256(cfg["paths"]["initial_weights"]),
            "assets_sha256": sha256(cfg["paths"]["assets"] / "sources.json"),
            "cache_version": "stage3-before-attention-fp16-fixed-render-flip-input-v1"}


def prepare_cache(cfg):
    if not cfg.get("cache_stage3") or cfg["train"].get("mode") != "frozen_backbone":
        raise ValueError("该缓存要求冻结 ResNet50 主干。")
    seed_everything(42, threads=cfg["train"].get("threads", 4))
    verify_assets(cfg)
    rows, metadata = load_manifest(cfg)
    path = cfg["paths"]["feature_cache"]
    expected = cache_record(cfg, metadata)
    if path.exists() and path.with_suffix(".json").exists():
        validate_cache(cfg, metadata, verify_content=True)
        print("空间特征缓存已通过校验，可直接复用。", flush=True)
        return
    model, _ = build_experiment(cfg, "baseline", 2, 42)
    model.eval()
    rates = [0.0] + cfg["mask_rates"]
    shape = (len(rows), len(rates), 2, 1024, 7, 7)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npy")
    cache = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=shape)
    started = time.perf_counter()
    for rate_index, rate in enumerate(rates):
        loader = DataLoader(FaceDataset(cfg, rows, range(len(rows)), rate=rate),
                            batch_size=cfg["evaluation"]["batch_size"], shuffle=False, num_workers=0)
        with torch.inference_mode():
            for number, (images, indices) in enumerate(loader, 1):
                cache[indices.numpy(), rate_index, 0] = model.stage3_features(images).half().numpy()
                training = torch.tensor([rows[int(i)]["split"] == "train" for i in indices])
                if training.any():
                    cache[indices[training].numpy(), rate_index, 1] = model.stage3_features(images[training].flip(-1)).half().numpy()
                if number % 10 == 0 or number == len(loader):
                    print(f"空间缓存 rate={rate:.0%}: batch {number}/{len(loader)}", flush=True)
        cache.flush()
    del cache
    temporary.replace(path)
    json_dump(path.with_suffix(".json"), {**expected, "shape": shape, "dtype": "float16", "sha256": sha256(path),
              "seconds": time.perf_counter() - started,
              "note": "Spatial maps before CBAM; frozen backbone/BN. Validation/test have only unflipped cache populated."
                      " Mask style/geometry fixed per original; coverage and horizontal flip sampled during training."})
    print(f"空间特征缓存完成：{path}", flush=True)


def validate_cache(cfg, metadata, verify_content=False):
    path = cfg["paths"]["feature_cache"]
    if not path.exists() or not path.with_suffix(".json").exists():
        raise FileNotFoundError("请先运行 cache，生成冻结主干的空间特征。")
    saved = json_load(path.with_suffix(".json"))
    for key, value in cache_record(cfg, metadata).items():
        if saved.get(key) != value:
            raise ValueError(f"空间缓存与实验不匹配：{key}")
    if verify_content and sha256(path) != saved["sha256"]:
        raise ValueError("空间缓存校验失败。")
    return saved


def style_for_row(cfg, row):
    seed = stable_seed(f"{row['split']}:{row['original_id']}:evaluation", cfg["augmentation_seed"])
    weights = np.asarray([cfg["mask_style_weights"][s] for s in STYLES], dtype=float)
    return int(np.random.default_rng(seed).choice(len(STYLES), p=weights / weights.sum())) + 1


class CachedDataset(Dataset):
    def __init__(self, cfg, rows, indices, training=False, epoch=0, rate=0.0, class_ids=None):
        self.cfg, self.rows, self.indices = cfg, rows, list(indices)
        self.training, self.epoch, self.rate, self.class_ids = training, epoch, rate, class_ids
        self.cache = np.load(cfg["paths"]["feature_cache"], mmap_mode="r")
        self.rates = [0.0] + cfg["mask_rates"]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        row = self.rows[index]
        rate_index, flip = self.rates.index(self.rate), 0
        if self.training:
            seed = stable_seed(f"local-schedule:{row['original_id']}:{self.epoch}", self.cfg["augmentation_seed"])
            rng = np.random.default_rng(seed)
            rate_index = 0 if rng.random() < self.cfg["clean_probability"] else int(rng.integers(1, len(self.rates)))
            flip = int(rng.random() < .5)
        features = torch.from_numpy(np.array(self.cache[index, rate_index, flip], dtype=np.float32))
        if self.training:
            return features, self.class_ids[row["person"]], style_for_row(self.cfg, row) if rate_index else 0
        return features, index


def benchmark(cfg, steps=8):
    seed_everything(42, threads=cfg["train"].get("threads", 4))
    rows, metadata = load_manifest(cfg)
    validate_cache(cfg, metadata, verify_content=True)
    indices = [i for i, row in enumerate(rows) if row["split"] == "train"]
    classes = {name: i for i, name in enumerate(sorted({rows[i]["person"] for i in indices}))}
    results = []
    for variant in cfg["variants"]:
        model, head = build_experiment(cfg, variant, len(classes), 42)
        model.train()
        optimizer = torch.optim.SGD([p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad],
                                    lr=cfg["train"]["learning_rate"], momentum=cfg["train"]["momentum"])
        loader = DataLoader(CachedDataset(cfg, rows, indices, training=True, class_ids=classes),
                            batch_size=cfg["train"]["batch_size"], shuffle=False, drop_last=True)
        elapsed = []
        losses = []
        for number, (features, labels, _) in enumerate(loader):
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(head(model.from_stage3(features), labels), labels)
            loss.backward()
            optimizer.step()
            elapsed.append(time.perf_counter() - started)
            losses.append(float(loss.detach()))
            if number + 1 >= steps:
                break
        results.append({"variant": variant, "seconds_per_step": float(np.mean(elapsed[2:])),
                        "training_minutes_per_epoch": float(np.mean(elapsed[2:])) * len(loader) / 60,
                        "finite_losses": bool(np.isfinite(losses).all()), "losses": losses})
    result = {"kind": "local_hardware_pilot_only", "results": results, "formal_training_completed": False}
    json_dump(cfg["paths"]["output"] / "pilot.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
