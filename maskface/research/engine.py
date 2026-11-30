from __future__ import annotations

import csv
import hashlib
import math
import os
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve
from torch.nn import functional as F
from torch.utils.data import DataLoader

from maskface.common import json_dump, json_load, seed_everything, sha256
from maskface.metrics import calibrate_threshold, verification_metrics

from .config import signature
from .data import load_manifest, official_lfw_pairs, sample_pairs, validation_pairs
from .images import STYLES, FaceDataset
from .metrics import low_far_summary, threshold_for_far
from .models import build_experiment


def make_dataset(cfg, *args, **kwargs):
    if cfg.get("cache_stage3"):
        from .cache import CachedDataset
        return CachedDataset(cfg, *args, **kwargs)
    return FaceDataset(cfg, *args, **kwargs)


def forward_batch(model, inputs, cfg):
    return model.from_stage3(inputs) if cfg.get("cache_stage3") else model(inputs)


def select_device(name, require_gpu=False):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 Python 环境没有可用 CUDA。请在已配置 GPU 版 PyTorch 的训练环境运行。")
    if require_gpu and device.type != "cuda":
        raise ValueError("正式 ResNet50 实验要求 CUDA；本机请先运行 smoke 进行结构检查。")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return device


def encode(model, cfg, rows, indices, rate, device):
    dataset = make_dataset(cfg, rows, indices, rate=rate)
    loader = DataLoader(dataset, batch_size=cfg["evaluation"]["batch_size"], shuffle=False,
                        num_workers=cfg["train"]["workers"], pin_memory=device.type == "cuda")
    chunks = []
    model.eval()
    with torch.inference_mode():
        for images, _ in loader:
            chunks.append(forward_batch(model, images.to(device, non_blocking=True), cfg).float().cpu().numpy())
    return np.concatenate(chunks)


def scored_rates(model, cfg, rows, pairs, device):
    indices = np.unique(pairs)
    positions = np.searchsorted(indices, pairs)
    clean = encode(model, cfg, rows, indices.tolist(), 0.0, device)
    scores = {}
    for rate in [0.0] + cfg["mask_rates"]:
        probe = clean if rate == 0 else encode(model, cfg, rows, indices.tolist(), rate, device)
        scores[str(rate)] = np.clip((clean[positions[:, 0]] * probe[positions[:, 1]]).sum(axis=1), -1, 1).astype(np.float64)
    return scores


def validate(model, cfg, rows, pairs, labels, device):
    scores = scored_rates(model, cfg, rows, pairs, device)
    combined = np.concatenate(list(scores.values()))
    repeated_labels = np.tile(labels, len(scores))
    threshold = calibrate_threshold(repeated_labels, combined)
    far_threshold = threshold_for_far(combined[repeated_labels == 0], cfg["evaluation"]["far_target"])
    by_rate = {rate: verification_metrics(labels, values, threshold) for rate, values in scores.items()}
    return {"mean_eer": float(np.mean([m["eer"] for m in by_rate.values()])),
            "threshold": threshold, "far_threshold": far_threshold, "by_rate": by_rate,
            "positive_pairs_per_rate": int(np.sum(labels == 1)), "negative_pairs_per_rate": int(np.sum(labels == 0)),
            "far_calibration": "one threshold from validation scores pooled over the declared occlusion mixture"}


def provenance(cfg, metadata):
    from .assets import verify_assets

    verify_assets(cfg)
    package = Path(__file__).resolve().parent
    sources = [package / f"{name}.py" for name in ["config", "data", "engine", "images", "metrics", "models", "protocol", "cache", "local_data"]]
    sources += [package.parent / f"{name}.py" for name in ["common", "metrics", "vision"]]
    code_hash = hashlib.sha256()
    for path in sources:
        code_hash.update(path.read_text(encoding="utf-8").replace("\r\n", "\n").encode())
    extra = {}
    if cfg.get("cache_stage3"):
        from .cache import validate_cache
        extra["stage3_cache_sha256"] = validate_cache(cfg, metadata, verify_content=True)["sha256"]
    return {**extra, "config_signature": signature(cfg), "manifest_sha256": metadata["manifest_sha256"],
            "code_sha256": code_hash.hexdigest(),
            "initial_weights_sha256": sha256(cfg["paths"]["initial_weights"]),
            "assets_metadata_sha256": sha256(cfg["paths"]["assets"] / "sources.json")}


def check_provenance(saved, expected):
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError(f"实验来源不匹配：{key}。请使用新的实验输出目录，不能混用结果。")


def save_torch(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def train(cfg, variant, seed, device_name="cuda", resume=False):
    device = select_device(device_name, require_gpu=cfg.get("protocol") != "lfw_identity_holdout_local")
    if variant not in cfg["variants"] or seed not in cfg["seeds"]:
        raise ValueError("变体和随机种子必须在实验配置中预先登记。")
    if (cfg["paths"]["output"] / "frozen.json").exists():
        raise ValueError("本实验已固定并进入最终测试阶段。新增训练请使用新的 experiment 和 output。")
    seed_everything(seed, threads=cfg["train"].get("threads", 4))
    rows, metadata = load_manifest(cfg)
    expected = provenance(cfg, metadata)
    indices = [i for i, row in enumerate(rows) if row["split"] == "train"]
    class_ids = {person: i for i, person in enumerate(sorted({rows[i]["person"] for i in indices}))}
    if len(indices) < cfg["train"]["batch_size"]:
        raise ValueError("训练图片数小于批大小，无法生成有效训练批次。")
    pairs, labels = validation_pairs(cfg, rows)
    folder = cfg["paths"]["output"] / f"{variant}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "best.pt").exists() and not resume:
        raise ValueError("当前运行已有结果；中断恢复请使用 --resume，新实验请使用新的输出目录。")
    model, head = build_experiment(cfg, variant, len(class_ids), seed)
    model, head = model.to(device), head.to(device)
    settings = cfg["train"]
    trainable = [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=settings["learning_rate"],
                                 momentum=settings["momentum"], weight_decay=settings["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=settings["amp"] and device.type == "cuda")
    history, start_epoch, best = [], 0, float("inf")
    if resume:
        if not (folder / "last.pt").exists():
            raise FileNotFoundError("没有可恢复的 last.pt。")
        saved = torch.load(folder / "last.pt", map_location=device, weights_only=True)
        check_provenance(saved, expected)
        if saved["variant"] != variant or saved["seed"] != seed or saved["class_ids"] != class_ids:
            raise ValueError("恢复检查点的变体、种子或训练身份编号不一致。")
        model.load_state_dict(saved["model"])
        head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch, best, history = saved["epoch"], saved["best_eer"], saved["history"]
    started = time.perf_counter()
    for epoch in range(start_epoch, settings["epochs"]):
        warmup = settings["warmup_epochs"]
        factor = (epoch + 1) / max(1, warmup) if epoch < warmup else 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / max(1, settings["epochs"] - warmup)))
        learning_rate = settings["learning_rate"] * max(0.001, factor)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        dataset = make_dataset(cfg, rows, indices, training=True, epoch=epoch, class_ids=class_ids)
        generator = torch.Generator().manual_seed(seed + epoch * 1000)
        loader = DataLoader(dataset, batch_size=settings["batch_size"], shuffle=True, generator=generator,
                            num_workers=settings["workers"], pin_memory=device.type == "cuda", drop_last=True)
        model.train()
        head.train()
        total_loss, examples = 0.0, 0
        gradient_norms = []
        styles = Counter()
        epoch_started = time.perf_counter()
        for batch_number, (images, identity_labels, style_ids) in enumerate(loader, 1):
            styles.update(style_ids.tolist())
            images, identity_labels = images.to(device, non_blocking=True), identity_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=settings["amp"] and device.type == "cuda"):
                loss = F.cross_entropy(head(forward_batch(model, images, cfg), identity_labels), identity_labels)
            if not torch.isfinite(loss):
                raise RuntimeError("出现非有限训练损失，请检查数据和学习率；不会保存为正式结果。")
            scaler.scale(loss).backward()
            if settings.get("gradient_clip_norm"):
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(trainable, settings["gradient_clip_norm"], error_if_nonfinite=True)
                gradient_norms.append(float(norm))
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * len(images)
            examples += len(images)
            if batch_number % 100 == 0:
                print(f"{variant}/{seed} epoch {epoch + 1}: batch {batch_number}/{len(loader)}, loss {total_loss / examples:.4f}", flush=True)
        validation = validate(model, cfg, rows, pairs, labels, device)
        record = {"epoch": epoch + 1, "train_loss": total_loss / examples, "validation_mean_eer": validation["mean_eer"],
                  "validation_by_rate": validation["by_rate"],
                  "learning_rate": learning_rate, "training_examples": examples,
                  "max_gradient_norm_before_clipping": max(gradient_norms, default=0.0),
                  "clipped_batches": sum(g > settings.get("gradient_clip_norm", float("inf")) for g in gradient_norms),
                  "epoch_seconds": time.perf_counter() - epoch_started,
                  "clean_count": styles[0], **{f"{name}_count": styles[i + 1] for i, name in enumerate(STYLES)}}
        history.append(record)
        base = {**expected, "variant": variant, "seed": seed, "epoch": epoch + 1,
                "class_ids": class_ids, "model": model.state_dict(), "validation": validation}
        if validation["mean_eer"] < best:
            best = validation["mean_eer"]
            save_torch(folder / "best.pt", base)
        save_torch(folder / "last.pt", {**base, "head": head.state_dict(), "optimizer": optimizer.state_dict(),
                                        "scaler": scaler.state_dict(), "best_eer": best, "history": history})
        json_dump(folder / "history.json", history)
        print(f"{variant}/{seed} epoch {epoch + 1}: 验证平均 EER={validation['mean_eer']:.4f}", flush=True)
    json_dump(folder / "run.json", {**expected, "variant": variant, "seed": seed, "complete": True,
                                    "epochs": settings["epochs"], "best_validation_eer": best,
                                    "session_seconds": time.perf_counter() - started,
                                    "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                                    "torch": str(torch.__version__), "experiment_scope": cfg.get("protocol", "casia_lfw"),
                                    "training_mode": settings.get("mode", "full"),
                                    "trainable_embedding_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                                    "platform": platform.platform(), "num_training_identities": len(class_ids)})


def freeze(cfg):
    _, metadata = load_manifest(cfg)
    expected = provenance(cfg, metadata)
    runs = []
    for seed in cfg["seeds"]:
        for variant in cfg["variants"]:
            folder = cfg["paths"]["output"] / f"{variant}_seed{seed}"
            if not (folder / "run.json").exists() or not (folder / "best.pt").exists():
                raise FileNotFoundError(f"尚未完成登记的训练：{variant}/{seed}。不会提前用测试集选择模型。")
            run = json_load(folder / "run.json")
            check_provenance(run, expected)
            if not run.get("complete") or run["epochs"] != cfg["train"]["epochs"]:
                raise ValueError("训练尚未完成登记的轮数。")
            runs.append({"variant": variant, "seed": seed, "checkpoint_sha256": sha256(folder / "best.pt")})
    frozen = {**expected, "runs": runs,
              "selection_rule": "per-run minimum mean validation EER; thresholds calibrated on validation only",
              "test_access": "all registered runs finalized before final test evaluation"}
    path = cfg["paths"]["output"] / "frozen.json"
    if path.exists() and json_load(path) != frozen:
        raise ValueError("已有固定方案与当前模型不一致，不能覆盖。新实验请使用新的输出目录。")
    json_dump(path, frozen)
    print("所有登记模型已固定，可以进行最终测试。", flush=True)


def inference_benchmark(model, cfg, device):
    batch = torch.zeros(1, 3, cfg["image_size"], cfg["image_size"], device=device)
    model.eval()
    durations = []
    with torch.inference_mode():
        for _ in range(10):
            model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for _ in range(30):
            start = time.perf_counter()
            model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            durations.append(time.perf_counter() - start)
    return {"embedding_parameters": sum(p.numel() for p in model.parameters()),
            "median_inference_ms": float(np.median(durations) * 1000),
            "p95_inference_ms": float(np.percentile(durations, 95) * 1000),
            "batch_size": 1, "precision": "float32", "image_size": cfg["image_size"],
            "scope": "embedding network only; excludes detection, disk IO and ArcFace training classifier",
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}


def evaluate(cfg, device_name="cuda"):
    device = select_device(device_name)
    seed_everything(cfg["seeds"][0], threads=4)
    rows, metadata = load_manifest(cfg)
    expected = provenance(cfg, metadata)
    frozen_path = cfg["paths"]["output"] / "frozen.json"
    if not frozen_path.exists():
        raise FileNotFoundError("请先完成所有登记训练并执行 freeze，然后再打开测试集成绩。")
    frozen = json_load(frozen_path)
    check_provenance(frozen, expected)
    registered = sorted((variant, seed) for variant in cfg["variants"] for seed in cfg["seeds"])
    if sorted((run["variant"], run["seed"]) for run in frozen["runs"]) != registered:
        raise ValueError("固定方案不包含全部登记实验，不能选择性汇报成绩。")
    test_indices = [i for i, row in enumerate(rows) if row["split"] == "test"]
    local = cfg.get("protocol") == "lfw_identity_holdout_local"
    if local:
        standard_pairs, standard_labels = sample_pairs(rows, test_indices,
            cfg["evaluation"]["local_test_positive_pairs"], cfg["evaluation"]["local_test_negative_pairs"],
            cfg["split_seed"] + 8000)
        protocol = {"official_pairs_total": None, "used_pairs": len(standard_pairs), "skipped_pairs": [],
                    "protocol_note": "LFW internal identity holdout; custom balanced pairs; not official benchmark"}
    else:
        standard_pairs, standard_labels, protocol = official_lfw_pairs(cfg, rows)
    if set(standard_labels.tolist()) != {0, 1}:
        raise ValueError("有效 LFW 配对不足。")
    extended_pairs, extended_labels = sample_pairs(rows, test_indices, 1,
        cfg["evaluation"]["extended_test_negative_pairs"], cfg["split_seed"] + 9000)
    negatives = extended_pairs[extended_labels == 0]
    positives = standard_pairs[standard_labels == 1]
    balanced_name = "lfw_local_balanced_custom" if local else "lfw_official_pairs_external_threshold"
    extended_name = "lfw_local_extended_custom" if local else "lfw_extended_impostors_custom"
    protocols = {balanced_name: (standard_pairs, standard_labels),
                 extended_name: (np.concatenate([positives, negatives]),
                                                   np.concatenate([np.ones(len(positives), dtype=int), np.zeros(len(negatives), dtype=int)]))}
    score_folder = cfg["paths"]["output"] / "pair_scores"
    score_folder.mkdir(parents=True, exist_ok=True)
    for name, (pairs, labels) in protocols.items():
        np.savez_compressed(score_folder / f"{name}_pairs.npz", pairs=pairs, labels=labels)
    results, curves, benchmarks = [], [], []
    for run in frozen["runs"]:
        variant, seed = run["variant"], run["seed"]
        folder = cfg["paths"]["output"] / f"{variant}_seed{seed}"
        if sha256(folder / "best.pt") != run["checkpoint_sha256"]:
            raise ValueError("固定方案后模型文件被修改，拒绝混用旧测试协议。")
        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        check_provenance(saved, expected)
        model, _ = build_experiment(cfg, variant, len(saved["class_ids"]), seed, load_pretrained=False)
        model.load_state_dict(saved["model"])
        model.to(device)
        benchmarks.append({"variant": variant, "seed": seed, **inference_benchmark(model, cfg, device)})
        all_indices = np.unique(np.concatenate([pair for pair, _ in protocols.values()]))
        clean = encode(model, cfg, rows, all_indices.tolist(), 0.0, device)
        for rate in [0.0] + cfg["mask_rates"]:
            probe = clean if rate == 0 else encode(model, cfg, rows, all_indices.tolist(), rate, device)
            for name, (pairs, labels) in protocols.items():
                positions = np.searchsorted(all_indices, pairs)
                scores = np.clip((clean[positions[:, 0]] * probe[positions[:, 1]]).sum(axis=1), -1, 1).astype(np.float64)
                np.savez_compressed(score_folder / f"{variant}_seed{seed}_{name}_rate{rate}.npz", scores=scores)
                result = {"variant": variant, "seed": seed, "protocol": name, "occlusion_rate": rate,
                          **verification_metrics(labels, scores, saved["validation"]["threshold"]),
                          **low_far_summary(labels, scores, saved["validation"]["far_threshold"],
                                             cfg["evaluation"]["far_target"], cfg["evaluation"]["low_far_min_negative_pairs"])}
                results.append(result)
                fpr, tpr, _ = roc_curve(labels, scores)
                curves.append({"variant": variant, "seed": seed, "protocol": name, "rate": rate,
                               "fpr": fpr.tolist(), "tpr": tpr.tolist()})
                print(f"{variant}/{seed} {name} mask={rate:.0%}: BA={result['balanced_accuracy']:.3f}, EER={result['eer']:.3f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    output = cfg["paths"]["output"]
    json_dump(output / "evaluation.json", {**expected, "results": results, "benchmarks": benchmarks,
                                          "experiment_scope": cfg.get("protocol", "casia_lfw"),
                                          "frozen_sha256": sha256(frozen_path),
                                          "lfw_pair_coverage": protocol, "curves": curves, "formal_training_completed": True})
    with (output / "results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
