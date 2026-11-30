from __future__ import annotations

import gc
import json
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from maskface.common import json_dump, seed_everything

from .assets import verify_assets
from .data import load_manifest
from .engine import select_device
from .images import STYLES, FaceDataset, MaskRenderer
from .models import build_experiment


def status(cfg):
    paths = cfg["paths"]
    result = {
        "torch": str(torch.__version__), "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "training_data_directory_present": paths["training_root"].is_dir(),
        "identity_mapping_present": paths["identity_map"].is_file(),
        "prepared_manifest_present": (paths["prepared"] / "manifest.jsonl").exists(),
        "initial_weights_present": paths["initial_weights"].is_file(),
        "frozen_experiment_present": (paths["output"] / "frozen.json").exists(),
        "formal_evaluation_present": (paths["output"] / "evaluation.json").exists(),
        "note": "文件存在只是进度提示；正式训练仍须通过数据与资源校验。",
    }
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return result


def preview(cfg, image_path):
    from PIL import Image, ImageDraw

    from maskface.vision import FaceDetector

    face, _, _, _ = FaceDetector().face(image_path)
    face = face.resize((cfg["image_size"], cfg["image_size"]))
    renderer = MaskRenderer(cfg["paths"]["assets"])
    rates = [0.0] + cfg["mask_rates"]
    canvas = Image.new("RGB", (len(rates) * 200, len(STYLES) * 232), "white")
    draw = ImageDraw.Draw(canvas)
    measurements = []
    for row, style in enumerate(STYLES):
        for column, rate in enumerate(rates):
            masked, actual = renderer.render(face, style, rate, 42) if rate else (face, 0.0)
            canvas.paste(masked.resize((192, 192)), (column * 200 + 4, row * 232 + 4))
            draw.text((column * 200 + 4, row * 232 + 200), f"{style}: target {rate:.0%}, actual {actual:.1%}", fill="black")
            measurements.append({"style": style, "target": rate, "measured": actual})
    destination = cfg["paths"]["output"] / "mask_preview.jpg"
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, quality=95)
    json_dump(destination.with_suffix(".json"), {"source": str(image_path), "measurements": measurements,
              "note": "Coverage uses whole aligned crop area, alpha >= 128. 70% is a stress condition, not ordinary wear."})
    print(f"口罩外观检查图：{destination}", flush=True)


def smoke(cfg, device_name="cpu"):
    device = select_device(device_name)
    seed_everything(42, threads=4)
    pretrained = cfg["paths"]["initial_weights"].exists()
    if pretrained:
        verify_assets(cfg)
    results = []
    for variant in ["baseline", "cbam"]:
        started = time.perf_counter()
        model, head = build_experiment(cfg, variant, 5, 42, load_pretrained=pretrained)
        model, head = model.to(device), head.to(device)
        images = torch.randn(2, 3, cfg["image_size"], cfg["image_size"], device=device)
        labels = torch.tensor([0, 1], device=device)
        embeddings = model(images)
        loss = F.cross_entropy(head(embeddings, labels), labels)
        loss.backward()
        gradients = [p.grad for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
        if not torch.isfinite(loss) or not all(g is not None and torch.isfinite(g).all() for g in gradients):
            raise ValueError(f"{variant} 前向/反向检查失败。")
        if embeddings.shape != (2, cfg["embedding_dim"]) or not torch.allclose(
                embeddings.norm(dim=1), torch.ones(2, device=device), atol=1e-5):
            raise ValueError("特征形状或单位化检查失败。")
        results.append({"variant": variant, "embedding_shape": list(embeddings.shape),
                        "embedding_parameters": sum(p.numel() for p in model.parameters()),
                        "finite_gradients": True, "seconds": time.perf_counter() - started})
        del model, head, images, embeddings, loss, gradients
        gc.collect()
    result = {"kind": "software_smoke_only", "formal_training_completed": False,
              "imagenet_weights_loaded": pretrained,
              "device": str(device), "results": results,
              "note": "随机张量检查程序是否可训练，不代表任何人脸识别准确率。"}
    json_dump(cfg["paths"]["output"] / "smoke.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def pilot(cfg, device_name="cuda", steps=20):
    if steps < 3:
        raise ValueError("试跑至少需要 3 个批次（前 2 批预热）。")
    device = select_device(device_name, require_gpu=True)
    seed_everything(cfg["seeds"][0], threads=4)
    verify_assets(cfg)
    rows, _ = load_manifest(cfg)
    indices = [i for i, row in enumerate(rows) if row["split"] == "train"]
    class_ids = {name: i for i, name in enumerate(sorted({rows[i]["person"] for i in indices}))}
    settings = cfg["train"]
    loader = DataLoader(FaceDataset(cfg, rows, indices, training=True, class_ids=class_ids),
                        batch_size=settings["batch_size"], shuffle=True, num_workers=settings["workers"],
                        pin_memory=True, drop_last=True)
    if len(loader) < steps:
        raise ValueError(f"训练数据只能组成 {len(loader)} 个批次，请减少 --steps 或增加数据。")
    model, head = build_experiment(cfg, "cbam", len(class_ids), cfg["seeds"][0])
    model, head = model.to(device), head.to(device)
    optimizer = torch.optim.SGD(list(model.parameters()) + list(head.parameters()),
                                lr=settings["learning_rate"], momentum=settings["momentum"])
    scaler = torch.cuda.amp.GradScaler(enabled=settings["amp"])
    torch.cuda.reset_peak_memory_stats(device)
    measured_start = None
    losses = []
    for index, (images, labels, _) in enumerate(loader):
        if index == 2:
            torch.cuda.synchronize(device)
            measured_start = time.perf_counter()
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=settings["amp"]):
            loss = F.cross_entropy(head(model(images), labels), labels)
        if not torch.isfinite(loss):
            raise ValueError("试跑出现非有限损失，请先排查数据、学习率和混合精度设置。")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
        print(f"GPU 试跑 {index + 1}/{steps}，loss={losses[-1]:.4f}", flush=True)
        if index + 1 >= steps:
            break
    torch.cuda.synchronize(device)
    seconds_per_batch = (time.perf_counter() - measured_start) / (steps - 2)
    result = {"kind": "hardware_pilot_only", "formal_training_completed": False,
              "gpu": torch.cuda.get_device_name(device), "steps": steps, "losses": losses,
              "seconds_per_batch": seconds_per_batch, "batches_per_epoch": len(loader),
              "estimated_training_epoch_minutes": seconds_per_batch * len(loader) / 60,
              "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
              "note": "粗略耗时估计，不含每轮验证及保存时间；试跑模型丢弃，正式训练从相同初始权重重新开始。"}
    json_dump(cfg["paths"]["output"] / "pilot.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return result
