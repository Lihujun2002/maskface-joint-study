from __future__ import annotations

import csv
import time

import numpy as np
import torch
from torch.nn import functional as F

from .common import json_dump
from .data import load_features
from .model import MaskAdapter


def train(cfg):
    data = load_features(cfg)
    vectors = torch.from_numpy(data["features"])
    clean = {str(data["original_id"][i]): i for i in np.flatnonzero(data["rate"] == 0)}
    target_indices = [clean[str(original)] for original in data["original_id"]]
    targets = vectors[target_indices]
    labels = torch.from_numpy((data["rate"] > 0).astype(np.float32))
    train_indices = torch.from_numpy(np.flatnonzero(data["split"] == "train"))
    val_indices = torch.from_numpy(np.flatnonzero(data["split"] == "val"))
    settings = cfg["train"]
    model = MaskAdapter(settings["hidden_dim"])
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    positive = float(labels[train_indices].sum())
    pos_weight = torch.tensor((len(train_indices) - positive) / positive)
    best, patience = float("inf"), 0
    history = []
    started = time.perf_counter()

    def loss(indices):
        corrected, logits = model(vectors[indices])
        identity = (1 - (corrected * targets[indices]).sum(dim=-1)).mean()
        mask = F.binary_cross_entropy_with_logits(logits, labels[indices], pos_weight=pos_weight)
        return identity + settings["mask_loss_weight"] * mask, identity, mask

    checkpoint = cfg["paths"]["checkpoint"]
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        order = train_indices[torch.randperm(len(train_indices))]
        total = 0.0
        for indices in order.split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            objective, _, _ = loss(indices)
            if not torch.isfinite(objective):
                raise RuntimeError("训练出现非有限损失，停止以避免保存无效模型。")
            objective.backward()
            optimizer.step()
            total += float(objective.detach()) * len(indices)
        model.eval()
        with torch.inference_mode():
            val_total, val_identity, val_mask = loss(val_indices)
        row = {"epoch": epoch, "train_loss": total / len(order), "val_loss": float(val_total),
               "val_identity_loss": float(val_identity), "val_mask_loss": float(val_mask)}
        history.append(row)
        print(f"轮次 {epoch:02d}: train={row['train_loss']:.5f}, val={row['val_loss']:.5f}", flush=True)
        if row["val_loss"] < best - 1e-7:
            best, patience = row["val_loss"], 0
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"state_dict": model.state_dict(), "hidden_dim": settings["hidden_dim"],
                        "epoch": epoch, "val_loss": best, "seed": cfg["seed"], "settings": settings,
                        "manifest_sha256": str(data["manifest_sha256"]),
                        "weights_sha256": str(data["weights_sha256"])}, temporary)
            temporary.replace(checkpoint)
        else:
            patience += 1
        if patience >= settings["patience"]:
            print("验证损失不再改善，提前停止。", flush=True)
            break
    with (cfg["paths"]["artifacts"] / "training_history.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    json_dump(cfg["paths"]["artifacts"] / "training.json", {
        "epochs_run": len(history), "best_val_loss": best, "seconds": time.perf_counter() - started,
        "parameters_trained": sum(p.numel() for p in model.parameters()),
        "train_images": len(train_indices), "validation_images": len(val_indices),
        "backbone_frozen": True, "settings": settings, "seed": cfg["seed"],
    })
