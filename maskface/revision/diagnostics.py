from __future__ import annotations

import argparse
import time
from collections import defaultdict

import torch
from torch.nn import functional as F

from maskface.common import json_dump, seed_everything

from .data import OUTPUT, TrainingDataset, read_rows
from .engine import batch_from_dataset, restoration_loss
from .models import RecognitionModel, make_head, set_margin


def overfit():
    seed_everything(42)
    groups = defaultdict(list)
    for row in read_rows():
        if row["split"] == "train":
            groups[row["person"]].append(row)
    chosen = [rows[:4] for rows in groups.values() if len(rows) >= 4][:4]
    rows = [r for group in chosen for r in group]
    dataset = TrainingDataset(rows=rows)
    batch = batch_from_dataset(dataset, list(range(len(dataset))), "cpu")
    model = RecognitionModel("B").train()
    head = make_head(4, margin=0)
    optimizer = torch.optim.AdamW([{"params": [p for p in model.parameters() if p.requires_grad], "lr": .0002},
                                  {"params": head.parameters(), "lr": .002}], weight_decay=.0001)
    early = model.encoder.backbone.conv1.weight.detach().clone()
    high = model.encoder.backbone.layer4[0].conv1.weight.detach().clone()
    history, started = [], time.perf_counter()
    for step in range(101):
        optimizer.zero_grad(set_to_none=True)
        set_margin(head, .3 * min(1., step / 30))
        output = model(batch["image"])["embedding"]
        loss = F.cross_entropy(head(output, batch["identity"]), batch["identity"])
        accuracy = (F.linear(output, F.normalize(head.weight, dim=1)).argmax(1) == batch["identity"]).float().mean().item()
        if step % 20 == 0:
            history.append({"step": step, "loss": loss.item(), "accuracy": accuracy})
            print(f"Overfit diagnostic {step}/100 loss={loss.item():.4f} ID={accuracy:.1%}", flush=True)
        if step == 100:
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.)
        optimizer.step()
    report = {"purpose": "training-subset implementation diagnostic, not validation or final accuracy",
              "images": len(rows), "identities": 4, "history": history, "seconds": time.perf_counter() - started,
              "early_weights_unchanged": bool(torch.equal(early, model.encoder.backbone.conv1.weight)),
              "layer4_mean_absolute_update": (high - model.encoder.backbone.layer4[0].conv1.weight).abs().mean().item(),
              "passed": accuracy >= .95 and torch.equal(early, model.encoder.backbone.conv1.weight)}
    json_dump(OUTPUT / "diagnostics/overfit.json", report)
    if not report["passed"]:
        raise RuntimeError("Small-subset learning diagnostic failed; do not expand training")


def benchmark():
    seed_everything(42)
    dataset = TrainingDataset()
    model = RecognitionModel("ART").train()
    target = RecognitionModel("B").encoder.eval().requires_grad_(False)
    head = make_head(len(dataset.people))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + list(head.parameters()), lr=.0001)
    times, prep_times = [], []
    for step in range(103):
        started = time.perf_counter()
        batch = batch_from_dataset(dataset, [(step * 8 + i) % len(dataset) for i in range(8)], "cpu")
        data_seconds = time.perf_counter() - started
        optimizer.zero_grad(set_to_none=True)
        output = model(batch["image"])
        loss = F.cross_entropy(head(output["embedding"], batch["identity"]), batch["identity"])
        loss = loss + .05 * F.binary_cross_entropy_with_logits(output["attribute"], batch["attribute"].float())
        recovery, _ = restoration_loss(output["restoration"], batch, target)
        (loss + recovery).backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.)
        optimizer.step()
        if step >= 3:
            times.append(time.perf_counter() - started)
            prep_times.append(data_seconds)
        if step % 20 == 0:
            print(f"Full ART benchmark {step}/103", flush=True)
    report = {"purpose": "latency only; benchmark weights discarded", "warmup_steps_excluded": 3,
              "measured_steps": len(times), "actual_batch_size": 8, "threads": 4,
              "full_pipeline_seconds_per_step": sum(times) / len(times),
              "data_preparation_seconds_per_step": sum(prep_times) / len(prep_times),
              "training_images": len(dataset), "approx_epoch_seconds": sum(times) / len(times) * len(dataset) / 8,
              "effective_batch32_note": "Measured optimizer batch is 8; formal microbatch8 accumulation4 requires separate optimizer timing. Epoch estimate includes the full restoration/identity/attribute pipeline and input generation.",
              "target_encoder": "ImageNet-initialized own R18, latency diagnostic only, not a trained restoration target"}
    json_dump(OUTPUT / "diagnostics/latency.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["overfit", "benchmark"])
    args = parser.parse_args()
    overfit() if args.action == "overfit" else benchmark()
