"""Retain pretrained embedding learning rate while training the new heads; same model and data."""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from maskface.common import ROOT, json_dump, seed_everything, sha256

from .data import FOLDER as LFW_FOLDER
from .data import OUTPUT
from .engine import atomic_checkpoint, batch_from_dataset, ssim_loss
from .mixed import CONFIG, FOLDER, MixedTrainingDataset, MixedValidation
from .models import make_head, set_margin
from .paired_views import TrainingCounterparts
from .tuned_models import RecognitionModel


def recovery_loss(result, batch, target, pixel_weight, region_weight=.1, structural_weight=.05, identity_weight=.1):
    paired = batch["paired"].bool()
    if not paired.any():
        return result["image"].sum() * 0, 0, {}
    image, clean, mask = result["image"][paired], batch["clean"][paired], batch["mask"][paired]
    dimensions = (1, 2, 3)
    difference = (image - clean).abs()
    # Average image-wise losses; accumulation can then exactly weight by the
    # number of eligible paired images in the complete effective batch.
    region_l1 = (difference * mask).sum(dimensions) / (3 * mask.sum(dimensions)).clamp_min(1)
    visible_l1 = (difference * (1 - mask)).sum(dimensions) / (3 * (1 - mask).sum(dimensions)).clamp_min(1)
    pixel = (region_l1 + visible_l1).mean()
    region = F.binary_cross_entropy_with_logits(result["region_logits"][paired], mask)
    structural = ssim_loss(image, clean)
    with torch.no_grad():
        clean_embedding = target(clean)[0]
    identity = (1 - (target(image)[0] * clean_embedding).sum(1)).mean()
    return pixel_weight * pixel + region_weight * region + structural_weight * structural + identity_weight * identity, int(paired.sum()), {
        "pixel": pixel.item(), "region": region.item(), "one_minus_ssim": structural.item(), "identity_preservation": identity.item()}


def source_specification(args):
    folder = Path(__file__).parent
    files = [folder / name for name in ["models.py", "tuned_models.py", "geometry.py", "mixed.py", "evaluation.py", "tuned_engine.py", "paired_engine.py", "conservative_engine.py", "paired_views.py", "engine.py"]]
    return {"implementation": "regional_attribute_v3", "training_engine": "conservative_engine", "clean_views": "one pixel-paired clean view per synthetic sample plus one same-identity clean photo per real mask, in every arm; real counterparts are classification-only; no new loss or inference input", "arguments": vars(args), "small_config_sha256": sha256(CONFIG), "training_manifest_sha256": sha256(FOLDER / "train.json"),
            "selection_sha256": sha256(FOLDER / "selection.json"),
            "lfw_manifest_sha256": sha256(LFW_FOLDER / "manifest.json"),
            "lfw_validation_pairs_sha256": sha256(LFW_FOLDER / "evaluation/validation/pairs.json"),
            "quality_decisions_sha256": sha256(ROOT / "configs/rmfrd_quality_decisions.json"),
            "geometry_decisions_sha256": sha256(ROOT / "configs/rmfrd_geometry_decisions_v2.json"),
            "real_validation_pairs_sha256": sha256(FOLDER / "real_validation_pairs.json"),
            "identity_initial_sha256": sha256(args.initial),
            "identity_initial_specification_sha256": sha256(Path(args.initial).with_name("specification.json")),
            "restorer_initial_sha256": sha256(args.restoration_initial) if args.restoration_initial else None,
            "restorer_initial_specification_sha256": sha256(Path(args.restoration_initial).with_name("specification.json")) if args.restoration_initial else None,
            "code": {p.name: sha256(p) for p in files}, "selection": "eight-level validation mean TAR, EER as tie-breaker" if args.stage == "comparison" else "validation mean reconstruction L1 plus 0.1*(1-SSIM) on one photo per validation identity",
            "status": "development_candidate; final test access forbidden until separately frozen",
            "seed_scope": "fine-tuning variation conditional on one fixed shared identity/restorer initialization"}


def initialize(args, dataset, device):
    shared = torch.load(args.initial, map_location=device, weights_only=True)
    original_classes = json.loads(Path(args.initial).with_name("specification.json").read_text("utf-8"))["classes"]
    mapping = {person: i for i, person in enumerate(original_classes)}
    model = RecognitionModel(args.variant, args.seed).to(device)
    state = {k: v for k, v in shared["model"].items() if k in model.state_dict() and not k.startswith("encoder.attention.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith(("encoder.attention.", "restorer.", "attribute.")) for k in missing):
        raise ValueError("Shared identity initialization is incompatible")
    head = make_head(len(dataset.people), args.seed, margin=0).to(device)
    with torch.no_grad():
        for i, person in enumerate(dataset.people):
            old = mapping.get(person, mapping.get(person.removeprefix("lfw:")))
            if old is not None:
                head.weight[i].copy_(shared["head"]["weight"][old])
    target = None
    if model.restorer is not None:
        target = RecognitionModel("B", args.seed).encoder.to(device)
        target.load_state_dict({k.removeprefix("encoder."): v for k, v in shared["model"].items() if k.startswith("encoder.")})
        target.requires_grad_(False).eval()
        if args.restoration_initial:
            restored = torch.load(args.restoration_initial, map_location=device, weights_only=True)
            model.restorer.load_state_dict({k.removeprefix("restorer."): v for k, v in restored["model"].items() if k.startswith("restorer.")})
        elif args.stage != "restorer":
            raise ValueError("AR/ART fine-tuning requires the common pretrained restorer")
    if args.stage == "restorer":
        if model.restorer is None or model.attribute is not None:
            raise ValueError("Restorer preparation requires AR")
        model.encoder.requires_grad_(False)
        head.requires_grad_(False)
    return model, head, target


def selection_key(score, stage):
    if stage == "comparison":
        return score["mean_tar"], -score["mean_eer"]
    return (-score["reconstruction_criterion"],)


def score_summary(score, stage):
    if stage == "comparison":
        return f"validation TAR={100*score['mean_tar']:.3f}% EER={100*score['mean_eer']:.3f}%"
    return f"reconstruction L1={score['mean_l1']:.4f} PSNR={score['mean_psnr']:.2f} SSIM={score['mean_ssim']:.4f}"


def reconstruction_validation(model, validation, batch_size=16):
    # Preparatory reconstruction learns to remove the mask; final recognition
    # models are still selected solely by identity validation TAR/EER.
    selected, seen = [], set()
    for i in sorted(range(len(validation.rows)), key=lambda i: validation.rows[i]["original_id"]):
        person = validation.rows[i]["person"]
        if person not in seen:
            selected.append(i)
            seen.add(person)
    training = model.training
    model.eval()
    l1, psnr, structural = [], [], []
    with torch.inference_mode():
        for level in range(9):
            for start in range(0, len(selected), batch_size):
                indices = selected[start:start + batch_size]
                image = torch.from_numpy(validation.images[indices, level].astype(np.float32) / 255)
                clean = torch.from_numpy(validation.images[indices, 0].astype(np.float32) / 255)
                restored = model.restorer(image)["image"]
                l1.extend((restored - clean).abs().mean((1, 2, 3)).tolist())
                psnr.extend((-10 * (restored - clean).square().mean((1, 2, 3)).clamp_min(1e-12).log10()).tolist())
                structural.extend([1 - float(ssim_loss(a[None], b[None])) for a, b in zip(restored, clean)])
    model.train(training)
    return {"mean_l1": float(np.mean(l1)), "mean_psnr": float(np.mean(psnr)), "mean_ssim": float(np.mean(structural)),
            "reconstruction_criterion": float(np.mean(l1) + .1 * (1 - np.mean(structural))),
            "validation_identities": len(selected), "images": len(l1), "split": "validation",
            "selection": "first original hash per identity, nine conditions; independent of model scores"}


def run(args):
    if args.stage == "comparison" and args.epochs < 1:
        raise ValueError("At least one comparison epoch is required")
    seed_everything(args.seed, args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = MixedTrainingDataset(args.seed)
    counterparts = TrainingCounterparts(dataset)
    folder = OUTPUT / "small_development" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    spec = {**source_specification(args), "classes": dataset.people, "device": str(device), "epochs": args.epochs}
    if (folder / "specification.json").exists():
        if json.loads((folder / "specification.json").read_text("utf-8")) != spec:
            raise ValueError("Run configuration or source changed; a new candidate name is required")
    else:
        json_dump(folder / "specification.json", spec)
    if (folder / "complete.json").exists():
        print(f"Already complete: {args.name}", flush=True)
        return
    model, head, target = initialize(args, dataset, device)
    if args.stage == "restorer":
        groups = [{"params": model.restorer.parameters(), "lr": args.restorer_lr}]
    else:
        groups = [{"params": list(model.encoder.backbone.layer3.parameters()) + list(model.encoder.backbone.layer4.parameters()) + list(model.encoder.embedding.parameters()), "lr": args.backbone_lr},
                  {"params": list(model.encoder.attention.parameters()) + list(head.parameters()), "lr": args.head_lr}]
        if model.attribute is not None:
            groups.append({"params": model.attribute.parameters(), "lr": args.head_lr})
        if model.restorer is not None:
            groups.append({"params": model.restorer.parameters(), "lr": args.restorer_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=.0001)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    validation = MixedValidation()
    start, history, best = 0, [], (-1., -1.)
    if (folder / "last.pt").exists():
        checkpoint = torch.load(folder / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        head.load_state_dict(checkpoint["head"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start, history, best = checkpoint["epoch"], checkpoint["history"], tuple(checkpoint["best_key"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
    else:
        score = validation.evaluate(model) if args.stage == "comparison" else reconstruction_validation(model, validation)
        best = selection_key(score, args.stage)
        history.append({"epoch": 0, "validation": score})
        atomic_checkpoint(folder / "best.pt", {"model": model.state_dict(), "head": head.state_dict(), "epoch": 0, "validation": score})
        json_dump(folder / "history.json", history)
        print(f"{args.name} epoch 0: {score_summary(score, args.stage)}", flush=True)
    for epoch in range(start + 1, args.epochs + 1):
        started = time.perf_counter()
        dataset.epoch = epoch + args.input_epoch_offset
        dataset.prepare_cache()
        cache_seconds = time.perf_counter() - started
        model.train()
        fraction = (epoch - 1) / max(1, args.epochs - 1)
        factor = args.final_lr_ratio + (1 - args.final_lr_ratio) * (1 + math.cos(math.pi * fraction)) / 2
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor
        set_margin(head, .3 * min(1., (epoch - 1) / 3))
        totals, counts, correct, examples = Counter(), Counter(), 0, 0
        for begin in range(0, len(dataset), args.batch_size):
            indices = np.arange(begin, min(begin + args.batch_size, len(dataset)))
            effective = counterparts.append(batch_from_dataset(dataset, indices, device),
                                            [dataset.metadata[int(i)] for i in indices])
            effective_size = len(effective["identity"])
            paired_total = int(effective["paired"].sum())
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, effective_size, args.microbatch):
                batch = {key: value[offset:offset + args.microbatch] for key, value in effective.items()}
                if args.stage == "restorer":
                    valid = batch["paired"].bool()
                    if not valid.any():
                        continue
                    batch = {key: value[valid] for key, value in batch.items()}
                n = len(batch["identity"])
                if args.stage == "restorer":
                    output = {"restoration": model.restorer(batch["image"]), "attribute": None}
                    loss = output["restoration"]["image"].sum() * 0
                else:
                    output = model(batch["image"])
                    identity = F.cross_entropy(head(output["embedding"], batch["identity"]), batch["identity"])
                    loss = identity * n / effective_size
                    totals["arcface"] += identity.item() * n
                    counts["arcface"] += n
                    with torch.no_grad():
                        prediction = F.linear(output["embedding"], F.normalize(head.weight, dim=1)).argmax(1)
                        correct += int((prediction == batch["identity"]).sum())
                if output["attribute"] is not None:
                    extra = sum(round(len(dataset) * dataset.cfg["domain_probabilities"][key]) for key in ["synthetic", "real_masked"])
                    positive = dataset.attribute_positive_probability * len(dataset) / (len(dataset) + extra)
                    weight = torch.where(batch["attribute"] > 0, .5 / positive, .5 / (1 - positive))
                    attribute = F.binary_cross_entropy_with_logits(output["attribute"], batch["attribute"].float(), weight=weight)
                    loss = loss + args.attribute_weight * attribute * n / effective_size
                    totals["attribute"] += attribute.item() * n
                    counts["attribute"] += n
                if output["restoration"] is not None:
                    recovery, eligible, components = recovery_loss(output["restoration"], batch, target, args.pixel_weight, args.region_weight, args.structural_weight, args.identity_weight)
                    loss = loss + recovery * eligible / max(1, paired_total)
                    for k, v in components.items():
                        totals[k] += v * eligible
                        counts[k] += eligible
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite development loss")
                loss.backward()
                examples += n
            norm = torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 1.)
            if not torch.isfinite(norm):
                raise FloatingPointError("Non-finite development gradients")
            optimizer.step()
            if begin % 512 == 0:
                print(f"{args.name} epoch {epoch}: {begin}/{len(dataset)}", flush=True)
        record = {"epoch": epoch, "input_epoch": dataset.epoch, "base_examples": len(dataset), "additional_clean_examples": sum(r["domain"] in {"synthetic", "real_masked"} for r in dataset.metadata), "training_seconds_including_cache": time.perf_counter() - started,
                  "input_cache_seconds": cache_seconds, "examples": examples,
                  "learning_rates": [g["lr"] for g in optimizer.param_groups],
                  "components": {k: v / counts[k] for k, v in totals.items()},
                  "train_identity_accuracy": correct / examples if args.stage != "restorer" else None,
                  "domain_counts": dict(Counter(r["domain"] for r in dataset.metadata))}
        if epoch % 2 == 0 or epoch == args.epochs:
            score = validation.evaluate(model) if args.stage == "comparison" else reconstruction_validation(model, validation)
            record["validation"] = score
            key = selection_key(score, args.stage)
            if key > best:
                best = key
                atomic_checkpoint(folder / "best.pt", {"model": model.state_dict(), "head": head.state_dict(), "epoch": epoch, "validation": score})
            print(f"{args.name} epoch {epoch}: {score_summary(score, args.stage)}", flush=True)
        history.append(record)
        json_dump(folder / "history.json", history)
        atomic_checkpoint(folder / "last.pt", {"model": model.state_dict(), "head": head.state_dict(), "optimizer": optimizer.state_dict(),
                          "epoch": epoch, "best_key": best, "history": history, "torch_rng_state": torch.get_rng_state()})
    json_dump(folder / "complete.json", {"epochs": args.epochs, "best_key": best, "best_sha256": sha256(folder / "best.pt"),
              "status": "development_finished_not_final_tested", "source_specification_sha256": sha256(folder / "specification.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--variant", choices=["B", "A", "AT", "AR", "ART"], default="B")
    parser.add_argument("--stage", choices=["comparison", "restorer"], default="comparison")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--input-epoch-offset", type=int, default=0)
    parser.add_argument("--initial", required=True)
    parser.add_argument("--restoration-initial")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--backbone-lr", type=float, default=.00001)
    parser.add_argument("--head-lr", type=float, default=.001)
    parser.add_argument("--restorer-lr", type=float, default=.00001)
    parser.add_argument("--attribute-weight", type=float, default=.1)
    parser.add_argument("--pixel-weight", type=float, default=.2)
    parser.add_argument("--region-weight", type=float, default=.1)
    parser.add_argument("--structural-weight", type=float, default=.05)
    parser.add_argument("--identity-weight", type=float, default=.1)
    parser.add_argument("--final-lr-ratio", type=float, default=.1)
    run(parser.parse_args())
