from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from maskface.common import ROOT, json_dump, seed_everything, sha256

from .data import FOLDER, OUTPUT, TrainingDataset
from .evaluation import ValidationInputs
from .models import RecognitionModel, make_head, set_margin


def ssim_loss(a, b):
    mean_a, mean_b = F.avg_pool2d(a, 7, 1), F.avg_pool2d(b, 7, 1)
    var_a = F.avg_pool2d(a.square(), 7, 1) - mean_a.square()
    var_b = F.avg_pool2d(b.square(), 7, 1) - mean_b.square()
    covariance = F.avg_pool2d(a * b, 7, 1) - mean_a * mean_b
    ratio = ((2 * mean_a * mean_b + .01 ** 2) * (2 * covariance + .03 ** 2)
             / ((mean_a.square() + mean_b.square() + .01 ** 2) * (var_a + var_b + .03 ** 2)))
    return 1 - ratio.mean()


def restoration_loss(result, batch, target_encoder, pixel_weight=.1):
    valid = batch["paired"].bool()
    if not valid.any():
        return result["image"].sum() * 0, {}
    image, clean, mask = result["image"][valid], batch["clean"][valid], batch["mask"][valid]
    error = (image - clean).abs()
    region_l1 = (error * mask).sum() / (3 * mask.sum()).clamp_min(1)
    visible_l1 = (error * (1 - mask)).sum() / (3 * (1 - mask).sum()).clamp_min(1)
    pixel = region_l1 + visible_l1
    region = F.binary_cross_entropy_with_logits(result["region_logits"][valid], mask)
    structure = ssim_loss(image, clean)
    with torch.no_grad():
        target = target_encoder(clean)[0]
    # Keep autograd through the fixed encoder into the generated pixels.
    identity = (1 - (target_encoder(image)[0] * target).sum(1)).mean()
    loss = pixel_weight * pixel + .01 * region + .05 * structure + .1 * identity
    return loss, {"pixel": pixel.item(), "region": region.item(), "ssim_loss": structure.item(), "identity_preservation": identity.item()}


def batch_from_dataset(dataset, indices, device):
    rows = [dataset[int(i)] for i in indices]
    return {key: torch.stack([r[key] for r in rows]).to(device) if isinstance(rows[0][key], torch.Tensor)
            else torch.tensor([r[key] for r in rows], device=device) for key in rows[0]}


def atomic_checkpoint(path, payload):
    temporary = path.with_suffix(".partial")
    torch.save(payload, temporary)
    temporary.replace(path)


def provenance():
    package = Path(__file__).parent
    core = [package / name for name in ["models.py", "geometry.py", "data.py", "evaluation.py", "engine.py"]]
    return {"code": {p.name: sha256(p) for p in core},
            "manifest_sha256": sha256(FOLDER / "manifest.json"),
            "initial_weights_sha256": sha256(ROOT / "models/resnet18-f37072fd.pth"),
            "candidate_manifest_sha256": sha256(ROOT / "artifacts/a07_revision_plan/candidate_split.json")}


def train(args):
    seed_everything(args.seed, threads=args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = OUTPUT / "development" / args.name
    run.mkdir(parents=True, exist_ok=True)
    dataset = TrainingDataset(args.seed)
    specification = {"stage": "synthetic_development_not_formal_mixed_training", "arguments": vars(args),
                     "provenance": provenance(), "classes": dataset.people,
                     "selection": "validation mean TAR over eight occluded levels, then lower EER; includes epoch zero",
                     "batchnorm": "all running stats fixed, layer3/4 affine trainable after head warmup",
                     "device": str(device)}
    spec_path = run / "specification.json"
    if spec_path.exists():
        if json.loads(spec_path.read_text("utf-8")) != specification:
            raise ValueError("Existing run provenance/config changed; create a separately named development run")
    else:
        json_dump(spec_path, specification)
    if (run / "complete.json").exists():
        print(f"Already complete: {run}")
        return
    model = RecognitionModel(args.variant, args.seed).to(device)
    head = make_head(len(dataset.people), args.seed, margin=0).to(device)
    if args.initial:
        shared = torch.load(Path(args.initial), map_location=device, weights_only=True)
        compatible = {k: v for k, v in shared["model"].items() if k in model.state_dict() and not k.startswith("encoder.attention.")}
        missing, unexpected = model.load_state_dict(compatible, strict=False)
        allowed = ("encoder.attention.", "restorer.", "attribute.")
        if any(not k.startswith(allowed) for k in missing) or unexpected:
            raise ValueError(f"Shared initial checkpoint mismatch: {missing}, {unexpected}")
        head.load_state_dict(shared["head"])
    target_encoder = None
    if model.restorer is not None:
        if not args.initial:
            raise ValueError("Restoration requires an identity warmup checkpoint, not an untrained identity encoder")
        target_encoder = RecognitionModel("B", args.seed).encoder.to(device)
        target_encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in shared["model"].items() if k.startswith("encoder.")})
        target_encoder.requires_grad_(False).eval()
        if args.restoration_initial:
            restored = torch.load(args.restoration_initial, map_location=device, weights_only=True)
            model.restorer.load_state_dict({k.removeprefix("restorer."): v for k, v in restored["model"].items() if k.startswith("restorer.")})
    groups = [{"params": list(model.encoder.backbone.layer3.parameters()) + list(model.encoder.backbone.layer4.parameters()), "lr": args.backbone_lr},
              {"params": list(model.encoder.embedding.parameters()) + list(model.encoder.attention.parameters()) + list(head.parameters()), "lr": args.head_lr}]
    if model.attribute is not None:
        groups.append({"params": model.attribute.parameters(), "lr": args.head_lr})
    if model.restorer is not None:
        groups.append({"params": model.restorer.parameters(), "lr": args.restorer_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=.0001)
    validation = ValidationInputs()
    best_key, start_epoch, history = (-1., -1.), 0, []
    if (run / "last.pt").exists():
        checkpoint = torch.load(run / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        head.load_state_dict(checkpoint["head"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch, best_key, history = checkpoint["epoch"], tuple(checkpoint["best_key"]), checkpoint["history"]
    else:
        zero = validation.evaluate(model)
        best_key = (zero["mean_tar"], -zero["mean_eer"])
        history.append({"epoch": 0, "validation": zero})
        atomic_checkpoint(run / "best.pt", {"model": model.state_dict(), "head": head.state_dict(), "epoch": 0, "validation": zero})
        json_dump(run / "history.json", history)
        print(f"{args.name} epoch 0: validation TAR={100*zero['mean_tar']:.3f}% EER={100*zero['mean_eer']:.3f}%", flush=True)
    class_counts = Counter(r["person"] for r in dataset.rows)
    sample_weights = np.array([1 / class_counts[r["person"]] for r in dataset.rows])
    sample_weights /= sample_weights.sum()
    started = time.perf_counter()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        dataset.epoch = epoch
        model.encoder.configure_trainable(head_only=epoch <= args.head_only_epochs)
        model.train()
        if args.generator_only:
            model.encoder.requires_grad_(False)
            head.requires_grad_(False)
        set_margin(head, args.margin * min(1., max(0., (epoch - 1) / 3)))
        indices = np.random.default_rng(args.seed + epoch).choice(len(dataset), len(dataset), p=sample_weights)
        epoch_started = time.perf_counter()
        loss_sum, correct, samples, component_sums = 0., 0, 0, Counter()
        for start in range(0, len(indices), args.batch_size):
            selected = indices[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(selected), args.microbatch):
                batch = batch_from_dataset(dataset, selected[offset:offset + args.microbatch], device)
                result = model(batch["image"])
                logits = head(result["embedding"], batch["identity"])
                identity_loss = F.cross_entropy(logits, batch["identity"])
                loss = identity_loss if not args.generator_only else identity_loss * 0
                n = len(batch["identity"])
                component_sums["arcface"] += identity_loss.item() * n
                if result["attribute"] is not None:
                    # In synthetic-only development, P(masked)=7/8; normalize the
                    # inverse-frequency sample weights to mean one.
                    weights = torch.where(batch["attribute"] > 0, 4 / 7, 4.)
                    attribute = F.binary_cross_entropy_with_logits(result["attribute"], batch["attribute"].float(), weight=weights)
                    loss = loss + args.attribute_weight * attribute
                    component_sums["attribute"] += attribute.item() * n
                if result["restoration"] is not None:
                    recovery, parts = restoration_loss(result["restoration"], batch, target_encoder, args.pixel_weight)
                    loss = loss + recovery
                    for k, value in parts.items():
                        component_sums[k] += value * n
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in {args.name}, epoch {epoch}")
                (loss * n / len(selected)).backward()
                loss_sum += loss.item() * n
                with torch.no_grad():
                    unmargined = F.linear(result["embedding"], F.normalize(head.weight, dim=1))
                    correct += int((unmargined.argmax(1) == batch["identity"]).sum())
                samples += n
            norm = torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], 1.)
            if not torch.isfinite(norm):
                raise FloatingPointError("Non-finite gradients")
            optimizer.step()
            if (start // args.batch_size) % 50 == 0:
                print(f"{args.name} epoch {epoch} {start}/{len(indices)} loss={loss_sum/samples:.4f}", flush=True)
        record = {"epoch": epoch, "loss": loss_sum / samples, "train_identity_accuracy": correct / samples,
                  "components": {k: v / samples for k, v in component_sums.items()},
                  "training_seconds": time.perf_counter() - epoch_started, "samples": samples}
        if epoch % args.validation_every == 0 or epoch == args.epochs:
            score = validation.evaluate(model)
            record["validation"] = score
            key = (score["mean_tar"], -score["mean_eer"])
            if key > best_key:
                best_key = key
                atomic_checkpoint(run / "best.pt", {"model": model.state_dict(), "head": head.state_dict(), "epoch": epoch, "validation": score})
            print(f"{args.name} epoch {epoch}: loss={record['loss']:.4f}, train ID={100*record['train_identity_accuracy']:.2f}%, val TAR={100*score['mean_tar']:.3f}%", flush=True)
        history.append(record)
        json_dump(run / "history.json", history)
        atomic_checkpoint(run / "last.pt", {"model": model.state_dict(), "head": head.state_dict(), "optimizer": optimizer.state_dict(),
                          "epoch": epoch, "best_key": best_key, "history": history})
    json_dump(run / "complete.json", {"epochs": args.epochs, "best_key": best_key, "seconds_this_invocation": time.perf_counter() - started,
              "best_sha256": sha256(run / "best.pt"), "status": "development_only_not_final_result"})


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--variant", choices=["B", "A", "AT", "AR", "ART"], default="B")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--head-only-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--validation-every", type=int, default=2)
    parser.add_argument("--backbone-lr", type=float, default=.0001)
    parser.add_argument("--head-lr", type=float, default=.001)
    parser.add_argument("--restorer-lr", type=float, default=.00001)
    parser.add_argument("--margin", type=float, default=.3)
    parser.add_argument("--attribute-weight", type=float, default=.05)
    parser.add_argument("--pixel-weight", type=float, default=.1)
    parser.add_argument("--initial")
    parser.add_argument("--restoration-initial")
    parser.add_argument("--generator-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(arguments())
