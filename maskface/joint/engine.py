from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_curve
from torch.nn import functional as F
from torch.utils.data import DataLoader

from maskface.common import ROOT, json_dump, seed_everything, sha256, stable_seed
from maskface.metrics import calibrate_threshold, verification_metrics
from maskface.research.data import sample_pairs
from maskface.research.metrics import threshold_for_far

from .data import FOLDER, OUTPUT, JointDataset, legacy_rows, settings
from .models import JointModel, make_head


def initialization_path():
    return FOLDER / ("face_initialization.pt" if settings().get("backbone") == "face_pretrained" else "initialization.pt")


def initialize():
    """Fit an identical clean-face teacher projection using TRAIN identities only."""
    seed_everything(42)
    if initialization_path().exists():
        return
    dataset = JointDataset("train", rate=0)
    if settings().get("backbone") == "face_pretrained":
        targets = np.asarray(dataset.teacher[dataset.indices])
        classes = np.asarray([dataset.classes[dataset.rows[i]["person"]] for i in dataset.indices])
        prototypes = np.stack([targets[classes == c].mean(0) for c in range(len(dataset.classes))])
        prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
        torch.save({"prototypes": torch.from_numpy(prototypes.astype(np.float32)),
                    "training_originals": len(dataset), "method": "native frozen face embeddings; zero residual adapter"}, initialization_path())
        print("Native face model initialized; ArcFace prototypes use clean training identities only.", flush=True)
        return
    model = JointModel("baseline", 42).eval()
    values, targets, classes = [], [], []
    with torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=32):
            values.append(model.backbone.layer4(batch["spatial"]).mean((2, 3)).numpy())
            targets.append(batch["teacher"].numpy())
            classes.extend(batch["identity"].tolist())
    x, y = np.concatenate(values).astype(np.float64), np.concatenate(targets).astype(np.float64)
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    alpha = settings()["ridge_alpha"]
    # Dual ridge avoids a 2048 x 2048 inverse; solve rather than explicitly invert.
    coef = xc.T @ np.linalg.solve(xc @ xc.T + alpha * np.eye(len(x)), yc)
    weight = torch.from_numpy(coef.T.astype(np.float32))
    bias = torch.from_numpy((ym - xm @ coef).astype(np.float32))
    prototypes = np.stack([y[np.asarray(classes) == c].mean(0) for c in range(len(dataset.classes))])
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
    torch.save({"weight": weight, "bias": bias, "prototypes": torch.from_numpy(prototypes.astype(np.float32)),
                "training_originals": len(x), "ridge_alpha": alpha}, FOLDER / "initialization.pt")
    json_dump(FOLDER / "initialization.json", {"source": "clean training images only", "images": len(x),
              "identities": len(dataset.classes), "ridge_alpha": alpha,
              "teacher": "frozen VGGFace2 InceptionResnetV1; clean teacher used only as training target",
              "teacher_sha256": sha256(ROOT / "models/20180402-114759-vggface2.pt"),
              "initialization_sha256": sha256(FOLDER / "initialization.pt")})
    print("Training-only teacher projection initialized.", flush=True)


def provenance(cfg):
    code = hashlib.sha256()
    for filename in ("data.py", "models.py", "engine.py"):
        code.update((ROOT / "maskface/joint" / filename).read_bytes().replace(b"\r\n", b"\n"))
    return {"settings_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
            "training_code_sha256": code.hexdigest(),
            "initialization_sha256": sha256(initialization_path()),
            "training_manifest_sha256": sha256(ROOT / "data/local_cbam/prepared/manifest.jsonl"),
            "teacher_sha256": sha256(FOLDER / ("face_teacher.npy" if cfg.get("backbone") == "face_pretrained" else "clean_teacher.npy")),
            "data_record_sha256": sha256(FOLDER / ("face_cache.json" if cfg.get("backbone") == "face_pretrained" else "prepared.json"))}


def scores_at_rates(features, pairs):
    return {r: np.sum(features[0][pairs[:, 0]] * features[r][pairs[:, 1]], axis=1) for r in range(9)}


def summarize_verification(features, rows, indices, cfg, pair_seed, thresholds=None):
    pairs, labels = sample_pairs(rows, indices, cfg["positive_pairs"], cfg["negative_pairs"], pair_seed)
    scores = scores_at_rates(features, pairs)
    combined = np.concatenate(list(scores.values()))
    repeated = np.tile(labels, 9)
    if thresholds is None:
        thresholds = {"balanced": calibrate_threshold(repeated, combined),
                      "far": threshold_for_far(combined[repeated == 0], cfg["far_target"])}
    metrics = []
    for rate, s in scores.items():
        row = verification_metrics(labels, s, thresholds["balanced"])
        fpr, tpr, _ = roc_curve(labels, s, drop_intermediate=False)
        row.update({"rate": rate / 10, "roc_tar_at_far": float(tpr[fpr <= cfg["far_target"]].max()),
                    "tar_at_validation_threshold": float((s[labels == 1] >= thresholds["far"]).mean()),
                    "actual_far": float((s[labels == 0] >= thresholds["far"]).mean())})
        metrics.append(row)
    return {"by_rate": metrics, "thresholds": thresholds,
            "mean_masked_tar": float(np.mean([m["roc_tar_at_far"] for m in metrics[1:]])),
            "mean_masked_eer": float(np.mean([m["eer"] for m in metrics[1:]]))}, pairs, labels, scores


def validation(model, cfg):
    model.eval()
    rows = legacy_rows()
    indices = [i for i, r in enumerate(rows) if r["split"] == "val"]
    features, truths, probabilities, reconstruction, input_psnr = {}, [], [], [], []
    with torch.inference_mode():
        for rate in range(9):
            values = np.zeros((len(rows), 512), dtype=np.float32)
            for batch in DataLoader(JointDataset("val", rate=rate), batch_size=32):
                result = model(batch["spatial"], batch["image"])
                values[batch["index"].numpy()] = result["embedding"].numpy()
                if result["attribute"] is not None:
                    truths.extend(batch["attribute"].tolist())
                    probabilities.extend(result["attribute"].sigmoid().tolist())
                if model.use_restoration and rate:
                    mse = (result["restored"] - batch["clean"]).square().mean((1, 2, 3))
                    reconstruction.extend((-10 * mse.clamp_min(1e-12).log10()).tolist())
                    raw_mse = (batch["image"] - batch["clean"]).square().mean((1, 2, 3))
                    input_psnr.extend((-10 * raw_mse.clamp_min(1e-12).log10()).tolist())
            features[rate] = values
    result, _, _, _ = summarize_verification(features, rows, indices, cfg, stable_seed("joint-validation", 42))
    if truths:
        predicted = np.asarray(probabilities) >= .5
        result["attribute"] = {"accuracy": float(np.mean(predicted == truths)),
                               "balanced_accuracy": float(balanced_accuracy_score(truths, predicted)),
                               "macro_f1": float(f1_score(truths, predicted, average="macro", zero_division=0)),
                               "confusion_matrix": confusion_matrix(truths, predicted, labels=[0, 1]).tolist()}
    if reconstruction:
        result["restoration_psnr"] = float(np.mean(reconstruction))
        result["masked_input_psnr"] = float(np.mean(input_psnr))
    return result


def selection_key(result):
    feasible = True
    if "attribute" in result:
        feasible = result["attribute"]["accuracy"] >= .95 and result["attribute"]["balanced_accuracy"] >= .95
    if "restoration_psnr" in result:
        feasible = feasible and result["restoration_psnr"] > result["masked_input_psnr"]
    return int(feasible), result["mean_masked_tar"], -result["mean_masked_eer"]


def objective(model, head, batch, cfg):
    result = model(batch["spatial"], batch["image"])
    identity = (1 - (result["embedding"] * batch["teacher"]).sum(1)).mean()
    arcface = F.cross_entropy(head(result["embedding"], batch["identity"]), batch["identity"])
    loss = cfg["identity_weight"] * identity + cfg["arcface_weight"] * arcface
    details = {"identity": identity, "arcface": arcface}
    if result["mask_logit"] is not None:
        difference = (result["restored"] - batch["clean"]).abs()
        mask = batch["mask"]
        masked_l1 = (difference * mask).sum() / (3 * mask.sum()).clamp_min(1)
        visible_l1 = (difference * (1 - mask)).sum() / (3 * (1 - mask).sum()).clamp_min(1)
        reconstruction = masked_l1 + visible_l1
        segmentation = F.binary_cross_entropy_with_logits(result["mask_logit"], mask)
        loss = loss + cfg["reconstruction_weight"] * reconstruction + cfg["segmentation_weight"] * segmentation
        details.update(reconstruction=reconstruction, segmentation=segmentation)
        if "repaired_spatial" in result:
            # Supervision from the paired clean TRAIN image; never supplied at inference.
            latent = F.mse_loss(F.normalize(result["repaired_spatial"], dim=1),
                               F.normalize(batch["clean_spatial"], dim=1)) * batch["clean_spatial"].shape[1]
            loss = loss + cfg.get("spatial_reconstruction_weight", .2) * latent
            details["spatial_reconstruction"] = latent
    if result["attribute"] is not None:
        # Equal contribution from clean and masked classes despite 1:3 sampling.
        per_image = F.binary_cross_entropy_with_logits(result["attribute"], batch["attribute"].float(), reduction="none")
        weights = torch.where(batch["attribute"] > 0, 0.5 / (1 - cfg["clean_probability"]),
                              0.5 / cfg["clean_probability"])
        attribute = (per_image * weights).mean()
        loss = loss + cfg["attribute_weight"] * attribute
        details["attribute"] = attribute
    return loss, {key: float(value.detach()) for key, value in details.items()}


def compact_state(model):
    return {k: v for k, v in model.state_dict().items() if not k.startswith("backbone.")}


def load_compact(model, state):
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith("backbone.") for k in missing):
        raise ValueError("Checkpoint model structure does not match the registered variant.")


def save_checkpoint(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def train(variant, seed, pilot=False, epochs=None, pilot_setting=None):
    cfg = settings()
    if pilot_setting:
        if not pilot or pilot_setting not in cfg["pilot_candidates"]:
            raise ValueError("Pilot setting must be registered and cannot silently change a formal run.")
        cfg.update(cfg["pilot_candidates"][pilot_setting])
    allowed_seeds = cfg["seeds"] + (cfg["primary_extra_seeds"] if variant in {"baseline", "joint"} else [])
    if variant not in cfg["variants"] or seed not in allowed_seeds:
        raise ValueError("Run must be registered in the experiment configuration.")
    destination = OUTPUT / (f"pilot_{pilot_setting}" if pilot_setting else "pilot" if pilot else "formal") / f"{variant}_seed{seed}"
    if (OUTPUT / "frozen.json").exists() and not pilot:
        raise ValueError("Experiment frozen. Use a new output and registered protocol for additional training.")
    destination.mkdir(parents=True, exist_ok=True)
    record = provenance(cfg)
    if (destination / "run.json").exists():
        saved = json.loads((destination / "run.json").read_text("utf-8"))
        if saved.get("complete") and all(saved.get(k) == v for k, v in record.items()):
            print(f"Already complete: {variant}/{seed}", flush=True)
            return
        raise ValueError("Existing run differs; preserve it and choose a new experiment directory.")
    seed_everything(seed)
    initial = torch.load(initialization_path(), weights_only=True)
    model = JointModel(variant, seed, initial)
    head = make_head(initial["prototypes"])
    trainable = [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    history, best_key = [], (-1., -1., -1.)
    total_epochs = epochs or cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_epochs, eta_min=cfg["learning_rate"] / 20)
    start_epoch, prior_seconds = 0, 0.
    if (destination / "last.pt").exists():
        saved = torch.load(destination / "last.pt", weights_only=True)
        if any(saved.get(k) != v for k, v in record.items()) or saved["total_epochs"] != total_epochs:
            raise ValueError("Interrupted run settings/code changed; preserve it under a different experiment.")
        load_compact(model, saved["model"])
        head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch, history, best_key = saved["epoch"], saved["history"], tuple(saved["best_key"])
        prior_seconds = saved["seconds"]
    started = time.perf_counter()
    if start_epoch == 0:
        initial_validation = validation(model, cfg)
        json_dump(destination / "initial_validation.json", initial_validation)
        best_key = selection_key(initial_validation)
        save_checkpoint({"model": compact_state(model), "variant": variant, "seed": seed, "epoch": 0,
                         "validation": initial_validation, "settings": cfg, **record}, destination / "best.pt")
        print(f"{variant}/{seed} initial val TAR={initial_validation['mean_masked_tar']:.4f}, "
              f"EER={initial_validation['mean_masked_eer']:.4f}, feasible={bool(best_key[0])}", flush=True)
    for epoch in range(start_epoch, total_epochs):
        model.train()
        head.train()
        loader = DataLoader(JointDataset("train", epoch, seed), batch_size=cfg["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(seed + epoch * 1000))
        losses, components, count = 0., {}, 0
        begin = time.perf_counter()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, parts = objective(model, head, batch, cfg)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss; do not save this run as completed.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, cfg["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            n = len(batch["identity"])
            count += n
            losses += float(loss.detach()) * n
            for k, v in parts.items():
                components[k] = components.get(k, 0.) + v * n
        should_validate = (epoch + 1) % cfg.get("validation_interval", 1) == 0 or epoch + 1 == total_epochs
        val = validation(model, cfg) if should_validate else None
        row = {"epoch": epoch + 1, "train_loss": losses / count,
               "components": {k: v / count for k, v in components.items()}, "validation": val,
               "seconds": time.perf_counter() - begin, "training_images": count,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        key = selection_key(val) if val is not None else best_key
        if val is not None and key > best_key:
            best_key = key
            save_checkpoint({"model": compact_state(model), "variant": variant, "seed": seed, "epoch": epoch + 1,
                             "validation": val, "settings": cfg, **record}, destination / "best.pt")
        scheduler.step()
        json_dump(destination / "history.json", history)
        save_checkpoint({"model": compact_state(model), "head": head.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "epoch": epoch + 1, "history": history,
                         "best_key": best_key, "total_epochs": total_epochs,
                         "seconds": prior_seconds + time.perf_counter() - started, **record}, destination / "last.pt")
        validation_text = (f"val TAR={val['mean_masked_tar']:.4f}, EER={val['mean_masked_eer']:.4f}, "
                           f"attr={val.get('attribute',{}).get('balanced_accuracy','-')}, "
                           f"PSNR={val.get('restoration_psnr','-')}" if val is not None else "validation scheduled every 4 epochs")
        print(f"{variant}/{seed} epoch {epoch + 1}/{total_epochs}: loss={losses/count:.4f}, "
              f"{validation_text}, seconds={row['seconds']:.1f}", flush=True)
    json_dump(destination / "run.json", {"complete": True, "pilot": pilot, "variant": variant, "seed": seed,
              "epochs": total_epochs, "seconds": prior_seconds + time.perf_counter() - started, "best_validation_tar": best_key[1],
              "validation_quality_constraints_met": bool(best_key[0]),
              "trainable_parameters_including_arcface": sum(p.numel() for p in trainable),
              "settings": cfg, **record})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "initialize", "train", "run"])
    parser.add_argument("--variant", default="joint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--pilot-setting")
    args = parser.parse_args()
    if args.command == "prepare":
        from .data import prepare
        prepare()
    elif args.command == "initialize":
        initialize()
    elif args.command == "train":
        train(args.variant, args.seed, args.pilot, args.epochs, args.pilot_setting)
    else:
        for seed in settings()["seeds"]:
            for variant in settings()["variants"]:
                train(variant, seed)
        for seed in settings()["primary_extra_seeds"]:
            for variant in ["baseline", "joint"]:
                train(variant, seed)


if __name__ == "__main__":
    main()
