from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from maskface.common import ROOT, json_dump, seed_everything, sha256, stable_seed
from maskface.research.images import STYLES, MaskRenderer
from maskface.vision import FaceDetector

from .data import FOLDER, legacy_rows, settings
from .models import JointModel


def canonical(name):
    result = "".join(c.lower() for c in name if c.isalnum())
    return {"josephbiden": "joebiden", "josephr Biden".replace(" ", "").lower(): "joebiden",
            "josephrbidenjr": "joebiden", "jonathanbennett": "jonathanbennet",
            "uddhavthackeray": "uddhavthackery"}.get(result, result)


def prepare_fresh():
    seed_everything(42)
    destination = FOLDER / "fresh"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "images").mkdir(exist_ok=True)
    manifest = destination / "manifest.json"
    if manifest.exists():
        return
    cfg = settings()
    old = {canonical(r["person"]) for r in legacy_rows()}
    external = FOLDER / "external/mfr2/mfr2"
    excluded = old | {canonical(p.name) for p in external.iterdir() if p.is_dir()}
    candidates = [p for p in sorted((ROOT / "data/raw/lfw_funneled").iterdir())
                  if p.is_dir() and canonical(p.name) not in excluded and len(list(p.glob("*.jpg"))) >= 2]
    rng = np.random.default_rng(cfg["fresh_split_seed"])
    chosen = [candidates[i] for i in rng.permutation(len(candidates))[:cfg["fresh_test_people"]]]
    json_dump(destination / "selection.json", {"seed": cfg["fresh_split_seed"], "people": [p.name for p in chosen],
              "rule": "Select identities before evaluating any joint model; exclude all historical train/validation/test and MFR2 identities by normalized names and documented aliases."})
    detector, rows, failures = FaceDetector(), [], []
    for number, person in enumerate(chosen):
        images = sorted(person.glob("*.jpg"))
        local_rng = np.random.default_rng(stable_seed(person.name, cfg["fresh_split_seed"]))
        images = [images[i] for i in local_rng.permutation(len(images))[:cfg["fresh_test_max_per_person"]]]
        retained = []
        for path in images:
            digest = sha256(path)
            target = destination / "images" / f"{digest}.png"
            try:
                if not target.exists():
                    aligned, _, _, _ = detector.face(path)
                    aligned.resize((112, 112), Image.Resampling.BILINEAR).save(target)
                retained.append({"person": person.name, "original_id": digest, "split": "fresh_test",
                                 "image_path": str(target.relative_to(destination)), "source": str(path.relative_to(ROOT))})
            except Exception as exc:
                failures.append({"source": str(path.relative_to(ROOT)), "person": person.name, "error": str(exc)})
        if len(retained) >= 2:
            rows.extend(retained)
        else:
            failures.extend({"source": r["source"], "person": person.name, "error": "fewer than two successfully aligned originals for identity verification"} for r in retained)
        if (number + 1) % 25 == 0:
            print(f"Fresh identity preparation {number + 1}/{len(chosen)}", flush=True)
    assert not {canonical(r["person"]) for r in rows} & excluded
    json_dump(manifest, rows)
    json_dump(destination / "audit.json", {"images": len(rows), "identities": len({r["person"] for r in rows}),
              "failures": failures, "historical_identity_overlap": [], "mfr2_identity_overlap": [],
              "pretraining_overlap": "not excluded", "manifest_sha256": sha256(manifest),
              "test_selection_uses_model_scores": False})


def prepare_real():
    seed_everything(42)
    source = FOLDER / "external/mfr2/mfr2"
    destination = FOLDER / "real"
    (destination / "images").mkdir(parents=True, exist_ok=True)
    if (destination / "manifest.json").exists():
        return
    detector = FaceDetector()
    old = {canonical(r["person"]): r["split"] for r in legacy_rows()}
    rows, failures, inventory = [], [], []
    labels = [line.strip().split(",") for line in (source / "mfr2_labels.txt").read_text().splitlines() if line.strip()]
    for person, number, style in labels:
        person, number, style = person.strip(), int(number), style.strip()
        path = source / person / f"{person}_{number:04d}.png"
        row = {"person": person, "number": number, "mask_style": style, "attribute": int(style != "no-mask"),
               "original_id": sha256(path), "split": "real_test", "source": str(path.relative_to(ROOT))}
        if canonical(person) in old:
            failures.append({**row, "error": "identity overlaps historical split", "historical_split": old[canonical(person)]})
            inventory.append({**row, "status": "identity_excluded"})
            continue
        target = destination / "images" / f"{row['original_id']}.png"
        try:
            if not target.exists():
                crop, _, _, confidence = detector.face(path)
                crop.resize((112, 112), Image.Resampling.BILINEAR).save(target)
            row["image_path"] = str(target.relative_to(destination))
            rows.append(row)
            inventory.append({**row, "status": "aligned"})
        except Exception as exc:
            failures.append({**row, "error": str(exc)})
            inventory.append({**row, "status": "detection_failed"})
    json_dump(destination / "manifest.json", rows)
    json_dump(destination / "inventory.json", inventory)
    json_dump(destination / "audit.json", {"raw_images": len(labels), "raw_identities": len({x[0].strip() for x in labels}),
              "retained_images": len(rows), "retained_identities": len({r['person'] for r in rows}),
              "class_counts": dict(Counter(r["attribute"] for r in rows)), "failures": failures,
              "label_source": "mfr2_labels.txt supplied in mirror; no model-generated labels",
              "identity_audit": "Normalized names and documented aliases checked against all historical splits; pretrained identity overlap remains unknown.",
              "mirror_license": "Unknown in mirror metadata; raw images are not redistributed in the delivery package."})
    print(f"Real MFR2 aligned {len(rows)}/{len(labels)}", flush=True)


def cache_set(name):
    seed_everything(42)
    folder = FOLDER / name
    if (folder / "cache.json").exists():
        return
    rows = json.loads((folder / "manifest.json").read_text("utf-8"))
    rates = [0.] if name == "real" else settings()["rates"]
    pixel_path = folder / "pixels.npy"
    pixels = np.lib.format.open_memmap(pixel_path, mode="w+", dtype=np.uint8, shape=(len(rows), len(rates), 3, 112, 112))
    renderer = MaskRenderer(ROOT / "data/research/assets")

    def draw(i):
        row = rows[i]
        with Image.open(folder / row["image_path"]) as f:
            clean = f.convert("RGB")
        seed = stable_seed(f"{name}:{row['original_id']}", 2026)
        style = np.random.default_rng(seed).choice(STYLES, p=[.4, .4, .1, .1])
        for k, rate in enumerate(rates):
            image = renderer.render(clean, style, rate, seed)[0] if rate else clean
            pixels[i, k] = np.asarray(image).transpose(2, 0, 1)
        return i

    with ThreadPoolExecutor(4) as workers:
        for i, _ in enumerate(workers.map(draw, range(len(rows))), 1):
            if i % 100 == 0:
                print(f"{name} pixels {i}/{len(rows)}", flush=True)
    pixels.flush()
    if settings().get("backbone") == "face_pretrained":
        json_dump(folder / "cache.json", {"images": len(rows), "rates": rates,
                  "manifest_sha256": sha256(folder / "manifest.json"), "pixels_sha256": sha256(pixel_path),
                  "model_scores_computed": False,
                  "purpose": "Pixels prepared; run maskface.joint.face_cache for frozen FaceNet features."})
        return
    spatial_path = folder / "spatial.npy"
    spatial = np.lib.format.open_memmap(spatial_path, mode="w+", dtype=np.float16,
                                       shape=(len(rows), len(rates), 1024, 7, 7))
    model = JointModel("baseline", 42).eval()
    with torch.inference_mode():
        for r in range(len(rates)):
            for i in range(0, len(rows), 32):
                batch = torch.from_numpy(pixels[i:i + 32, r].astype(np.float32) / 255)
                spatial[i:i + 32, r] = model.stage3(batch).half().numpy()
            print(f"{name} spatial cache rate={rates[r]:.0%}", flush=True)
    spatial.flush()
    json_dump(folder / "cache.json", {"images": len(rows), "rates": rates, "manifest_sha256": sha256(folder / "manifest.json"),
              "pixels_sha256": sha256(pixel_path), "spatial_sha256": sha256(spatial_path),
              "model_scores_computed": False, "purpose": "Frozen input preparation only; does not evaluate trained joint models."})


if __name__ == "__main__":
    prepare_fresh()
    prepare_real()
    cache_set("fresh")
    cache_set("real")
