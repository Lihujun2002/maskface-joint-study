from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from maskface.common import ROOT, json_dump, sha256, stable_seed
from maskface.research.cache import style_for_row
from maskface.research.config import load_config as research_config
from maskface.research.images import STYLES, MaskRenderer
from maskface.vision import FaceEncoder

FOLDER = ROOT / "data/joint_completion"


def settings():
    path = Path(os.environ.get("MASKFACE_JOINT_CONFIG", ROOT / "configs/joint_completion.json"))
    return json.loads(path.read_text("utf-8"))


OUTPUT = ROOT / settings().get("output", "artifacts/joint_completion")


def legacy_rows():
    return [json.loads(x) for x in (ROOT / "data/local_cbam/prepared/manifest.jsonl").read_text("utf-8").splitlines()]


def prepare():
    """Reuse validated frozen spatial features and rebuild the EXACT corresponding pixels."""
    from maskface.common import seed_everything
    seed_everything(42)
    FOLDER.mkdir(parents=True, exist_ok=True)
    cfg = research_config(ROOT / "configs/cbam_local.yaml")
    rows = legacy_rows()
    renderer = MaskRenderer(cfg["paths"]["assets"])
    pixel_path = FOLDER / "legacy_pixels.npy"
    if not (FOLDER / "prepared.json").exists():
        pixels = np.lib.format.open_memmap(pixel_path, mode="r+" if pixel_path.exists() else "w+", dtype=np.uint8,
                                          shape=(len(rows), 9, 3, 112, 112))
        started = time.perf_counter()
        # Interrupted preparation can resume. Recompute the last populated row,
        # whose final write could have been interrupted, plus every remaining row.
        populated = [i for i in range(len(rows)) if np.any(pixels[i, 8])]
        resume_at = max(0, max(populated, default=0))
        print(f"Resume pixel preparation at {resume_at}/{len(rows)}", flush=True)

        def render_row(i):
            row = rows[i]
            image = Image.open(cfg["paths"]["prepared"] / row["image_path"]).convert("RGB")
            seed = stable_seed(f"{row['split']}:{row['original_id']}:evaluation", cfg["augmentation_seed"])
            style = STYLES[style_for_row(cfg, row) - 1]
            for r in range(9):
                result = renderer.render(image, style, r / 10, seed)[0] if r else image
                pixels[i, r] = np.asarray(result).transpose(2, 0, 1)
            return i

        with ThreadPoolExecutor(max_workers=4) as workers:
            for count, _ in enumerate(workers.map(render_row, range(resume_at, len(rows))), resume_at + 1):
                if count % 100 == 0:
                    pixels.flush()
                    print(f"pixels {count}/{len(rows)}", flush=True)
        pixels.flush()
        json_dump(FOLDER / "prepared.json", {"source_manifest_sha256": sha256(cfg["paths"]["prepared"] / "manifest.jsonl"),
                  "source_spatial_sha256": (json.loads(cfg["paths"]["feature_cache"].with_suffix(".json").read_text("utf-8"))["sha256"]
                                            if cfg["paths"]["feature_cache"].with_suffix(".json").exists() else None),
                  "pixels_sha256": sha256(pixel_path), "seconds": time.perf_counter() - started,
                  "synthetic_fraction_of_constructed_images": 8 / 9, "originals": len(rows),
                  "note": "Pixels use exactly the legacy evaluation render seed, matching the existing spatial cache. Train flips are applied to input AND clean target."})
    if not (FOLDER / "clean_teacher.npy").exists():
        encoder = FaceEncoder(ROOT / "models/20180402-114759-vggface2.pt")
        # Derive clean 112->160 teacher embeddings afresh; no model fitting on validation/test.
        pixels = np.load(pixel_path, mmap_mode="r")
        out = []
        for start in range(0, len(rows), 32):
            images = [Image.fromarray(x.transpose(1, 2, 0)) for x in pixels[start:start + 32, 0]]
            out.append(encoder.encode(images))
            if start % 320 == 0:
                print(f"clean teacher {start}/{len(rows)}", flush=True)
        np.save(FOLDER / "clean_teacher.npy", np.concatenate(out))
    print("Joint data prepared; no test scores calculated.", flush=True)


class JointDataset(Dataset):
    def __init__(self, split, epoch=0, seed=42, rate=None):
        self.cfg = settings()
        self.rows = legacy_rows()
        self.indices = [i for i, r in enumerate(self.rows) if r["split"] == split]
        self.spatial = np.load(FOLDER / "face_spatial.npy" if self.cfg.get("backbone") == "face_pretrained"
                               else ROOT / "data/local_cbam/stage3_ablation_step10.npy", mmap_mode="r")
        self.pixels = np.load(FOLDER / "legacy_pixels.npy", mmap_mode="r")
        self.teacher = np.load(FOLDER / ("face_teacher.npy" if self.cfg.get("backbone") == "face_pretrained"
                                        else "clean_teacher.npy"), mmap_mode="r")
        people = sorted({r["person"] for r in self.rows if r["split"] == "train"})
        self.classes = {p: i for i, p in enumerate(people)}
        self.epoch, self.seed, self.rate, self.split = epoch, seed, rate, split

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        row = self.rows[i]
        rate, flip = self.rate, 0
        if rate is None:
            rng = np.random.default_rng(stable_seed(f"joint:{row['original_id']}:{self.epoch}", self.seed))
            rate = 0 if rng.random() < self.cfg["clean_probability"] else int(rng.integers(1, 9))
            # Teacher is for the unflipped clean image. Face identity is flip invariant;
            # pixel target and input are flipped together, while teacher target stays fixed.
            flip = int(rng.random() < .5)
        image = self.pixels[i, rate].astype(np.float32) / 255
        clean = self.pixels[i, 0].astype(np.float32) / 255
        if flip:
            image, clean = image[:, :, ::-1].copy(), clean[:, :, ::-1].copy()
        mask = (np.max(np.abs(image - clean), axis=0, keepdims=True) > 1 / 255).astype(np.float32)
        return {"spatial": torch.from_numpy(self.spatial[i, rate, flip].astype(np.float32)),
                "clean_spatial": torch.from_numpy(self.spatial[i, 0, flip].astype(np.float32)),
                "image": torch.from_numpy(image), "clean": torch.from_numpy(clean),
                "mask": torch.from_numpy(mask), "teacher": torch.from_numpy(self.teacher[i].copy()),
                "identity": self.classes.get(row["person"], -1), "attribute": float(rate > 0),
                "index": i, "rate": rate}
