from __future__ import annotations

import json
import time

import numpy as np
import torch
from PIL import Image

from maskface.common import ROOT, json_dump, seed_everything, sha256

from .data import FOLDER, legacy_rows
from .models import FaceJointModel


def prepare_face_cache():
    seed_everything(42)
    model = FaceJointModel("baseline", 42).eval()
    for name in ["legacy", "fresh", "real"]:
        directory = FOLDER if name == "legacy" else FOLDER / name
        record_path = directory / "face_cache.json"
        if record_path.exists():
            continue
        pixels = np.load(directory / ("legacy_pixels.npy" if name == "legacy" else "pixels.npy"), mmap_mode="r")
        rows = legacy_rows() if name == "legacy" else json.loads((directory / "manifest.json").read_text("utf-8"))
        shape = (len(rows), pixels.shape[1], 2, 896, 8, 8) if name == "legacy" else (len(rows), pixels.shape[1], 896, 8, 8)
        path = directory / "face_spatial.npy"
        output = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)
        started = time.perf_counter()
        with torch.inference_mode():
            for rate in range(pixels.shape[1]):
                for start in range(0, len(rows), 32):
                    image = torch.from_numpy(pixels[start:start+32, rate].astype(np.float32) / 255)
                    values = model.stage3(image).half().numpy()
                    if name == "legacy":
                        output[start:start+len(image), rate, 0] = values
                        training = np.asarray([r["split"] == "train" for r in rows[start:start+len(image)]])
                        if training.any():
                            indices = np.flatnonzero(training) + start
                            output[indices, rate, 1] = model.stage3(image[torch.from_numpy(training)].flip(-1)).half().numpy()
                    else:
                        output[start:start+len(image), rate] = values
                output.flush()
                print(f"Face cache {name}: rate={rate * 10}%", flush=True)
        del output
        json_dump(record_path, {"shape": shape, "sha256": sha256(path), "seconds": time.perf_counter() - started,
                  "backbone": "VGGFace2 pretrained InceptionResnetV1; prefix through repeat_2, before trainable attention",
                  "pixels_sha256": sha256(directory / ("legacy_pixels.npy" if name == "legacy" else "pixels.npy")),
                  "weights_sha256": sha256(ROOT / "models/20180402-114759-vggface2.pt"),
                  "input": "112 aligned crop -> bicubic antialiased 160, clamp [0,1], (255*x-127.5)/128",
                  "test_scores_computed": False})
    # Teacher is exactly the same unmodified face network/preprocessing as the new baseline.
    if not (FOLDER / "face_teacher.npy").exists():
        spatial = np.load(FOLDER / "face_spatial.npy", mmap_mode="r")
        pixels = np.load(FOLDER / "legacy_pixels.npy", mmap_mode="r")
        targets = []
        with torch.inference_mode():
            for start in range(0, len(spatial), 32):
                s = torch.from_numpy(spatial[start:start+32, 0, 0].astype(np.float32))
                image = torch.from_numpy(pixels[start:start+32, 0].astype(np.float32) / 255)
                targets.append(model(s, image)["embedding"].numpy())
        np.save(FOLDER / "face_teacher.npy", np.concatenate(targets))
    # A small provenance visual, not an evaluation of any trained variant.
    pixels = np.load(FOLDER / "legacy_pixels.npy", mmap_mode="r")
    canvas = Image.new("RGB", (9 * 112, 112), "white")
    for r in range(9):
        canvas.paste(Image.fromarray(pixels[0, r].transpose(1, 2, 0)), (r * 112, 0))
    canvas.save(FOLDER / "nine_rate_example.png")


if __name__ == "__main__":
    prepare_face_cache()
