"""Deterministic validation illustrations; never selects test examples."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from maskface.common import json_dump, sha256

from .data import FOLDER, OUTPUT, read_rows
from .model_factory import model_class


def restoration_preview(name, count=6):
    folder = OUTPUT / "small_development" / name
    spec = json.loads((folder / "specification.json").read_text("utf-8"))
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model = model_class(spec.get("implementation"))(spec["arguments"]["variant"], pretrained=False).eval()
    model.load_state_dict(checkpoint["model"])
    if model.restorer is None:
        raise ValueError("This checkpoint has no restoration module")
    torch.set_num_threads(2)
    people, selected = set(), []
    for row in sorted(read_rows(), key=lambda r: r["original_id"]):
        if row["split"] == "validation" and row["person"] not in people:
            selected.append(row)
            people.add(row["person"])
        if len(selected) == count:
            break
    scale, padding, header = 2, 12, 56
    cell = 112 * scale
    titles = ["Clean", "Mask 30%", "Restored 30%", "Mask 50%", "Restored 50%", "Mask 80%", "Restored 80%"]
    canvas = Image.new("RGB", (padding + 7 * (cell + padding), header + len(selected) * (cell + 36)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 28)
    for column, title in enumerate(titles):
        draw.text((padding + column * (cell + padding), 12), title, fill="black", font=font)
    for index, row in enumerate(selected):
        with np.load(FOLDER / "evaluation/validation" / f"{row['original_id']}.npz") as source:
            inputs = source["images"][[0, 3, 5, 8]]
        with torch.inference_mode():
            tensor = torch.from_numpy(inputs.astype(np.float32) / 255)
            result = model.restorer(tensor)["image"].clamp(0, 1)
            recovered = (result.numpy() * 255).round().astype(np.uint8)
        pictures = [inputs[0], inputs[1], recovered[1], inputs[2], recovered[2], inputs[3], recovered[3]]
        y = header + index * (cell + 36)
        for column, pixels in enumerate(pictures):
            picture = Image.fromarray(pixels.transpose(1, 2, 0)).resize((cell, cell), Image.Resampling.NEAREST)
            canvas.paste(picture, (padding + column * (cell + padding), y))
        draw.text((padding, y + cell + 4), f"Validation subject {index + 1}; {row['original_id'][:12]}", fill="black", font=font)
    destination = folder / "restoration_validation_preview.png"
    canvas.save(destination)
    json_dump(destination.with_suffix(".json"), {"selection": "first validation original hashes, at most one photo per identity; no score-based selection",
              "subjects": [{"original_id": r["original_id"], "person": r["person"]} for r in selected],
              "model_sha256": sha256(folder / "best.pt"), "epoch": checkpoint["epoch"],
              "rates": [.3, .5, .8], "original_detection_bbox_denominator": True,
              "clean_image_usage": "display only; never supplied to restorer", "preview_is_not_proof_of_identity_gain": True})
    print(destination, flush=True)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()
    restoration_preview(args.name, args.count)
