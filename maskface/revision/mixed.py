from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from maskface.common import ROOT, json_dump, sha256, stable_seed

from .data import ASSETS, open_source, read_rows
from .data import FOLDER as LFW_FOLDER
from .evaluation import ValidationInputs, verification_metrics
from .geometry import BBoxMaskRenderer, align
from .real_data import FOLDER as REAL_FOLDER

FOLDER = ROOT / "data/a07_revision_small_v3"
CONFIG = ROOT / "configs/a07_revision_small_v2.json"
REAL_MANIFEST = REAL_FOLDER / "manifest_audited_v2.json"


def settings():
    return json.loads(CONFIG.read_text("utf-8"))


def build_selection():
    cfg = settings()["data"]
    lfw = read_rows()
    real = json.loads(REAL_MANIFEST.read_text("utf-8"))
    prior_path = ROOT / cfg["prior_training_selection"]
    prior = json.loads(prior_path.read_text("utf-8"))
    source_hashes = {r["original_id"] for r in lfw}
    pixel_hashes = {r["pixel_sha256"] for r in lfw}
    overlaps = [r for r in real if r["original_id"] in source_hashes or r["pixel_sha256"] in pixel_hashes]
    if overlaps:
        json_dump(FOLDER / "cross_source_exact_conflicts.json", overlaps)
        raise ValueError("Cross-source duplicate images require exclusion before selection")
    rows = []
    selections = {}
    for name, source, cap in [("lfw", lfw, cfg["lfw_training_identity_cap"]), ("rmfrd", real, cfg["rmfrd_training_identity_cap"])]:
        people = defaultdict(list)
        for row in source:
            if row["split"] == "train":
                people[row["person"]].append(row)
        names = sorted(people)
        order = np.random.default_rng(stable_seed(name, cfg["selection_seed"])).permutation(len(names))
        priority = list(dict.fromkeys(r["source_person"] if name == "lfw" else r["person"]
                                     for r in prior if r["dataset"] == name))
        chosen = [p for p in priority if p in people]
        chosen += [names[int(i)] for i in order if names[int(i)] not in chosen]
        chosen = chosen[:cap]
        if len(chosen) < cap:
            raise ValueError(f"Insufficient retained {name} training identities for the declared scale")
        selections[name] = chosen
        for person in sorted(chosen):
            originals = sorted(people[person], key=lambda r: r["original_id"])
            bins = [originals] if name == "lfw" else [[r for r in originals if r["attribute"] == attribute] for attribute in [0, 1]]
            for k, pool in enumerate(bins):
                limit = cfg["lfw_images_per_identity_cap"] if name == "lfw" else cfg["rmfrd_images_per_identity_per_attribute_cap"]
                order = np.random.default_rng(stable_seed(f"{name}:{person}:{k}", cfg["selection_seed"])).permutation(len(pool))
                retained_ids = [r["original_id"] for r in prior if r["dataset"] == name
                                and (r["source_person"] if name == "lfw" else r["person"]) == person
                                and (name == "lfw" or r["attribute"] == k)]
                available = {r["original_id"]: r for r in pool}
                selected = [available[key] for key in retained_ids if key in available]
                selected += [pool[int(i)] for i in order if pool[int(i)]["original_id"] not in retained_ids]
                for source_row in selected[:limit]:
                    row = dict(source_row)
                    if name == "lfw":
                        row["image_path"] = str((LFW_FOLDER / row["image_path"]).relative_to(ROOT))
                        row["source_person"] = row["person"]
                        row["person"] = "lfw:" + row["person"]
                    rows.append(row)
    path = FOLDER / "train.json"
    if path.exists() and json.loads(path.read_text("utf-8")) != rows:
        raise ValueError("Existing small training selection differs; never silently redraw it")
    json_dump(path, rows)
    json_dump(FOLDER / "selection.json", {"config_sha256": sha256(CONFIG), "people": selections, "selected_images": len(rows),
              "images_by_domain": dict(Counter(r["dataset"] for r in rows)),
              "identity_count": len({r["person"] for r in rows}), "training_manifest_sha256": sha256(path),
              "lfw_full_manifest_sha256": sha256(LFW_FOLDER / "manifest.json"),
              "real_full_manifest_sha256": sha256(REAL_MANIFEST),
              "quality_decisions_sha256": sha256(ROOT / "configs/rmfrd_quality_decisions.json"),
              "geometry_decisions_sha256": sha256(ROOT / "configs/rmfrd_geometry_decisions_v2.json"),
              "prior_selection_sha256": sha256(prior_path),
              "selection_update": "Preserve prior eligible identities/photos; fill only vacancies using the unchanged selection seed.",
              "test_and_validation_reduced": False, "scores_used_for_selection": False,
              "real_pixel_reconstruction_targets": False,
              "common_pretraining_note": "Shared identity initialization may use the larger LFW training partition; this small manifest controls subsequent comparable fine-tuning only."})
    prepare_real_pairs(real)
    print(f"Small fine-tuning selection: {len(rows)} images, {len(selections['lfw'])} LFW + {len(selections['rmfrd'])} RMFRD identities", flush=True)


def prepare_real_pairs(real):
    for split in ["validation", "test"]:
        rows = [r for r in real if r["split"] == split]
        clean = [i for i, r in enumerate(rows) if r["attribute"] == 0]
        masked = [i for i, r in enumerate(rows) if r["attribute"] == 1]
        positives, negatives = [], []
        for a in clean:
            for b in masked:
                pair = [a, b, int(rows[a]["person"] == rows[b]["person"])]
                (positives if pair[2] else negatives).append(pair)
        rng = np.random.default_rng(20261128)
        if len(negatives) > 50000:
            negatives = [negatives[int(i)] for i in rng.choice(len(negatives), 50000, replace=False)]
        if len(positives) > 2000:
            positives = [positives[int(i)] for i in rng.choice(len(positives), 2000, replace=False)]
        json_dump(FOLDER / f"real_{split}_pairs.json", {"rows": rows, "pairs": positives + negatives,
                  "positive_pairs": len(positives), "negative_pairs": len(negatives), "model_scores_computed": False})


class MixedTrainingDataset(Dataset):
    """Epoch input cache shared by all variants; images, never identity features."""
    def __init__(self, seed=42, epoch=0):
        self.cfg = settings()["data"]
        self.rows = json.loads((FOLDER / "train.json").read_text("utf-8"))
        self.people = sorted({r["person"] for r in self.rows})
        self.classes = {p: i for i, p in enumerate(self.people)}
        self.seed, self._epoch = seed, epoch
        self.renderer = BBoxMaskRenderer(ASSETS)
        self.pools = {
            "synthetic": [r for r in self.rows if r["dataset"] == "lfw"],
            "real_masked": [r for r in self.rows if r["dataset"] == "rmfrd" and r["attribute"] == 1],
            "clean": [r for r in self.rows if r["attribute"] == 0],
        }
        self.signature = hashlib.sha256(json.dumps({
            "train": sha256(FOLDER / "train.json"), "geometry": sha256(Path(__file__).with_name("geometry.py")),
            "mixed": sha256(Path(__file__)), "config": sha256(CONFIG), "seed": seed}, sort_keys=True).encode()).hexdigest()
        self.cache = FOLDER / "input_cache" / self.signature[:16]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.arrays, self.metadata = None, None

    @property
    def epoch(self):
        return self._epoch

    @epoch.setter
    def epoch(self, value):
        if value != self._epoch:
            self._epoch = value
            self.arrays, self.metadata = None, None

    @property
    def attribute_positive_probability(self):
        cfg = self.cfg["domain_probabilities"]
        return (round(len(self) * cfg["synthetic"]) + round(len(self) * cfg["real_masked"])) / len(self)

    def __len__(self):
        return self.cfg["epoch_samples"]

    def schedule(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        fractions = self.cfg["domain_probabilities"]
        counts = {k: round(len(self) * fractions[k]) for k in ["synthetic", "real_masked"]}
        counts["clean"] = len(self) - sum(counts.values())
        plan = []
        for domain, count in counts.items():
            pool = self.pools[domain]
            grouped = defaultdict(list)
            for row in pool:
                grouped[row["person"]].append(row)
            people = sorted(grouped)
            for _ in range(count):
                person = people[int(rng.integers(len(people)))]
                source = grouped[person][int(rng.integers(len(grouped[person])))]
                plan.append((domain, source))
        return [plan[int(i)] for i in rng.permutation(len(plan))]

    def parent_cache(self):
        parent = self.cfg.get("reusable_input_parent")
        if not parent:
            return None
        folder = ROOT / parent["folder"]
        spec = json.loads((ROOT / parent["run_specification"]).read_text("utf-8"))
        manifest, configuration = folder / "train.json", ROOT / parent["config"]
        geometry_hash = sha256(Path(__file__).with_name("geometry.py"))
        if (sha256(manifest) != spec["training_manifest_sha256"]
                or sha256(configuration) != spec["small_config_sha256"]
                or geometry_hash != spec["code"]["geometry.py"]):
            raise ValueError("Parent inputs no longer match their recorded training provenance")
        signature = hashlib.sha256(json.dumps({"train": sha256(manifest), "geometry": geometry_hash,
            "mixed": spec["code"]["mixed.py"], "config": sha256(configuration), "seed": self.seed}, sort_keys=True).encode()).hexdigest()
        path = folder / "input_cache" / signature[:16] / f"epoch_{self.epoch:03d}.npy"
        if not path.exists() or not path.with_suffix(".json").exists():
            return None
        meta = json.loads(path.with_suffix(".json").read_text("utf-8"))
        if meta["signature"] != signature or meta["cache_sha256"] != sha256(path):
            raise ValueError("Parent input cache integrity check failed")
        originals = {r["original_id"]: r for r in json.loads(manifest.read_text("utf-8"))}
        return np.load(path, mmap_mode="r"), meta["samples"], originals, path

    def prepare_cache(self):
        path = self.cache / f"epoch_{self.epoch:03d}.npy"
        meta_path = path.with_suffix(".json")
        if path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text("utf-8"))
            if meta["signature"] != self.signature:
                raise ValueError("Input cache signature mismatch")
            self.arrays = np.load(path, mmap_mode="r")
            self.metadata = meta["samples"]
            return
        temporary = path.with_suffix(".partial.npy")
        arrays = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(len(self), 7, 112, 112))
        samples = []
        parent, reused = self.parent_cache(), 0
        for i, (domain, row) in enumerate(self.schedule()):
            seed = stable_seed(f"{self.epoch}:{i}:{row['original_id']}", self.seed)
            if parent is not None:
                parent_arrays, parent_samples, parent_rows, _ = parent
                previous = parent_samples[i]
                old_row = parent_rows.get(row["original_id"], {})
                keys = ["source", "person", "bbox", "landmarks", "matrix", "aligned_sha256", "pixel_sha256"]
                if (previous["domain"] == domain and previous["original_id"] == row["original_id"]
                        and previous["augmentation_seed"] == seed and all(old_row.get(k) == row.get(k) for k in keys)):
                    arrays[i] = parent_arrays[i]
                    samples.append({**previous, "identity": self.classes[row["person"]]})
                    reused += 1
                    continue
            rng = np.random.default_rng(seed)
            if domain == "synthetic":
                rate = float(rng.integers(1, 9) / 10)
                raw = open_source(row["source"])
                masked, alpha, area = self.renderer.render(raw, row["bbox"], row["landmarks"], rate, seed)
                image, clean = np.asarray(align(masked, row["matrix"])), np.asarray(align(raw, row["matrix"]))
                mask = np.asarray(align(alpha, row["matrix"]))
                paired, attribute = True, 1
            else:
                with Image.open(ROOT / row["image_path"]) as f:
                    image = np.asarray(f.convert("RGB")).copy()
                clean = image.copy()
                mask = np.zeros((112, 112), dtype=np.uint8)
                rate, area = (0. if domain == "clean" else -1.), None
                attribute = int(domain == "real_masked")
                paired = row["dataset"] == "lfw"
            if rng.random() < .5:
                image, clean, mask = image[:, ::-1], clean[:, ::-1], mask[:, ::-1]
            arrays[i, :3] = image.transpose(2, 0, 1)
            arrays[i, 3:6] = clean.transpose(2, 0, 1)
            arrays[i, 6] = mask
            samples.append({"identity": self.classes[row["person"]], "attribute": attribute, "paired": paired, "rate": rate,
                            "domain": domain, "original_id": row["original_id"], "augmentation_seed": seed, "area": area})
            if i % 384 == 0:
                print(f"Input cache s{self.seed} epoch {self.epoch}: {i}/{len(self)}", flush=True)
        arrays.flush()
        del arrays
        temporary.replace(path)
        json_dump(meta_path, {"signature": self.signature, "seed": self.seed, "epoch": self.epoch, "samples": samples,
                             "cache_sha256": sha256(path), "kind": "exact uint8 model inputs, not latent features",
                             "reused_parent_input_count": reused, "parent_cache": str(parent[3]) if parent else None,
                             "domain_counts": dict(Counter(s["domain"] for s in samples))})
        print(f"Input cache s{self.seed} epoch {self.epoch}: reused {reused}/{len(self)} identical parent inputs", flush=True)
        self.arrays, self.metadata = np.load(path, mmap_mode="r"), samples

    def __getitem__(self, i):
        if self.arrays is None:
            self.prepare_cache()
        values = torch.from_numpy(self.arrays[i].astype(np.float32) / 255)
        row = self.metadata[i]
        return {"image": values[:3], "clean": values[3:6], "mask": values[6:7],
                **{key: row[key] for key in ["identity", "attribute", "paired", "rate"]}}


class MixedValidation(ValidationInputs):
    def __init__(self):
        super().__init__()
        payload = json.loads((FOLDER / "real_validation_pairs.json").read_text("utf-8"))
        self.real_rows = payload["rows"]
        self.real_pairs = np.asarray(payload["pairs"], dtype=np.int64)
        arrays = []
        for row in self.real_rows:
            with Image.open(ROOT / row["image_path"]) as f:
                arrays.append(np.asarray(f.convert("RGB")).transpose(2, 0, 1))
        self.real_images = np.stack(arrays)

    def evaluate(self, model, batch_size=16):
        result = super().evaluate(model, batch_size)
        training = model.training
        device = next(model.parameters()).device
        model.eval()
        embeddings, logits = [], []
        with torch.inference_mode():
            for start in range(0, len(self.real_rows), batch_size):
                images = torch.from_numpy(self.real_images[start:start + batch_size].astype(np.float32) / 255).to(device)
                output = model(images)
                embeddings.append(output["embedding"].cpu().numpy())
                if output["attribute"] is not None:
                    logits.extend(output["attribute"].cpu().tolist())
        embedding = np.concatenate(embeddings)
        a, b, labels = self.real_pairs.T
        result["real_validation"] = verification_metrics(labels, (embedding[a] * embedding[b]).sum(1))
        if logits:
            labels = np.array([r["attribute"] for r in self.real_rows])
            predicted = np.asarray(logits) >= 0
            result["real_validation"]["attribute_accuracy"] = float((predicted == labels).mean())
            result["real_validation"]["attribute_balanced_accuracy"] = float(np.mean([(predicted[labels == k] == k).mean() for k in [0, 1]]))
        model.train(training)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["select", "cache"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epoch", type=int, default=1)
    args = parser.parse_args()
    if args.action == "select":
        build_selection()
    else:
        MixedTrainingDataset(args.seed, args.epoch).prepare_cache()
