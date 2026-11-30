"""Prepare reusable training pixels on one low-priority CPU thread, no model training."""
from __future__ import annotations

import os

# Set these before importing numeric runtimes; this process leaves cores for training.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch

from maskface.common import json_dump

from .final_protocol import now
from .input_audit import audit
from .mixed import FOLDER, MixedTrainingDataset


def run():
    torch.set_num_threads(1)
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    lock = FOLDER / "cache_preparation.lock"
    with lock.open("x", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    status = {"pid": os.getpid(), "started_at": now(), "purpose": "training pixels only; no model or test scores", "completed": []}
    try:
        for seed in [3407, 2026]:
            dataset = MixedTrainingDataset(seed)
            for epoch in range(1, 13):
                status.update(phase="constructing", seed=seed, epoch=epoch, updated_at=now())
                json_dump(FOLDER / "cache_preparation_status.json", status)
                dataset.epoch = epoch
                dataset.prepare_cache()
            result = audit(seed, 12)
            if not all(result[k] for k in ["complete", "construction_fraction_pass", "area_pass"]):
                raise ValueError(f"Training pixel audit failed: seed {seed}")
            status["completed"].append(seed)
        status.update(phase="complete", updated_at=now())
        json_dump(FOLDER / "cache_preparation_status.json", status)
    except Exception as exc:
        status.update(phase="failed", error=f"{type(exc).__name__}: {exc}", updated_at=now())
        json_dump(FOLDER / "cache_preparation_status.json", status)
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    run()
