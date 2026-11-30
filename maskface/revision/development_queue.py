"""Run the five small development comparisons sequentially on one CPU."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from maskface.common import ROOT, json_dump, sha256

from .data import OUTPUT
from .development_review import review
from .input_audit import audit

FOLDER = OUTPUT / "small_development"
INITIAL = "artifacts/a07_revision_v1/development/r18_synthetic_warmup_s42/best.pt"


def run_queue(version="v2", wait_for=None):
    FOLDER.mkdir(parents=True, exist_ok=True)
    state_path = FOLDER / f"development_queue_{version}_status.json"
    # Exclusive creation prevents accidentally starting two CPU-heavy queues.
    lock = FOLDER / f"development_queue_{version}.lock"
    with lock.open("x", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    state = {"pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat(),
             "purpose": "validation-only development; no final test scoring or automatic formal promotion",
             "initial_sha256": sha256(ROOT / INITIAL), "completed": []}

    def status(phase, **values):
        state.update(phase=phase, updated_at=datetime.now(timezone.utc).isoformat(), **values)
        json_dump(state_path, state)
        print(json.dumps({"phase": phase, **values}, ensure_ascii=False), flush=True)

    try:
        if wait_for:
            status("waiting_for_existing_run", current=wait_for)
            deadline = time.monotonic() + 2 * 3600
            while not (FOLDER / wait_for / "complete.json").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Existing run did not complete within two hours: {wait_for}")
                time.sleep(15)
            state["completed"].append(wait_for)
        common_restorer = f"common_restorer_{version}"
        restorer_initial = f"artifacts/a07_revision_v1/small_development/{common_restorer}/best.pt"
        jobs = [
            (f"mixed_B_s42_{version}", "B", []),
            (f"mixed_A_s42_{version}", "A", []),
            (common_restorer, "AR", ["--stage", "restorer", "--epochs", "4", "--restorer-lr", "0.001"]),
            (f"mixed_AT_s42_{version}", "AT", []),
            (f"mixed_AR_s42_{version}", "AR", ["--restoration-initial", restorer_initial]),
            (f"mixed_ART_s42_{version}", "ART", ["--restoration-initial", restorer_initial]),
        ]
        for name, variant, extra in jobs:
            command = [sys.executable, "-X", "utf8", "-m", "maskface.revision.small_engine",
                       "--name", name, "--variant", variant, "--initial", INITIAL, *extra]
            if name != wait_for:
                log = FOLDER / f"{name}.log"
                with log.open("a", encoding="utf-8") as output:
                    output.write(f"\nInvocation {datetime.now(timezone.utc).isoformat()}\n")
                    output.flush()
                    child = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    status("training", current=name, child_pid=child.pid, log=str(log), command=command)
                    returncode = child.wait()
                if returncode:
                    raise RuntimeError(f"Training failed with exit code {returncode}: {name}; see {log}")
                state["completed"].append(name)
            selected = [job[0] for job in jobs if job[0] in state["completed"] and job[0] != common_restorer]
            review(selected, FOLDER / f"development_comparison_{version}")
            if variant == "B":
                status("auditing_constructed_training_inputs", current=name)
                result = audit(42, 12)
                if not (result["complete"] and result["construction_fraction_pass"] and result["area_pass"]):
                    raise ValueError("Actual constructed inputs failed the declared data requirements")
        status("development_complete_requires_validation_review", current=None, child_pid=None)
    except Exception as exc:
        status("failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v2", choices=["v2"])
    parser.add_argument("--wait-for", choices=["mixed_B_s42_v2"])
    args = parser.parse_args()
    run_queue(args.version, args.wait_for)
