"""A recorded, bounded second development candidate; never opens test scores."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from maskface.common import ROOT, json_dump, sha256

from .data import OUTPUT
from .development_review import review, summarize
from .final_protocol import development_gates, now

FOLDER = OUTPUT / "small_development"
CONFIG = ROOT / "configs/a07_revision_tuned_v3.json"
INITIAL = "artifacts/a07_revision_v1/development/r18_synthetic_warmup_s42/best.pt"


def run():
    lock = FOLDER / "tuned_queue_v3.lock"
    with lock.open("x", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    state = {"pid": os.getpid(), "started_at": now(), "completed": [], "config_sha256": sha256(CONFIG)}

    def status(phase, **details):
        state.update(phase=phase, updated_at=now(), **details)
        json_dump(FOLDER / "tuned_queue_v3_status.json", state)
        print(json.dumps({"phase": phase, **details}, ensure_ascii=False), flush=True)

    try:
        status("waiting_for_v2")
        deadline = time.monotonic() + 4 * 3600
        while True:
            previous = json.loads((FOLDER / "development_queue_v2_status.json").read_text("utf-8"))
            if previous["phase"] == "failed":
                raise RuntimeError("Existing v2 queue failed; inspect before proceeding")
            if previous["phase"] == "development_complete_requires_validation_review":
                break
            if time.monotonic() > deadline:
                raise TimeoutError("The previous queue has not completed; inspect without starting competing training")
            time.sleep(15)
        names = [f"mixed_{v}_s42_v2" for v in ["B", "A", "AT", "AR", "ART"]]
        gates = development_gates([summarize(n) for n in names])
        json_dump(FOLDER / "v2_gate_review.json", {"checked_at": now(), "gates": gates})
        if all(gates.values()):
            status("existing_v2_candidate_meets_development_gates", current=None)
            return
        cfg = json.loads(CONFIG.read_text("utf-8"))
        common = []
        for key, value in cfg["comparison"].items():
            common.extend(["--" + key.replace("_", "-"), str(value)])
        restorer = "artifacts/a07_revision_v1/small_development/common_restorer_v3/best.pt"
        jobs = [("common_restorer_v3", "AR", ["--stage", "restorer", "--epochs", "8",
                 "--input-epoch-offset", "4", "--restorer-lr", "0.001", "--final-lr-ratio", "0.2",
                 "--restoration-initial", cfg["recovery_preparation"]["initial"]])]
        jobs.extend((f"mixed_{v}_s42_v3", v, ["--restoration-initial", restorer] if "R" in v else [])
                    for v in ["B", "A", "AT", "AR", "ART"])
        for name, variant, extra in jobs:
            command = [sys.executable, "-X", "utf8", "-m", "maskface.revision.tuned_engine",
                       "--name", name, "--variant", variant, "--initial", INITIAL, *common, *extra]
            with (FOLDER / f"{name}.log").open("a", encoding="utf-8") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                status("training", current=name, child_pid=child.pid, command=command)
                if child.wait():
                    raise RuntimeError(f"Development training failed: {name}")
            state["completed"].append(name)
            selected = [n for n in state["completed"] if n.startswith("mixed_")]
            if selected:
                review(selected, FOLDER / "development_comparison_v3")
        gates = development_gates([summarize(f"mixed_{v}_s42_v3") for v in ["B", "A", "AT", "AR", "ART"]])
        status("development_complete_requires_review", gates=gates, current=None, child_pid=None)
    except Exception as exc:
        status("failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    run()
