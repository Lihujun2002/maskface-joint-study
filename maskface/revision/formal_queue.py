"""Execute only a registered design, then seal and evaluate it."""
from __future__ import annotations

import os
import subprocess
import sys

from maskface.common import ROOT, json_dump

from .data import OUTPUT
from .final_protocol import FINAL, assert_file_hashes, now, read, seal
from .mixed import FOLDER


def run():
    if (FOLDER / "cache_preparation.lock").exists():
        raise RuntimeError("Wait for the independent input preparation queue before starting formal training")
    design = read(FINAL / "design.json")
    assert_file_hashes(design["files"])
    assert_file_hashes(design["training_inputs"])
    lock = FINAL / "formal_queue.lock"
    with lock.open("x", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    state = {"pid": os.getpid(), "started_at": now(), "completed": []}

    def status(phase, **details):
        state.update(phase=phase, updated_at=now(), **details)
        json_dump(FINAL / "queue_status.json", state)
        print({"phase": phase, **details}, flush=True)

    try:
        for record in design["runs"]:
            assert_file_hashes(design["files"])
            args = record["arguments"]
            folder = OUTPUT / "small_development" / args["name"]
            if not (folder / "complete.json").exists():
                module = record["source_specification"].get("training_engine")
                if module is None:
                    module = "tuned_engine" if record["source_specification"].get("implementation") == "regional_attribute_v3" else "small_engine"
                if module not in {"fast_engine", "paired_engine", "tuned_engine", "small_engine"}:
                    raise ValueError(f"Unregistered training engine: {module}")
                command = [sys.executable, "-X", "utf8", "-m", "maskface.revision." + module]
                for key, value in args.items():
                    if value is not None:
                        command.extend(["--" + key.replace("_", "-"), str(value)])
                with (FINAL / f"{args['name']}.log").open("a", encoding="utf-8") as log:
                    child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    status("training", current=args["name"], child_pid=child.pid)
                    if child.wait():
                        raise RuntimeError(f"Formal training failed: {args['name']}")
            state["completed"].append(args["name"])
        status("sealing_models_and_inputs", current=None, child_pid=None)
        seal()
        status("final_evaluation")
        from .final_evaluation import evaluate
        evaluate()
        status("statistical_verification")
        from .final_statistics import summarize
        summarize()
        status("results_complete_delivery_pending")
    except Exception as exc:
        status("failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    run()
