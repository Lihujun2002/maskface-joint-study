"""Freeze comparable training and checkpoints before any new test scoring."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from maskface.common import ROOT, json_dump, sha256

from .data import ASSETS, OUTPUT, prepare_evaluation, read_rows
from .data import FOLDER as LFW_FOLDER
from .development_review import summarize
from .input_audit import audit_filename
from .mixed import CONFIG, FOLDER, MixedTrainingDataset

FINAL = OUTPUT / "final"
FORMAL_PLAN = ROOT / "configs/a07_final_small.json"
VARIANTS = ["B", "A", "AT", "AR", "ART"]


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def now():
    return datetime.now(timezone.utc).isoformat()


def assert_file_hashes(files):
    for relative, expected in files.items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Frozen artifact is missing or changed: {relative}")


def development_gates(candidates):
    by = {r["variant"]: r for r in candidates}
    if set(by) != set(VARIANTS) or len(candidates) != 5:
        raise ValueError("One completed development candidate is required for every variant")
    if not all(r["complete"] and r["seed"] == 42 and r["stage"] == "comparison" for r in candidates):
        raise ValueError("Development candidates must be complete seed-42 comparison runs")
    b, a, at, ar, art = [by[v] for v in VARIANTS]
    return {
        "mean_tar_gain_at_least_6pp": art["mean_tar_pct"] - b["mean_tar_pct"] >= 6,
        "attention_high_occlusion_tar_gain": a["high_tar_pct"] > b["high_tar_pct"],
        "attention_high_occlusion_eer_reduction": a["high_eer_pct"] < b["high_eer_pct"],
        "complete_high_occlusion_tar_gain": art["high_tar_pct"] > b["high_tar_pct"],
        "complete_high_occlusion_eer_reduction": art["high_eer_pct"] < b["high_eer_pct"],
        "restoration_identity_gain": art["mean_tar_pct"] > at["mean_tar_pct"],
        "attribute_identity_gain": art["mean_tar_pct"] > ar["mean_tar_pct"],
        "synthetic_attribute_at_least_95pct": (art["synthetic_attribute_pct"] or 0) >= 95,
        "real_attribute_at_least_95pct": (art["real_attribute_pct"] or 0) >= 95,
    }


def register(names, closure_reason=None):
    """Called after validation development, before additional formal seeds."""
    if (OUTPUT / "new_test_access.json").exists():
        raise ValueError("This test partition has already been opened; do not register a new tuned design")
    path = FINAL / "design.json"
    if path.exists():
        raise ValueError("Final design already exists; resume it without overwriting")
    candidates = [summarize(n) for n in names]
    gates = development_gates(candidates)
    json_dump(OUTPUT / "development_gate_review.json", {"checked_at": now(), "gates": gates, "candidates": candidates})
    if not all(gates.values()) and not closure_reason:
        raise ValueError(f"Continue validation development: {[k for k, v in gates.items() if not v]}")
    specs = {r["variant"]: read(OUTPUT / "small_development" / r["name"] / "specification.json") for r in candidates}
    common_fields = ["seed", "epochs", "stage", "batch_size", "microbatch", "threads", "backbone_lr", "head_lr", "initial"]
    common_fields += [key for key in ["final_lr_ratio", "epoch_samples"] if key in specs["B"]["arguments"]]
    for variant, spec in specs.items():
        if any(spec["arguments"][key] != specs["B"]["arguments"][key] for key in common_fields):
            raise ValueError(f"Unequal identity-training conditions for {variant}")
        for key in ["code", "training_manifest_sha256", "lfw_manifest_sha256", "lfw_validation_pairs_sha256", "real_validation_pairs_sha256", "identity_initial_sha256"]:
            if spec[key] != specs["B"][key]:
                raise ValueError(f"Incompatible shared provenance: {variant}, {key}")
    if specs["AR"]["restorer_initial_sha256"] != specs["ART"]["restorer_initial_sha256"]:
        raise ValueError("AR and ART require the same common recovery initialization")
    plan = read(FORMAL_PLAN)
    if len(set(plan["common_seeds"])) < 3:
        raise ValueError("Every variant requires at least three distinct formal seeds")
    runs = []
    by = {r["variant"]: r for r in candidates}
    for variant in VARIANTS:
        seeds = plan["common_seeds"] + (plan["additional_seeds"] if variant in plan["additional_seed_variants"] else [])
        for seed in seeds:
            args = dict(specs[variant]["arguments"])
            args.update(seed=seed, name=by[variant]["name"] if seed == 42 else f"formal_{variant}_s{seed}")
            runs.append({"variant": variant, "seed": seed, "arguments": args,
                         "source_specification": {k: v for k, v in specs[variant].items() if k not in {"arguments", "classes", "device", "epochs"}}})
    sources = [CONFIG, FORMAL_PLAN, FOLDER / "train.json", FOLDER / "selection.json", FOLDER / "real_validation_pairs.json",
               FOLDER / "real_test_pairs.json", LFW_FOLDER / "manifest.json", LFW_FOLDER / "evaluation/validation/pairs.json"]
    for name in ["models.py", "geometry.py", "mixed.py", "data.py", "real_data.py", "quality.py", "quality_v2.py", "input_audit.py",
                 "evaluation.py", "small_engine.py", "engine.py", "final_protocol.py", "final_evaluation.py", "final_statistics.py"]:
        sources.append(Path(__file__).with_name(name))
    sources.extend([ROOT / "maskface/common.py", ROOT / "maskface/research/models.py", ROOT / "maskface/research/metrics.py", ROOT / "maskface/research/images.py"])
    sources.extend(ASSETS.glob("*.png"))
    sources.extend((LFW_FOLDER / "evaluation/validation").glob("*.npz"))
    sources.extend(ROOT / r["image_path"] for r in read(FOLDER / "real_validation_pairs.json")["rows"])
    training_inputs = {}
    for seed in plan["common_seeds"] + plan["additional_seeds"]:
        dataset = MixedTrainingDataset(seed)
        audit_path = dataset.cache / audit_filename(specs['B']['arguments']['epochs'], specs['B']['arguments'].get('epoch_samples'))
        audit = read(audit_path)
        if audit["input_signature"] != dataset.signature or not all(audit[k] for k in ["complete","construction_fraction_pass","area_pass"]):
            raise ValueError(f"Unverified formal input construction: seed {seed}")
        sources.append(audit_path)
        for record in audit["evidence"]:
            pixels = FOLDER / record["cache"]
            training_inputs[str(pixels.relative_to(ROOT))] = record["sha256"]
            ledger = pixels.with_suffix(".json")
            if sha256(ledger) != record["ledger_sha256"]:
                raise ValueError(f"Input sampling ledger changed: {ledger}")
            sources.append(ledger)
    assert_file_hashes(training_inputs)
    test_sources = {r["source"]:r["original_id"] for r in read_rows() if r["split"]=="test"}
    assert_file_hashes(test_sources)
    sources.append(Path(__file__).with_name("model_factory.py"))
    if specs["B"].get("implementation") == "regional_attribute_v3":
        sources.extend(Path(__file__).with_name(name) for name in ["tuned_models.py", "tuned_engine.py"])
    if specs["B"].get("training_engine") in {"paired_engine", "fast_engine"}:
        sources.extend(Path(__file__).with_name(name) for name in ["paired_engine.py", "paired_views.py", "clean_pretrain.py"])
        sources.extend([ROOT / "configs/a07_revision_paired_v4.json", OUTPUT / "small_development/paired_v4_initial_selection.json"])
        for row in read(FOLDER / "train.json"):
            if row["dataset"] == "rmfrd" and row["attribute"] == 0:
                image = ROOT / row["image_path"]
                if sha256(image) != row["aligned_sha256"]:
                    raise ValueError("Real clean training counterpart changed")
                sources.append(image)
    if specs["B"].get("training_engine") == "fast_engine":
        sources.extend([Path(__file__).with_name('fast_engine.py'), Path(__file__).with_name('conservative_engine.py'),
                        ROOT / 'configs/a07_final_speed.json'])
    for spec in specs.values():
        for key in ["initial", "restoration_initial"]:
            if spec["arguments"].get(key):
                checkpoint = ROOT / spec["arguments"][key]
                sources.extend([checkpoint, checkpoint.with_name("specification.json")])
    design = {"registered_at": now(), "status": "training_and_analysis_design_frozen_before_test_scores",
              "files": {str(p.relative_to(ROOT)): sha256(p) for p in sources}, "runs": runs,
              "training_inputs": training_inputs, "unscored_test_source_images": test_sources,
              "development_gates": gates, "common_seeds": plan["common_seeds"],
              "development_closure_reason": closure_reason,
              "unmet_development_targets": [key for key, passed in gates.items() if not passed],
              "registration_is_not_performance_acceptance": True,
              "confirmatory_seeds": plan["common_seeds"] + plan["additional_seeds"],
              "confirmatory_comparisons": [["ART", "B", "mean_tar"], ["A", "B", "high_tar"], ["ART", "B", "high_tar"]],
              "confirmatory_method": plan["confirmatory_method"],
              "convergence": plan["convergence"],
              "statistics": "predeclared paired t test with exact fallback for zero variance; Holm across three confirmatory comparisons; exact signed-rank sensitivity analysis",
              "checkpoint_selection": "max validation mean TAR over 10%-80%, then min EER; epoch zero eligible",
              "deployment_threshold": "maximum validation low-FAR threshold over nine synthetic conditions and real validation",
              "seed_scope": "fine-tuning uncertainty conditional on the shared pretrained identity and recovery checkpoints",
              "development_seed_42_reused": True, "test_scores_used_for_selection": False}
    json_dump(path, design)
    print(f"Registered {len(runs)} formal comparisons", flush=True)


def seal():
    design_path = FINAL / "design.json"
    design = read(design_path)
    assert_file_hashes(design["files"])
    assert_file_hashes(design["training_inputs"])
    assert_file_hashes(design["unscored_test_source_images"])
    if (FINAL / "sealed.json").exists():
        verify_seal()
        return
    if (OUTPUT / "new_test_access.json").exists():
        raise ValueError("Cannot reseal models after opening the test partition")
    models = []
    for run in design["runs"]:
        folder = OUTPUT / "small_development" / run["arguments"]["name"]
        spec, complete = read(folder / "specification.json"), read(folder / "complete.json")
        if spec["arguments"] != run["arguments"]:
            raise ValueError(f"Formal arguments differ: {folder.name}")
        if any(spec[k] != v for k, v in run["source_specification"].items()):
            raise ValueError(f"Formal sources differ: {folder.name}")
        reviewed = summarize(folder.name)
        if not reviewed["complete"] or reviewed["completed_epochs"] != run["arguments"]["epochs"]:
            raise ValueError(f"Incomplete formal run: {folder.name}")
        model_path = folder / "best.pt"
        if complete["best_sha256"] != sha256(model_path):
            raise ValueError(f"Changed model: {folder.name}")
        models.append({**run, "checkpoint": str(model_path.relative_to(ROOT)), "checkpoint_sha256": sha256(model_path),
                       "specification_sha256": sha256(folder / "specification.json"),
                       "history_sha256": sha256(folder / "history.json"), "validation": reviewed["validation"],
                       "best_epoch": reviewed["best_epoch"]})
    # Input construction uses fixed seeds and source geometry only. No identity
    # model is called during this preparation step.
    prepare_evaluation("test")
    inputs = [p for p in (LFW_FOLDER / "evaluation/test").iterdir() if p.suffix in {".npz", ".json"}]
    for row in read(FOLDER / "real_test_pairs.json")["rows"]:
        if sha256(ROOT / row["image_path"]) != row["aligned_sha256"]:
            raise ValueError("Real test image differs from its recorded preprocessing output")
        inputs.append(ROOT / row["image_path"])
    seal = {"sealed_at": now(), "design_sha256": sha256(design_path), "models": models,
            "test_inputs": {str(p.relative_to(ROOT)): sha256(p) for p in inputs}, "test_scores_computed": False}
    json_dump(FINAL / "sealed.json", seal)
    print("All declared models and unscored test inputs sealed", flush=True)


def verify_seal(open_test=False):
    path, design_path = FINAL / "sealed.json", FINAL / "design.json"
    if not path.exists():
        raise ValueError("Final test access requires a completed checkpoint seal")
    seal, design = read(path), read(design_path)
    if sha256(design_path) != seal["design_sha256"]:
        raise ValueError("Final design changed after model sealing")
    expected = {(r["variant"], r["seed"], r["arguments"]["name"]) for r in design["runs"]}
    actual = {(r["variant"], r["seed"], r["arguments"]["name"]) for r in seal["models"]}
    if not expected or actual != expected or len(seal["models"]) != len(design["runs"]):
        raise ValueError("Sealed models do not cover the complete registered design")
    assert_file_hashes(design["files"])
    assert_file_hashes(seal["test_inputs"])
    for model in seal["models"]:
        assert_file_hashes({model["checkpoint"]: model["checkpoint_sha256"]})
        folder = (ROOT / model["checkpoint"]).parent
        assert_file_hashes({str((folder / "specification.json").relative_to(ROOT)): model["specification_sha256"],
                            str((folder / "history.json").relative_to(ROOT)): model["history_sha256"]})
    marker = OUTPUT / "new_test_access.json"
    if marker.exists() and read(marker)["seal_sha256"] != sha256(path):
        raise ValueError("Test partition was already accessed under a different frozen model set")
    if open_test and not marker.exists():
        json_dump(marker, {"first_access_at": now(), "seal_sha256": sha256(path), "design_sha256": sha256(design_path)})
    return seal


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["register", "seal", "verify"])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--closure-reason", help="Record why bounded development is closed despite unmet targets. Targets and negative results remain unchanged.")
    args = parser.parse_args()
    {"register": lambda: register(args.names, args.closure_reason), "seal": seal, "verify": verify_seal}[args.action]()
