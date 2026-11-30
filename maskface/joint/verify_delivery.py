"""Independent consistency checks over completed results and exported documents."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
from docx import Document
from pptx import Presentation

from maskface.common import json_dump, sha256

from .data import FOLDER, OUTPUT, settings
from .evaluate import registered_runs


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def verify():
    cfg = settings()
    directory = Path(cfg["delivery_directory"])
    checks = []

    def check(condition, name, detail):
        checks.append({"check": name, "passed": bool(condition), "detail": detail})
        if not condition:
            json_dump(directory / "交付校验结果.json", {"passed": False, "checks": checks})
            raise ValueError(f"Delivery validation failed: {name}: {detail}")

    frozen = read(OUTPUT / "frozen.json")
    check(len(frozen["runs"]) == 21, "formal_run_count", len(frozen["runs"]))
    identity_rows = {name: read(FOLDER / name / "manifest.json") for name in ["fresh", "real"]}
    first_pairs = {}
    selections = []
    for variant, seed in registered_runs(cfg):
        tag = f"{variant}/{seed}"
        folder = OUTPUT / "formal" / f"{variant}_seed{seed}"
        run, history = read(folder / "run.json"), read(folder / "history.json")
        check(run["complete"] and len(history) == cfg["epochs"] == run["epochs"], f"{tag}:complete", len(history))
        epochs = [r["epoch"] for r in history if r["validation"] is not None]
        check(epochs == [4, 8, 12, 16], f"{tag}:validation_schedule", epochs)
        result = read(OUTPUT / "evaluation" / f"{variant}_seed{seed}.json")
        check(result["epoch"] in [0, 4, 8, 12, 16], f"{tag}:selected_epoch", result["epoch"])
        check(sha256(folder / "best.pt") == result["checkpoint_sha256"], f"{tag}:model_hash", result["checkpoint_sha256"])
        selections.append({"variant": variant, "seed": seed, "best_epoch": result["epoch"],
                           "best_validation_tar": run["best_validation_tar"], "seconds": run["seconds"],
                           "quality_constraints_met": run["validation_quality_constraints_met"]})
        for name in ["fresh", "real"]:
            scores = np.load(OUTPUT / "evaluation/pair_scores" / f"{name}_{variant}_{seed}.npz")
            pairs, truth = scores["pairs"], scores["labels"]
            rows = identity_rows[name]
            pair_truth = np.asarray([int(rows[a]["person"] == rows[b]["person"]) for a, b in pairs])
            check(np.array_equal(pair_truth, truth) and np.all(pairs[:, 0] != pairs[:, 1]), f"{tag}:{name}:pair_labels", len(truth))
            if name not in first_pairs:
                first_pairs[name] = (pairs.copy(), truth.copy())
            check(np.array_equal(first_pairs[name][0], pairs) and np.array_equal(first_pairs[name][1], truth),
                  f"{tag}:{name}:same_pairs", len(pairs))
            for index, metric in enumerate(result[name]["by_rate"]):
                values = scores[f"rate_{index if name == 'fresh' else 0}"]
                check(np.isfinite(values).all(), f"{tag}:{name}:{index}:finite_scores", len(values))
                negatives = np.sort(values[truth == 0])[::-1]
                boundary = negatives[math.floor(cfg["far_target"] * len(negatives))]
                # Independent order-statistic calculation: strictly beat the first
                # disallowed negative score, including tied negative scores.
                direct_tar = float(np.mean(values[truth == 1] > boundary))
                check(abs(direct_tar - metric["roc_tar_at_far"]) < 1e-10,
                      f"{tag}:{name}:{index}:independent_low_far", direct_tar)
                threshold = result[name]["thresholds"]["far"]
                actual_far = float(np.mean(values[truth == 0] >= threshold))
                check(abs(actual_far - metric["actual_far"]) < 1e-10,
                      f"{tag}:{name}:{index}:actual_far", actual_far)
            if "attribute" in result[name]:
                matrix = np.asarray(result[name]["attribute"]["confusion_matrix"])
                expected = len(rows) * (9 if name == "fresh" else 1)
                check(matrix.sum() == expected, f"{tag}:{name}:attribute_count", int(matrix.sum()))
    pd.DataFrame(selections).to_csv(OUTPUT / "selected_checkpoints.csv", index=False, encoding="utf-8-sig")
    check(read(OUTPUT / "coverage_audit.json")["all_cached_pixels_match"], "coverage_pixel_parity", "100 originals, 800 versions")
    markdown = (directory / "技术报告.md").read_text("utf-8")
    check("{{" not in markdown, "report_placeholders", "No unfilled result placeholders")
    count = read(directory / "报告字数与引用核对.json")
    document_path = directory / read(directory / "交付文档入口.json")["word_report"]
    document = Document(document_path)
    word_text = "\n".join([p.text for p in document.paragraphs] + [cell.text for table in document.tables for row in table.rows for cell in row.cells])
    check(len(re.findall(r"[\u4e00-\u9fff]", word_text)) >= count["body_chinese_characters_including_tables"] * .95,
          "final_word_document_text", document_path.name)
    metadata = read(OUTPUT / "references_metadata.json")
    recent = sum(2024 <= item["published"]["date-parts"][0][0] <= 2026 for item in metadata)
    check(recent >= 8 and count["references"] >= 15, "reference_dates_and_count",
          {"recent_from_doi_metadata": recent, "total": count["references"]})
    check(5000 <= count["body_chinese_characters_including_tables"] <= 8000, "report_chinese_count", count)
    total_words = count["body_chinese_characters_plus_latin_numeric_tokens"]
    check(5000 <= total_words <= 8000, "body_chinese_and_latin_token_count", total_words)
    with fitz.open(directory / "技术报告.pdf") as pdf:
        texts = [page.get_text() for page in pdf]
        chinese = len(re.findall(r"[\u4e00-\u9fff]", "\n".join(texts)))
        check(chinese >= count["body_chinese_characters_including_tables"] * .95,
              "pdf_chinese_text_preserved", {"chinese_characters": chinese, "pages": len(pdf), "creator": pdf.metadata.get("creator")})
        check(all(text.strip() for text in texts), "pdf_no_empty_pages", len(pdf))
    presentation = Presentation(directory / read(directory / "交付文档入口.json")["presentation"])
    check(len(presentation.slides) == 14, "presentation_slides", len(presentation.slides))
    for i, slide in enumerate(presentation.slides, 1):
        check(bool(slide.notes_slide.notes_text_frame.text.strip()), f"slide{i}:speaker_notes", "Embedded")
        outside = [shape.name for shape in slide.shapes if shape.left < 0 or shape.top < 0
                   or shape.left + shape.width > presentation.slide_width + 10000
                   or shape.top + shape.height > presentation.slide_height + 10000]
        check(not outside, f"slide{i}:geometry", outside)
    with fitz.open(directory / "答辩汇报.pdf") as pdf:
        check(len(pdf) == 14, "presentation_pdf_pages", len(pdf))
    launcher = directory / "启动演示.cmd"
    if launcher.exists():
        check(b"\r\r\n" not in launcher.read_bytes(), "launcher_windows_line_endings", "No duplicate carriage returns")
    demo_result = directory / "过程与依据/演示实测/演示API核验.json"
    if demo_result.exists():
        demo = read(demo_result)
        check(demo["passed"] and demo["successful_cases"] == 13 and demo["browser_ui"]["passed"]
              and demo["missing_input_rejected"] and demo["test_server_stopped"], "delivered_demo_acceptance", "13 API cases, missing input, browser upload and results")
    if (directory / "文件校验清单.json").exists():
        check(demo_result.exists(), "final_demo_evidence_present", str(demo_result))
        inventory = pd.read_csv(directory / "全部训练记录索引.csv")
        check(len(inventory) == 52 and inventory.complete.sum() == 51, "all_training_inventory",
              {"total": len(inventory), "completed": int(inventory.complete.sum())})
        missing_records = [path for path in inventory.delivered_record if not (directory / path).is_file()]
        check(not missing_records, "all_training_records_delivered", missing_records)
        files = read(directory / "文件校验清单.json")["files"]
        broken = [row["path"] for row in files if not (directory / row["path"]).exists()
                  or sha256(directory / row["path"]) != row["sha256"]]
        check(not broken, "delivery_hash_manifest", {"files": len(files), "mismatches": broken})
    json_dump(directory / "交付校验结果.json", {"passed": True, "checks": checks,
              "note": "Numerical consistency and file checks; scientific target attainment is separately reported in the requirements checklist."})
    print(f"Passed {len(checks)} delivery consistency checks", flush=True)


if __name__ == "__main__":
    verify()
