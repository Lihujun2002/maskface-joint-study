"""Exercise the delivered Gradio app through its public API and save evidence."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from gradio_client import Client, handle_file
from PIL import Image

from maskface.common import json_dump, sha256

from .data import settings


def check_visible_ui(url, inputs, evidence, expected):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        # A fresh headless browser context does not use the person's open tabs/profile.
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
            page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(url + "/") else route.abort())
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            uploads = page.locator('input[type="file"]')
            uploads.nth(0).set_input_files(str(inputs / "reference.jpg"))
            uploads.nth(1).set_input_files(str(inputs / "same_person.jpg"))
            page.wait_for_timeout(1500)
            page.get_by_role("button", name="识别并恢复", exact=True).click()
            page.get_by_text("口罩属性：", exact=False).first.wait_for(state="visible", timeout=60000)
            text = page.locator("body").inner_text()
            if any(f"{item['score']:.4f}" not in text for item in expected.values()):
                raise ValueError("Browser-displayed scores differ from the same API input.")
            page.wait_for_function("Array.from(document.images).every(image => image.complete)", timeout=10000)
            page.screenshot(path=str(evidence / "演示页面实测.png"), full_page=True)
            return {"passed": True, "browser": "Microsoft Edge, isolated headless context",
                    "external_browser_requests_blocked": True,
                    "actions": "Upload two same-person photos and click recognition at default 0% extra occlusion",
                    "screenshot": "演示页面实测.png", "page_title": page.title()}
        finally:
            browser.close()


def run():
    destination = Path(settings()["delivery_directory"])
    code = destination / "代码与演示"
    evidence = destination / "过程与依据/演示实测"
    evidence.mkdir(parents=True, exist_ok=True)
    url = "http://127.0.0.1:7862"
    # Never terminate or replace an existing service on this test port.
    import socket
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 7862)) == 0:
            raise RuntimeError("Test port 7862 is already in use; existing service was left running.")
    env = os.environ.copy()
    env.update(GRADIO_TEMP_DIR=str(code / ".cache/gradio"), PYTHONIOENCODING="utf-8")
    records = []
    with (evidence / "服务运行日志.txt").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-u", "-m", "maskface.joint.demo", "--port", "7862"],
                                   cwd=code, stdout=log, stderr=subprocess.STDOUT, env=env,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            for _ in range(90):
                if process.poll() is not None:
                    raise RuntimeError("Delivered app exited during startup; inspect the saved log.")
                try:
                    with urllib.request.urlopen(url, timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("Delivered app did not become ready.")
            client = Client(url, verbose=False)
            inputs = code / "demo_samples"
            cases = [("same_person", rate, "surgical") for rate in range(0, 81, 10)]
            cases += [("different_person", 0, "surgical"), ("different_person", 50, "cloth"),
                      ("same_person", 30, "N95"), ("same_person", 70, "KN95")]
            for person, rate, style in cases:
                started = time.perf_counter()
                output = client.predict(handle_file(str(inputs / "reference.jpg")),
                                        handle_file(str(inputs / f"{person}.jpg")), rate, style, api_name="/compare")
                if len(output) != 7:
                    raise ValueError("Delivered app did not return all seven outputs.")
                dimensions = []
                for value in output[:5]:
                    path = Path(value if isinstance(value, str) else value["path"])
                    with Image.open(path) as picture:
                        dimensions.append(list(picture.size))
                        if picture.size != (112, 112):
                            raise ValueError("Unexpected output image dimensions.")
                result = output[6]
                for item in result.values():
                    if not np.isfinite([item["score"], item["threshold"]]).all() or not -1.0001 <= item["score"] <= 1.0001:
                        raise ValueError("Nonfinite or invalid verification output.")
                if "口罩属性" not in output[5] or "恢复图" not in output[5]:
                    raise ValueError("Missing interpretation in app output.")
                records.append({"person_case": person, "rate": rate, "style": style, "image_sizes": dimensions,
                                "seconds": time.perf_counter() - started, "results": result, "text": output[5]})
                if person == "same_person" and rate in [0, 50, 80] and style == "surgical":
                    for name, value in zip(["参考", "遮挡输入", "恢复", "预测区域", "注意力"], output[:5]):
                        source = Path(value if isinstance(value, str) else value["path"])
                        shutil.copy2(source, evidence / f"遮挡{rate:02d}_{name}.png")
                print(f"Delivered API: {person}/{rate}%/{style} returned all outputs", flush=True)
            rejected_missing = False
            try:
                client.predict(None, None, 0, "surgical", api_name="/compare")
            except Exception as exc:
                rejected_missing = "请先提供" in str(exc)
            if not rejected_missing:
                raise ValueError("Missing inputs did not produce the expected actionable error.")
            visible_ui = check_visible_ui(url, inputs, evidence, records[0]["results"])
            print("Delivered browser UI: uploads, recognition and result display passed", flush=True)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
    frozen = json.loads((code / "artifacts/joint_completion/frozen.json").read_text("utf-8"))
    json_dump(evidence / "演示API核验.json", {"passed": True, "cases": records, "successful_cases": len(records),
              "missing_input_rejected": rejected_missing, "code_directory": str(code),
              "browser_ui": visible_ui,
              "demo_source_sha256": sha256(code / "maskface/joint/demo.py"),
              "frozen_models": [r for r in frozen["runs"] if r["seed"] == 42 and r["variant"] in ["baseline", "joint"]],
              "scope": "All nine occlusion levels, all four styles, same/different-person inputs; verifies execution, not guaranteed classification success.",
              "test_server_stopped": process.poll() is not None})
    print(f"Delivered demo passed {len(records)} inference cases and missing-input handling", flush=True)


if __name__ == "__main__":
    run()
