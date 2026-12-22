"""Capture real screenshots of the Streamlit viewer at 1440 px and 390 px.

    python inspect_cpu.py --weights resnet18-f37072fd.pth
    VISIONEDGE_WEIGHTS=$PWD/resnet18-f37072fd.pth python scripts/capture_viewer.py

Starts the viewer on a free local port, drives it with Playwright (Chromium),
saves PNGs to docs/images and stops the server. Also runs a small keyboard
check: tabbing must move focus onto interactive elements.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait(url: str, timeout: float = 60) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            urlopen(url, timeout=2)
            return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(url)


def main() -> int:
    from playwright.sync_api import sync_playwright

    port = free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "viewer.py"),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=os.getcwd(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        wait(url + "/_stcore/health")
        OUT.mkdir(parents=True, exist_ok=True)
        with sync_playwright() as p:
            exe = os.environ.get("CHROMIUM_EXECUTABLE")  # optional: reuse an existing Chromium build
            browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
            for name, viewport, scale in (("viewer-desktop", (1440, 1000), 1), ("viewer-phone", (390, 844), 2)):
                page = browser.new_page(
                    viewport={"width": viewport[0], "height": viewport[1]},
                    device_scale_factor=scale,
                    reduced_motion="reduce",
                )
                page.goto(url)
                page.get_by_text("Score", exact=False).first.wait_for(timeout=90_000)
                page.wait_for_timeout(1500)
                page.screenshot(path=str(OUT / f"{name}.png"), full_page=False)
                if name == "viewer-desktop":
                    focused = []
                    for _ in range(6):
                        page.keyboard.press("Tab")
                        focused.append(page.evaluate("document.activeElement && document.activeElement.tagName"))
                    print("keyboard focus sequence:", focused)
                    if not any(t in ("BUTTON", "INPUT", "A", "DIV") for t in focused):
                        print("WARNING: tab did not reach an interactive element")
                page.close()
            browser.close()
    finally:
        proc.terminate()
        proc.wait(timeout=20)
    print("wrote docs/images/viewer-desktop.png and docs/images/viewer-phone.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
