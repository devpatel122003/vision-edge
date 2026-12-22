"""Record a silent screen capture of the Streamlit viewer, showing the Showcase, Inspect and Evaluation tabs.

    python inspect_cpu.py --weights resnet18-f37072fd.pth
    VISIONEDGE_WEIGHTS=resnet18-f37072fd.pth python scripts/record_demo.py

Starts the viewer on a free local port, drives it with Playwright (Chromium)
through the Showcase, Inspect and Evaluation tabs, captures frames with
screenshots while it waits, and assembles them with ffmpeg into
docs/images/demo.mp4 and a smaller docs/images/demo.gif.
Run it from the folder that holds artifacts/ and synthetic/, with the weights
given as a relative path so no local path appears on screen.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_viewer import free_port, wait  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"
SIZE = (1440, 900)
FPS = 8


class Recorder:
    """Screenshots at roughly FPS frames per second while the script waits."""

    def __init__(self, page, folder: Path):
        import time

        self.page, self.folder, self.n, self.t0 = page, folder, 0, time.monotonic()

    def fps(self) -> float:
        """Frames per second actually achieved, so playback runs at real speed."""
        import time

        return self.n / (time.monotonic() - self.t0)

    def hold(self, ms: int) -> None:
        import time

        end = time.monotonic() + ms / 1000
        while True:
            start = time.monotonic()
            self.page.screenshot(path=str(self.folder / f"{self.n:05d}.png"))
            self.n += 1
            if start >= end:
                return
            time.sleep(max(0.0, 1 / FPS - (time.monotonic() - start)))


def drive(page, url: str, rec: Recorder) -> None:
    page.goto(url)
    page.get_by_text("Score", exact=False).first.wait_for(timeout=120_000)
    page.mouse.move(SIZE[0] * 0.6, SIZE[1] * 0.6)  # over the main column, so the wheel scrolls the page
    rec.hold(2500)
    for _ in range(8):  # Showcase: scratch, then the brighter good part
        page.mouse.wheel(0, 220)
        rec.hold(700)
    rec.hold(1500)
    page.mouse.wheel(0, -5000)
    page.get_by_role("tab", name="Inspect").click()
    rec.hold(1500)
    box = page.get_by_label("Test sample")
    box.click()
    page.keyboard.type("scratch/3")
    rec.hold(600)
    page.keyboard.press("Enter")
    rec.hold(3000)
    for _ in range(5):
        page.mouse.wheel(0, 250)
        rec.hold(700)
    rec.hold(1000)
    page.mouse.wheel(0, -5000)
    page.get_by_role("tab", name="Evaluation").click()
    rec.hold(1000)
    page.get_by_role("button", name="Run evaluation").click()
    page.get_by_text("false", exact=False).first.wait_for(timeout=180_000)
    rec.hold(2500)
    for _ in range(10):
        page.mouse.wheel(0, 300)
        rec.hold(700)
    rec.hold(2000)


def main() -> int:
    from playwright.sync_api import sync_playwright

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("ffmpeg not found on PATH", file=sys.stderr)
        return 2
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
            "--client.toolbarMode",
            "viewer",
        ],
        cwd=os.getcwd(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        wait(url + "/_stcore/health")
        OUT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
            exe = os.environ.get("CHROMIUM_EXECUTABLE")
            browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
            page = browser.new_page(viewport={"width": SIZE[0], "height": SIZE[1]}, reduced_motion="reduce")
            rec = Recorder(page, Path(tmp))
            drive(page, url, rec)
            browser.close()
            mp4, gif = OUT / "demo.mp4", OUT / "demo.gif"
            frames = ["-framerate", f"{rec.fps():.3f}", "-i", str(Path(tmp) / "%05d.png")]
            enc = ["-c:v", "libx264", "-crf", "28", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", *frames, *enc, str(mp4)], check=True)
            palette = "fps=6,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse"
            subprocess.run(
                [ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4), "-vf", palette, "-loop", "0", str(gif)], check=True
            )
    finally:
        proc.terminate()
        proc.wait(timeout=20)
    for f in (mp4, gif):
        print(f"wrote {f.relative_to(ROOT)} ({f.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
