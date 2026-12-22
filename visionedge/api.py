"""Local FastAPI service over the shared inference path.

    python -m visionedge serve --bundle artifacts/pixel.npz [--weights ...]

Endpoints
- GET  /health     liveness plus the loaded model version
- POST /v1/score   multipart ``files`` (1..MAX_FILES PNG/JPEG), optional ``heatmap=true``

Limits: request body size (checked from Content-Length and while reading),
file count, bytes per file, image side lengths and pixel count, and a
concurrency cap that returns 503 when all inference slots are busy. Uploads
are kept in memory (the multipart spool limit is raised above the per-file
limit) and are never written to disk by this code.
"""

import base64
import threading
from pathlib import Path

import cv2
import numpy as np

from . import imageio
from .inference import Engine

MAX_FILES = 8
MAX_FILE_BYTES = 5_000_000
MAX_BODY_BYTES = MAX_FILES * MAX_FILE_BYTES + 100_000
API_LIMITS = imageio.Limits(max_bytes=MAX_FILE_BYTES, max_pixels=4_000_000, min_side=16, max_side=4096)


def create_app(engine: Engine, max_concurrent: int = 2):
    from fastapi import FastAPI, File, HTTPException, Request, UploadFile
    from fastapi.responses import JSONResponse

    from starlette.formparsers import MultiPartParser

    # Keep each upload in memory (Starlette would otherwise spool parts over 1 MB to a temp file).
    MultiPartParser.spool_max_size = MAX_FILE_BYTES + 1
    engine.limits = API_LIMITS
    slots = threading.BoundedSemaphore(max_concurrent)
    app = FastAPI(title="VisionEdge", version=engine.version["model_version"])

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        size = request.headers.get("content-length")
        if request.method == "POST" and size is None:
            return JSONResponse({"detail": "Content-Length required"}, status_code=411)
        if size is not None and (not size.isdigit() or int(size) > MAX_BODY_BYTES):
            return JSONResponse({"detail": f"request body over {MAX_BODY_BYTES} bytes"}, status_code=413)
        return await call_next(request)

    @app.get("/health")
    def health():
        return {"status": "ok", **engine.version}

    @app.post("/v1/score")
    def score(files: list[UploadFile] = File(...), heatmap: bool = False):
        if not 1 <= len(files) <= MAX_FILES:
            raise HTTPException(422, f"send between 1 and {MAX_FILES} files")
        blobs = []
        for f in files:
            blob = f.file.read(MAX_FILE_BYTES + 1)
            if len(blob) > MAX_FILE_BYTES:
                raise HTTPException(413, f"{f.filename}: over {MAX_FILE_BYTES} bytes")
            try:
                imageio.probe(blob, API_LIMITS)
            except imageio.ImageError as exc:
                raise HTTPException(422, f"{f.filename}: {exc}") from exc
            blobs.append(blob)
        if not slots.acquire(blocking=False):
            raise HTTPException(503, "all inference slots busy; retry shortly")
        try:
            r = engine.run_bytes(blobs)
        finally:
            slots.release()
        out = {"model": engine.version, "timings_ms": r.timings,
               "results": r.rows([f.filename for f in files])}
        if heatmap:
            vmax = max(float(r.maps.max()), engine.threshold, 1e-8)
            for row, m in zip(out["results"], r.maps):
                png = cv2.imencode(".png", np.clip(m / vmax * 255, 0, 255).astype(np.uint8))[1]
                row["heatmap_png_base64"] = base64.b64encode(png.tobytes()).decode()
                row["heatmap_scale_max"] = vmax
        return out

    return app


def serve(bundle: Path, weights: str | None, host: str, port: int) -> None:
    import uvicorn

    uvicorn.run(create_app(Engine(bundle, weights=weights)), host=host, port=port,
                limit_concurrency=16, timeout_keep_alive=5)
