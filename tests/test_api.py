import base64

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from visionedge import api, data, pipeline  # noqa: E402
from visionedge.inference import Engine  # noqa: E402


@pytest.fixture(scope="module")
def client(v2_small, tmp_path_factory):
    ds = data.load_folder(v2_small, n_val=6)
    det, cal = pipeline.fit(ds, "pixel")
    path = tmp_path_factory.mktemp("api") / "pixel.npz"
    pipeline.save(path, det, cal, ds)
    return TestClient(api.create_app(Engine(path), max_concurrent=1)), v2_small


def png(shape=(64, 64, 3)):
    return cv2.imencode(".png", np.full(shape, 120, np.uint8))[1].tobytes()


def test_health_reports_model_version(client):
    c, _ = client
    r = c.get("/health").json()
    assert r["status"] == "ok" and r["model_version"].startswith("pixel@") and r["bundle_sha256"]


def test_score_files(client):
    c, root = client
    files = [
        ("files", (p.name, p.read_bytes(), "image/png")) for p in sorted((root / "test/scratch").glob("*.png"))[:2]
    ]
    r = c.post("/v1/score?heatmap=true", files=files)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["results"]) == 2 and body["model"]["kind"] == "pixel"
    heat = base64.b64decode(body["results"][0]["heatmap_png_base64"])
    assert cv2.imdecode(np.frombuffer(heat, np.uint8), 0).shape == (128, 128)
    assert set(body["timings_ms"]) >= {"decode", "transform", "search", "post"}


@pytest.mark.parametrize(
    "payload,status,needle",
    [
        (b"not an image", 422, "readable"),
        (png((8, 8, 3)), 422, "each side"),
    ],
)
def test_rejects_bad_images(client, payload, status, needle):
    c, _ = client
    r = c.post("/v1/score", files=[("files", ("x.png", payload, "image/png"))])
    assert r.status_code == status and needle in r.text


def test_rejects_too_many_files(client):
    c, _ = client
    r = c.post("/v1/score", files=[("files", (f"{i}.png", png(), "image/png")) for i in range(api.MAX_FILES + 1)])
    assert r.status_code == 422


def test_rejects_oversized_file(client):
    c, _ = client
    big = b"\x89PNG" + b"0" * (api.MAX_FILE_BYTES + 10)
    r = c.post("/v1/score", files=[("files", ("big.png", big, "image/png"))])
    assert r.status_code == 413


def test_rejects_oversized_body(client):
    c, _ = client
    r = c.post(
        "/v1/score",
        content=b"x",
        headers={"content-length": str(api.MAX_BODY_BYTES + 1), "content-type": "multipart/form-data; boundary=x"},
    )
    assert r.status_code == 413


def test_busy_returns_503(client):
    c, _ = client
    app = c.app
    # take the only slot, then call: the endpoint must refuse instead of queueing unboundedly
    for route in app.routes:
        if getattr(route, "path", "") == "/v1/score":
            sem = [cell.cell_contents for cell in route.endpoint.__closure__ if hasattr(cell.cell_contents, "acquire")][
                0
            ]
    sem.acquire()
    try:
        r = c.post("/v1/score", files=[("files", ("a.png", png(), "image/png"))])
        assert r.status_code == 503
    finally:
        sem.release()
