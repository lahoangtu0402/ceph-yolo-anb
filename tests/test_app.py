"""Kiểm thử nhanh các endpoint FastAPI và nạp model demo."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.server import MODEL_PATH, app

client = TestClient(app)


def _encode_png(width: int = 480, height: int = 600) -> bytes:
    img = np.full((height, width), 60, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_index_page():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Ceph YOLO" in resp.text


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert set(data["landmarks"].keys()) == {"S", "N", "A", "B"}
    if MODEL_PATH.exists():
        assert data["model_exists"] is True
        assert data["model_loaded"] is True
        assert isinstance(data["imgsz"], int)


def test_preview_endpoint():
    resp = client.post(
        "/api/preview",
        files={"file": ("sample.png", _encode_png(120, 100), "image/png")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/jpeg"
    assert len(resp.content) > 0


def test_predict_rejects_invalid_bytes():
    resp = client.post(
        "/api/predict",
        files={"file": ("bad.png", b"not-an-image", "image/png")},
    )
    assert resp.status_code == 400


def test_predict_on_synthetic_image():
    if not MODEL_PATH.exists():
        import pytest

        pytest.skip("Chưa có models/best.pt để chạy kiểm thử inference")

    resp = client.post(
        "/api/predict",
        files={"file": ("synthetic.png", _encode_png(480, 600), "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert set(data["points"].keys()) == {"S", "N", "A", "B"}
    assert "warnings" in data and isinstance(data["warnings"], list)
    assert data["elapsed_ms"] >= 0
    assert data["model"]["path"] == MODEL_PATH.name


def test_build_pages_bundle():
    import json
    import tempfile
    from pathlib import Path

    from tools.build_pages import build_site

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        dummy_onnx = tmp_dir / "dummy.onnx"
        dummy_onnx.write_bytes(b"onnx-placeholder")
        out_dir = tmp_dir / "_site"

        build_site(
            weights=MODEL_PATH,
            meta_path=MODEL_PATH.with_name("model_meta.json"),
            out_dir=out_dir,
            onnx_src=dummy_onnx,
        )

        html = (out_dir / "index.html").read_text(encoding="utf-8")
        assert '"/static/' not in html
        assert "./style.css" in html
        assert "./config.js" in html
        assert "./app.js" in html
        assert (out_dir / ".nojekyll").exists()
        assert (out_dir / "model" / "best.onnx").read_bytes() == b"onnx-placeholder"

        cfg_text = (out_dir / "config.js").read_text(encoding="utf-8")
        assert cfg_text.startswith("window.CEPH_CONFIG = ")
        cfg = json.loads(cfg_text.removeprefix("window.CEPH_CONFIG = ").rstrip(";\n"))
        assert cfg["mode"] == "onnx"
        assert cfg["modelUrl"] == "./model/best.onnx"
        assert cfg["metaUrl"] == "./model/model_meta.json"
