"""Ứng dụng local: tải ảnh phim sọ nghiêng lên → nhận diện S, N, A, B → tính ANB, phân loại.

Chạy:
    uvicorn app.server:app --reload
rồi mở http://localhost:8000

Biến môi trường:
    CEPH_MODEL   đường dẫn model (mặc định models/best.pt)
    CEPH_DEVICE  "cpu" (mặc định), "mps" (GPU Apple Silicon) hoặc "0" (GPU NVIDIA)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ceph.landmarks import FULL_NAMES, LANDMARKS  # noqa: E402
from ceph.predict import LandmarkDetector, analyse  # noqa: E402

MODEL_PATH = Path(os.environ.get("CEPH_MODEL", ROOT / "models" / "best.pt"))
DEVICE = os.environ.get("CEPH_DEVICE", "cpu")
LOW_CONF = 0.25
MAX_BYTES = 40 * 1024 * 1024
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Ceph YOLO · S N A B · ANB")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_detector: LandmarkDetector | None = None
_load_error: str | None = None


def get_detector() -> LandmarkDetector:
    global _detector, _load_error
    if _detector is None:
        if not MODEL_PATH.exists():
            _load_error = (f"Chưa có model tại {MODEL_PATH}. Hãy chạy notebook Colab, tải best.pt và "
                           f"model_meta.json về thư mục models/.")
            raise HTTPException(503, _load_error)
        try:
            _detector = LandmarkDetector(MODEL_PATH, device=DEVICE)
            _load_error = None
        except Exception as e:  # model hỏng hoặc sai phiên bản
            _load_error = f"Không nạp được model: {e}"
            raise HTTPException(503, _load_error)
    return _detector


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    info = {"model_path": str(MODEL_PATH), "model_exists": MODEL_PATH.exists(), "device": DEVICE,
            "landmarks": {k: FULL_NAMES[k] for k in LANDMARKS}}
    try:
        det = get_detector()
        info.update(model_loaded=True, meta=det.meta, imgsz=det.imgsz)
    except HTTPException as e:
        info.update(model_loaded=False, error=e.detail)
    return info


def _looks_like_xray(img: np.ndarray) -> bool:
    """Phim X-quang gần như không có màu: độ bão hoà trung bình thấp."""
    small = cv2.resize(img, (256, 256))
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1]
    return float(sat.mean()) < 25


@app.post("/api/preview")
async def preview(file: UploadFile = File(...)):
    """Đổi ảnh sang JPEG cùng kích thước, cho các định dạng trình duyệt không tự hiển thị (TIFF...)."""
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Không đọc được ảnh")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(buf.tobytes(), media_type="image/jpeg")


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Ảnh quá lớn (tối đa 40 MB)")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Không đọc được ảnh. Hỗ trợ JPG, PNG, BMP, TIFF.")
    h, w = img.shape[:2]

    det = get_detector()
    t0 = time.perf_counter()
    points = det.predict(img)
    elapsed = (time.perf_counter() - t0) * 1000
    result = analyse(points)

    warnings = []
    if not _looks_like_xray(img):
        warnings.append("Ảnh có màu, có vẻ không phải phim X-quang: kết quả có thể vô nghĩa.")
    missing = [k for k in LANDMARKS if points[k] is None]
    if missing:
        warnings.append(f"Không tìm thấy điểm: {', '.join(missing)}. Không tính được góc.")
    low = [k for k in LANDMARKS if points[k] is not None and points[k]["conf"] < LOW_CONF]
    if low:
        warnings.append(f"Độ tự tin thấp ở điểm {', '.join(low)}: nên kiểm tra và kéo chỉnh tay.")
    if result["gray_zone"]:
        warnings.append("ANB nằm trong vùng xám 2–6°: bác sĩ nên kiểm tra lại phân loại.")

    return {
        "filename": file.filename,
        "width": w,
        "height": h,
        "points": points,
        **result,
        "warnings": warnings,
        "elapsed_ms": round(elapsed, 1),
        "model": {"path": MODEL_PATH.name, "imgsz": det.imgsz, "meta": det.meta},
    }
