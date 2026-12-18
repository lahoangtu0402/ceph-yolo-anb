"""Bước 6 của pipeline: chạy YOLO, lấy tâm hộp tự tin nhất của mỗi lớp làm điểm mốc.

Dùng chung cho notebook (đánh giá) và ứng dụng local.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .geometry import classify_anb, compute_angles, in_gray_zone
from .landmarks import LANDMARKS


def pick_device(device: str | None = None) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
    except Exception:
        pass
    return "cpu"


class LandmarkDetector:
    def __init__(self, weights: str | Path, imgsz: int | None = None, conf: float = 0.01,
                 device: str | None = None):
        from ultralytics import YOLO

        self.weights = Path(weights)
        self.model = YOLO(str(self.weights))
        self.meta = {}
        meta_path = self.weights.with_name("model_meta.json")
        if meta_path.exists():
            self.meta = json.loads(meta_path.read_text())
        self.imgsz = imgsz or self.meta.get("imgsz", 1024)
        self.conf = conf
        self.device = pick_device(device)

    def predict(self, image) -> dict:
        """image: đường dẫn hoặc mảng numpy (BGR hoặc ảnh xám).

        Trả về {"S": {"x", "y", "conf"} hoặc None, ...}
        """
        if isinstance(image, np.ndarray) and image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        res = self.model.predict(image, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                 verbose=False, max_det=100)[0]
        out = {name: None for name in LANDMARKS}
        if res.boxes is None or len(res.boxes) == 0:
            return out
        xywh = res.boxes.xywh.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        conf = res.boxes.conf.cpu().numpy()
        for c, name in enumerate(LANDMARKS):
            idx = np.where(cls == c)[0]
            if len(idx):
                j = idx[np.argmax(conf[idx])]
                out[name] = {"x": float(xywh[j, 0]), "y": float(xywh[j, 1]), "conf": float(conf[j])}
        return out


def analyse(points: dict) -> dict:
    """Từ 4 điểm → góc, nhóm xương, cờ vùng xám. Thiếu điểm thì trả về None."""
    if any(points.get(k) is None for k in LANDMARKS):
        return {"angles": None, "skeletal_class": None, "gray_zone": None}
    xy = {k: (points[k]["x"], points[k]["y"]) for k in LANDMARKS}
    ang = compute_angles(xy)
    return {
        "angles": ang,
        "skeletal_class": classify_anb(ang["ANB"]),
        "gray_zone": in_gray_zone(ang["ANB"]),
    }
