"""Bước 3–4 của pipeline: chia dữ liệu, biến điểm thành hộp, augmentation.

Mỗi điểm mốc → một bounding box vuông cạnh `box_px` có tâm tại điểm đó.
Augmentation (nhiễu Gaussian, làm mờ Gaussian, hoặc cả hai) chỉ áp dụng cho tập train
và được tạo SAU khi đã chia, nên không có rò rỉ dữ liệu.
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from .isbi import Record
from .landmarks import LANDMARKS

DEFAULT_SPLITS = {"train": "train", "val": "test1", "test": "test2"}


def yolo_label_lines(points: dict, w: int, h: int, box_px: float) -> list[str]:
    lines = []
    for cls, name in enumerate(LANDMARKS):
        x, y = points[name]
        # cắt hộp nếu chạm mép ảnh, giữ tâm càng gần điểm càng tốt
        x0, x1 = max(0.0, x - box_px / 2), min(float(w), x + box_px / 2)
        y0, y1 = max(0.0, y - box_px / 2), min(float(h), y + box_px / 2)
        cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        lines.append(f"{cls} {cx / w:.6f} {cy / h:.6f} {bw / w:.6f} {bh / h:.6f}")
    return lines


def augment(img: np.ndarray, rng: random.Random) -> tuple[np.ndarray, str]:
    mode = rng.choice(["noise", "blur", "both"])
    out = img
    if mode in ("blur", "both"):
        sigma = rng.uniform(0.8, 2.5)
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    if mode in ("noise", "both"):
        sigma = rng.uniform(4.0, 15.0)
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, sigma, out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out, mode


def build_yolo_dataset(
    records: list[Record],
    out_dir: str | Path,
    box_px: float,
    aug_copies: int = 0,
    splits: dict = DEFAULT_SPLITS,
    gt: str = "mean",
    seed: int = 0,
    overwrite: bool = False,
) -> Path:
    """Tạo thư mục YOLO (images/, labels/, data.yaml). Trả về đường dẫn data.yaml."""
    out_dir = Path(out_dir)
    data_yaml = out_dir / "data.yaml"
    if data_yaml.exists() and not overwrite:
        print(f"Dùng lại dataset đã có: {out_dir}")
        return data_yaml
    if out_dir.exists():
        shutil.rmtree(out_dir)

    rng = random.Random(seed)
    counts = {}
    for yolo_split, src_split in splits.items():
        img_dir = out_dir / "images" / yolo_split
        lab_dir = out_dir / "labels" / yolo_split
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        for r in (r for r in records if r.split == src_split):
            img = cv2.imread(str(r.image_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise IOError(f"Không đọc được ảnh {r.image_path}")
            h, w = img.shape[:2]
            lines = yolo_label_lines(r.points(gt), w, h, box_px)
            stem = f"{r.id:03d}"
            cv2.imwrite(str(img_dir / f"{stem}.png"), img)
            (lab_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
            n += 1
            if yolo_split == "train":
                for k in range(aug_copies):
                    aimg, mode = augment(img, rng)
                    cv2.imwrite(str(img_dir / f"{stem}_aug{k}_{mode}.png"), aimg)
                    (lab_dir / f"{stem}_aug{k}_{mode}.txt").write_text("\n".join(lines) + "\n")
                    n += 1
        counts[yolo_split] = n

    cfg = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: n for i, n in enumerate(LANDMARKS)},
    }
    data_yaml.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    print(f"Dataset box {box_px:g}px → {out_dir}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return data_yaml
