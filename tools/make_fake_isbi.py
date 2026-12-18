"""Tạo một bộ "ISBI giả" nhỏ để chạy thử toàn bộ pipeline khi chưa tải dữ liệu thật.

Ảnh giả có hình khối đơn giản tại vị trí 4 điểm mốc, nên YOLO học được rất nhanh.
Kết quả trên dữ liệu giả KHÔNG có ý nghĩa khoa học; chỉ để kiểm tra code chạy thông.

    python tools/make_fake_isbi.py --out fake_isbi --n-train 16 --n-test 6 --size 480 600
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def draw_marker(img, kind, x, y, r):
    x, y = int(x), int(y)
    if kind == 0:  # S: vòng tròn
        cv2.circle(img, (x, y), r, 230, 3)
    elif kind == 1:  # N: hình vuông
        cv2.rectangle(img, (x - r, y - r), (x + r, y + r), 230, 3)
    elif kind == 4:  # A: tam giác
        pts = np.array([[x, y - r], [x - r, y + r], [x + r, y + r]], np.int32)
        cv2.polylines(img, [pts], True, 230, 3)
    elif kind == 5:  # B: dấu cộng
        cv2.line(img, (x - r, y), (x + r, y), 230, 3)
        cv2.line(img, (x, y - r), (x, y + r), 230, 3)


def make(out: Path, n_train: int, n_test: int, w: int, h: int, seed: int):
    rng = np.random.default_rng(seed)
    ids = list(range(1, n_train + 1)) + list(range(151, 151 + n_test)) + list(range(301, 301 + n_test))
    for sub in ("RawImage/TrainingData", "AnnotationsByMD/400_senior", "AnnotationsByMD/400_junior"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    s = w / 1935
    for i in ids:
        img = rng.normal(60, 12, (h, w)).clip(0, 255).astype(np.uint8)
        # vị trí gần giống phim thật (mặt quay sang phải), có dao động
        base = {0: (700, 800), 1: (1350, 700), 4: (1420, 1250), 5: (rng.uniform(1380, 1720), 1650)}
        pts = np.zeros((19, 2))
        for k in range(19):
            if k in base:
                bx, by = base[k]
                pts[k] = (bx * w / 1935 + rng.normal(0, 25 * s), by * h / 2400 + rng.normal(0, 25 * s))
            else:
                pts[k] = (rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h)
        for k in base:
            draw_marker(img, k, *pts[k], r=max(6, int(14 * s * 3)))
        cv2.imwrite(str(out / "RawImage/TrainingData" / f"{i:03d}.bmp"), img)
        junior = pts + rng.normal(0, 3 * s * 3, pts.shape)
        for who, arr in (("senior", pts), ("junior", junior)):
            lines = [f"{int(round(x))},{int(round(y))}" for x, y in arr]
            (out / f"AnnotationsByMD/400_{who}" / f"{i:03d}.txt").write_text("\n".join(lines) + "\n")
    print(f"Đã tạo {len(ids)} ảnh giả {w}×{h} tại {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fake_isbi")
    ap.add_argument("--n-train", type=int, default=16)
    ap.add_argument("--n-test", type=int, default=6)
    ap.add_argument("--size", type=int, nargs=2, default=(480, 600), metavar=("W", "H"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make(Path(a.out), a.n_train, a.n_test, a.size[0], a.size[1], a.seed)
