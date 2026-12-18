"""Tính góc SNA, SNB, ANB và phân loại nhóm xương.

Góc không phụ thuộc tỉ lệ ảnh, nên không cần biết mm/pixel để phân loại.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

Point = Sequence[float]

# Ngưỡng của bài báo: Class III < 0° ≤ Class I ≤ 4° < Class II
ANB_LOW = 0.0
ANB_HIGH = 4.0
# "Vùng xám" mà bài đề xuất bác sĩ bắt buộc kiểm tra lại
GRAY_ZONE = (2.0, 6.0)


def angle_deg(p: Point, vertex: Point, q: Point) -> float:
    """Góc p-vertex-q (độ, 0–180)."""
    ux, uy = p[0] - vertex[0], p[1] - vertex[1]
    vx, vy = q[0] - vertex[0], q[1] - vertex[1]
    nu, nv = math.hypot(ux, uy), math.hypot(vx, vy)
    if nu == 0 or nv == 0:
        return float("nan")
    c = max(-1.0, min(1.0, (ux * vx + uy * vy) / (nu * nv)))
    return math.degrees(math.acos(c))


def compute_angles(pts: Mapping[str, Point]) -> dict:
    """pts: {"S": (x, y), "N": ..., "A": ..., "B": ...} → {"SNA", "SNB", "ANB"}."""
    sna = angle_deg(pts["S"], pts["N"], pts["A"])
    snb = angle_deg(pts["S"], pts["N"], pts["B"])
    return {"SNA": sna, "SNB": snb, "ANB": sna - snb}


def classify_anb(anb: float, low: float = ANB_LOW, high: float = ANB_HIGH) -> str:
    """Trả về "I", "II" hoặc "III"."""
    if anb != anb:  # NaN
        return "?"
    if anb < low:
        return "III"
    if anb > high:
        return "II"
    return "I"


def in_gray_zone(anb: float, zone: tuple[float, float] = GRAY_ZONE) -> bool:
    return zone[0] <= anb <= zone[1]
