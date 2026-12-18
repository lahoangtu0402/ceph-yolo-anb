"""Bước 7 và 9 của pipeline: sai số điểm và thống kê độ trùng phân loại."""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

SDR_THRESHOLDS = (2.0, 2.5, 3.0, 4.0)


def radial_error_mm(pred_xy, gt_xy, mm_per_px: float) -> float:
    return math.hypot(pred_xy[0] - gt_xy[0], pred_xy[1] - gt_xy[1]) * mm_per_px


def mre_sdr(errors_mm: Sequence[float], thresholds=SDR_THRESHOLDS) -> dict:
    """errors_mm: sai số (mm); NaN = không phát hiện được (tính là trượt khi đếm SDR)."""
    e = np.asarray(errors_mm, dtype=float)
    found = e[~np.isnan(e)]
    out = {
        "n": int(len(e)),
        "detected": int(len(found)),
        "MRE": float(found.mean()) if len(found) else float("nan"),
        "SD": float(found.std(ddof=1)) if len(found) > 1 else float("nan"),
    }
    for t in thresholds:
        out[f"SDR@{t:g}mm"] = float(np.sum(found <= t) / len(e) * 100) if len(e) else float("nan")
    return out


def concordance(a: Sequence, b: Sequence) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(a == b))


def cohen_kappa(a: Sequence, b: Sequence, labels: Sequence | None = None) -> float:
    """Cohen's κ không trọng số: (pₒ − pₑ) / (1 − pₑ)."""
    a, b = np.asarray(a), np.asarray(b)
    labels = list(labels) if labels is not None else sorted(set(a) | set(b))
    po = np.mean(a == b)
    pe = sum(np.mean(a == l) * np.mean(b == l) for l in labels)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def confusion(a: Sequence, b: Sequence, labels: Sequence, col_labels: Sequence | None = None) -> np.ndarray:
    """Hàng = sự thật (a, theo `labels`), cột = dự đoán (b, theo `col_labels`)."""
    col_labels = list(col_labels) if col_labels is not None else list(labels)
    m = np.zeros((len(labels), len(col_labels)), dtype=int)
    ri = {l: i for i, l in enumerate(labels)}
    ci = {l: i for i, l in enumerate(col_labels)}
    for x, y in zip(a, b):
        if x in ri and y in ci:
            m[ri[x], ci[y]] += 1
    return m


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(stat: Callable[[np.ndarray], float], n_items: int, n_boot: int = 10_000,
                 groups: Sequence | None = None, seed: int = 0, alpha: float = 0.05):
    """Khoảng tin cậy bootstrap percentile.

    stat(idx) nhận mảng chỉ số đã lấy mẫu lại. Nếu có `groups` (ví dụ mã bệnh nhân),
    lấy mẫu lại theo nhóm (cluster bootstrap) để tránh đếm các quan sát không độc lập
    như độc lập.
    """
    rng = np.random.default_rng(seed)
    vals = []
    if groups is None:
        for _ in range(n_boot):
            vals.append(stat(rng.integers(0, n_items, n_items)))
    else:
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        members = {g: np.where(groups == g)[0] for g in uniq}
        for _ in range(n_boot):
            pick = rng.choice(uniq, len(uniq), replace=True)
            vals.append(stat(np.concatenate([members[g] for g in pick])))
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2))))


def binomial_p_greater(k: int, n: int, p0: float = 0.9) -> float:
    """H0: tỉ lệ ≤ p0; H1: tỉ lệ > p0 (kiểm định nhị thức một phía)."""
    from scipy.stats import binomtest

    return float(binomtest(k, n, p0, alternative="greater").pvalue)
