"""Phát hiện điểm mốc sọ S, N, A, B bằng YOLO và phân loại xương theo góc ANB.

Tái lập (trên dữ liệu công khai ISBI 2015) phương pháp của bài:
Kotula et al., "Automated YOLO-Based Cephalometric Landmark Detection for
ANB-Based Skeletal Classification", J. Clin. Med. 2026.
"""

from .landmarks import LANDMARKS, FULL_NAMES
from .geometry import compute_angles, classify_anb, in_gray_zone

__all__ = ["LANDMARKS", "FULL_NAMES", "compute_angles", "classify_anb", "in_gray_zone"]
__version__ = "0.1.0"
