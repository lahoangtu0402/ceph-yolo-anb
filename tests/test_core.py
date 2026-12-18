"""Kiểm thử nhanh phần lõi (không cần GPU, không cần model):  python -m pytest tests -q"""

import math

import numpy as np

from ceph.convert import yolo_label_lines
from ceph.geometry import angle_deg, classify_anb, compute_angles, in_gray_zone
from ceph.metrics import cohen_kappa, confusion, mre_sdr, wilson_ci


def test_angle_right_angle():
    assert math.isclose(angle_deg((1, 0), (0, 0), (0, 1)), 90.0)


def test_anb_example_from_slides():
    # N ở gốc toạ độ; ví dụ tính tay trong slide "Vì sao lệch 3 mm mà góc vẫn đúng?"
    S = (-60.0, 0.0)  # S nằm phía sau N, cùng độ cao
    pts = {"S": S, "N": (0.0, 0.0), "A": (2.0, 50.0), "B": (-2.0, 90.0)}
    anb = compute_angles(pts)["ANB"]
    assert math.isclose(anb, 3.56, abs_tol=0.01)
    assert classify_anb(anb) == "I"


def test_classify_thresholds():
    assert classify_anb(-0.1) == "III"
    assert classify_anb(0.0) == "I"
    assert classify_anb(4.0) == "I"
    assert classify_anb(4.54) == "II"
    assert in_gray_zone(4.54) and not in_gray_zone(6.5)


def test_mre_sdr_counts_missing_as_miss():
    r = mre_sdr([1.0, 3.0, 5.0, float("nan")])
    assert r["detected"] == 3 and math.isclose(r["MRE"], 3.0)
    assert r["SDR@2mm"] == 25.0 and r["SDR@4mm"] == 50.0


def test_kappa_and_wilson():
    a = ["I"] * 5 + ["II"] * 5
    assert math.isclose(cohen_kappa(a, a), 1.0)
    b = ["I"] * 4 + ["II"] * 6
    assert math.isclose(cohen_kappa(a, b), 0.8)
    lo, hi = wilson_ci(126, 130)
    assert 0.92 < lo < 0.93 and 0.98 < hi < 0.99  # khớp Wilson CI 92,3–98,7% của bài


def test_confusion_and_labels():
    m = confusion(["I", "II", "III"], ["I", "I", "?"], ["III", "I", "II"], ["III", "I", "II", "?"])
    assert m.tolist() == [[0, 0, 0, 1], [0, 1, 0, 0], [0, 1, 0, 0]]
    lines = yolo_label_lines({"S": (100, 100), "N": (200, 100), "A": (210, 300), "B": (190, 400)}, 1000, 1000, 40)
    assert lines[0] == "0 0.100000 0.100000 0.040000 0.040000"
    assert np.isclose(float(lines[3].split()[2]), 0.4)
