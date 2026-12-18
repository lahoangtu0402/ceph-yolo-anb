"""Bốn điểm mốc dùng để tính góc ANB và vị trí của chúng trong bộ ISBI 2015."""

# Thứ tự này cũng là class id của YOLO: S=0, N=1, A=2, B=3
LANDMARKS = ["S", "N", "A", "B"]

FULL_NAMES = {
    "S": "Sella (tâm hố yên)",
    "N": "Nasion (nối xương trán – mũi)",
    "A": "A-point / Subspinale (lõm sâu nhất hàm trên)",
    "B": "B-point / Supramentale (lõm sâu nhất hàm dưới)",
}

# Bộ ISBI 2015 có 19 điểm, mỗi file chú thích có 19 dòng "x,y" theo thứ tự:
# L1 Sella, L2 Nasion, L3 Orbitale, L4 Porion, L5 Subspinale (A), L6 Supramentale (B), ...
# Chỉ số dưới đây đếm từ 0.
ISBI_INDEX = {"S": 0, "N": 1, "A": 4, "B": 5}

ISBI_NUM_LANDMARKS = 19
ISBI_MM_PER_PX = 0.1  # mỗi pixel khoảng 0,1 mm
