"""Đọc bộ dữ liệu ISBI 2015 (400 phim, 19 điểm, 2 bác sĩ chấm).

Bản phát hành gốc thường có dạng:

    RawImage/TrainingData/001.bmp ... 150.bmp
    RawImage/Test1Data/151.bmp ... 300.bmp
    RawImage/Test2Data/301.bmp ... 400.bmp
    AnnotationsByMD/400_senior/001.txt ...
    AnnotationsByMD/400_junior/001.txt ...

Hàm `load_isbi` không phụ thuộc cứng vào cấu trúc này: nó tìm đệ quy mọi ảnh và
mọi file .txt nằm trong thư mục có chữ "senior" / "junior", rồi ghép theo mã số ảnh.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .landmarks import ISBI_INDEX, ISBI_NUM_LANDMARKS, LANDMARKS

IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass
class Record:
    id: int
    image_path: Path
    senior: np.ndarray  # (19, 2) toạ độ pixel
    junior: np.ndarray | None = None
    split: str = field(default="")

    @property
    def gt19(self) -> np.ndarray:
        """Đáp án chuẩn = trung bình 2 bác sĩ (nếu có đủ)."""
        if self.junior is None:
            return self.senior
        return (self.senior + self.junior) / 2.0

    def points(self, which: str = "mean") -> dict:
        arr = {"mean": self.gt19, "senior": self.senior, "junior": self.junior}[which]
        if arr is None:
            raise ValueError(f"Ảnh {self.id} không có chú thích {which}")
        return {k: (float(arr[i, 0]), float(arr[i, 1])) for k, i in ISBI_INDEX.items()}


def official_split(image_id: int) -> str:
    """Cách chia chính thức: 1–150 train, 151–300 Test1, 301–400 Test2."""
    if image_id <= 150:
        return "train"
    if image_id <= 300:
        return "test1"
    return "test2"


def parse_annotation(path: Path) -> np.ndarray:
    pts = []
    for line in path.read_text(errors="ignore").splitlines():
        nums = re.findall(r"-?\d+(?:\.\d+)?", line)
        if len(nums) >= 2 and ("," in line or len(nums) == 2):
            pts.append((float(nums[0]), float(nums[1])))
        if len(pts) == ISBI_NUM_LANDMARKS:
            break
    if len(pts) < ISBI_NUM_LANDMARKS:
        raise ValueError(f"{path}: chỉ đọc được {len(pts)} điểm, cần {ISBI_NUM_LANDMARKS}")
    return np.asarray(pts, dtype=float)


def _id_of(path: Path) -> int | None:
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else None


def _rar_tools():
    import shutil

    return [t for t in ("unrar", "7z", "bsdtar", "unar") if shutil.which(t)]


def _extract_rar(a: Path, dest: Path):
    """Giải nén .rar bằng công cụ đầu tiên có trên máy (Colab thường có sẵn unrar)."""
    import subprocess

    dest.mkdir(parents=True, exist_ok=True)
    cmds = {
        "unrar": ["unrar", "x", "-o+", "-inul", str(a), str(dest) + "/"],
        "7z": ["7z", "x", "-y", f"-o{dest}", str(a)],
        "bsdtar": ["bsdtar", "-xf", str(a), "-C", str(dest)],
        "unar": ["unar", "-f", "-q", "-o", str(dest), "-D", str(a)],
    }
    tools = _rar_tools()
    if not tools:
        raise RuntimeError(
            f"{a.name} là file .rar nhưng máy chưa có công cụ giải nén RAR. "
            "Trên Colab chạy:  !apt-get -qq install -y unrar   rồi chạy lại ô này."
        )
    last = None
    for t in tools:
        try:
            subprocess.run(cmds[t], check=True, stdout=subprocess.DEVNULL)
            return
        except subprocess.CalledProcessError as e:
            last = e
    raise RuntimeError(f"Không giải nén được {a.name} bằng {', '.join(tools)}: {last}")


def extract_all(archive: str | Path, out_dir: str | Path, max_depth: int = 3,
                skip: tuple = ("evaluation",)) -> Path:
    """Giải nén file .zip / .rar, kể cả các file nén lồng bên trong.

    Bản ISBI trên figshare là một file zip chứa RawImage.rar, AnnotationsByMD.rar và
    EvaluationCode.rar. Hàm giải nén hết, bỏ qua các file có tên bắt đầu bằng một từ trong `skip`
    (mã đánh giá không cần cho notebook).
    """
    import zipfile

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _extract(a: Path, dest: Path):
        print(f"  giải nén {a.name} → {dest}")
        if a.suffix.lower() == ".zip":
            with zipfile.ZipFile(a) as z:
                z.extractall(dest)
        elif a.suffix.lower() == ".rar":
            _extract_rar(a, dest)

    _extract(Path(archive), out_dir)
    done = set()
    for _ in range(max_depth):
        inner = [p for p in out_dir.rglob("*")
                 if p.suffix.lower() in (".zip", ".rar") and p not in done
                 and not any(p.name.lower().startswith(w) for w in skip)]
        if not inner:
            break
        for a in inner:
            _extract(a, a.parent / a.stem)
            done.add(a)
    return out_dir


def print_tree(root: str | Path, depth: int = 3, max_items: int = 6):
    """In cây thư mục rút gọn để kiểm tra dữ liệu đã giải nén ra sao."""
    root = Path(root)

    def walk(d: Path, level: int):
        if level > depth:
            return
        kids = sorted(d.iterdir(), key=lambda p: (p.is_file(), p.name))
        dirs = [k for k in kids if k.is_dir()]
        files = [k for k in kids if k.is_file()]
        for k in dirs:
            print("  " * level + f"{k.name}/")
            walk(k, level + 1)
        if files:
            names = ", ".join(f.name for f in files[:max_items])
            more = f" … (+{len(files) - max_items})" if len(files) > max_items else ""
            print("  " * level + f"[{len(files)} file] {names}{more}")

    print(f"{root}/")
    walk(root, 1)


def load_isbi(root: str | Path, verbose: bool = True) -> list[Record]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Không thấy thư mục dữ liệu: {root}")

    def _skip(p: Path) -> bool:
        parts = [q.lower() for q in p.relative_to(root).parts]
        return (any(q.startswith("evaluation") or q == "__macosx" for q in parts)
                or p.name.startswith("."))

    images: dict[int, Path] = {}
    cands = [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file() and not _skip(p)]
    cands.sort(key=lambda p: ("rawimage" not in str(p).lower(), str(p)))  # ưu tiên thư mục RawImage
    for p in cands:
        i = _id_of(p)
        if i is not None and i not in images:
            images[i] = p

    ann = {"senior": {}, "junior": {}}
    for p in root.rglob("*.txt"):
        if _skip(p):
            continue
        low = str(p.parent).lower()
        who = "senior" if "senior" in low else "junior" if "junior" in low else None
        i = _id_of(p)
        if who and i is not None:
            ann[who][i] = p

    if not images:
        raise FileNotFoundError(f"Không tìm thấy ảnh (.bmp/.png/.jpg) nào trong {root}")
    if not ann["senior"] and not ann["junior"]:
        raise FileNotFoundError(
            f"Không tìm thấy file chú thích .txt trong thư mục tên chứa 'senior'/'junior' ở {root}"
        )

    records = []
    for i in sorted(images):
        s = ann["senior"].get(i)
        j = ann["junior"].get(i)
        if s is None and j is None:
            continue
        senior = parse_annotation(s) if s else parse_annotation(j)
        junior = parse_annotation(j) if (s and j) else None
        records.append(Record(id=i, image_path=images[i], senior=senior, junior=junior,
                              split=official_split(i)))

    if verbose:
        from collections import Counter
        c = Counter(r.split for r in records)
        both = sum(r.junior is not None for r in records)
        print(f"ISBI: {len(records)} ảnh có chú thích "
              f"(train {c['train']}, test1 {c['test1']}, test2 {c['test2']}); "
              f"{both} ảnh có đủ 2 bác sĩ. Điểm dùng: {', '.join(LANDMARKS)}")
    return records
