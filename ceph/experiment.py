"""Huấn luyện lưới cấu hình, đánh giá và tổng hợp kết quả (Bước 5–10 của pipeline).

Notebook Colab chỉ gọi các hàm ở đây, nên logic có thể kiểm thử và chạy lại ngoài Colab.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .geometry import classify_anb, compute_angles, in_gray_zone
from .isbi import Record
from .landmarks import ISBI_MM_PER_PX, LANDMARKS
from . import metrics as M

CLASSES = ["III", "I", "II"]  # theo thứ tự ANB tăng dần

# Thiết lập huấn luyện mặc định. Bài báo dùng thiết lập mặc định của Ultralytics với Adam;
# ở đây tắt lật ngang và mosaic vì phim sọ nghiêng luôn quay cùng một hướng và mosaic
# có thể cắt mất điểm mốc. Đổi lại nếu muốn bám sát bài hơn.
DEFAULT_TRAIN_KW = dict(
    optimizer="Adam",
    lr0=0.001,
    fliplr=0.0,
    mosaic=0.0,
    degrees=0.0,
    translate=0.05,
    scale=0.2,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.2,
    patience=50,
)


def run_name(model: str, box: int, imgsz: int, epochs: int) -> str:
    return f"{Path(model).stem}_box{box}_img{imgsz}_ep{epochs}"


def train_one(data_yaml: str | Path, model: str, project: str | Path, name: str, epochs: int,
              imgsz: int, batch: int = 16, seed: int = 0, device=None, **train_kw) -> Path:
    """Huấn luyện một cấu hình. Bỏ qua nếu đã có best.pt (để chạy tiếp sau khi Colab ngắt)."""
    from ultralytics import YOLO

    run_dir = Path(project) / name
    best = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"
    if best.exists() and (run_dir / "DONE").exists():
        print(f"[bỏ qua] {name} đã huấn luyện xong")
        return best
    t0 = time.time()
    if last.exists():
        # Colab bị ngắt giữa chừng: chạy tiếp từ epoch cuối cùng đã lưu
        print(f"[chạy tiếp] {name} từ {last}")
        try:
            YOLO(str(last)).train(resume=True)
        except Exception as e:  # last.pt đã xong hết epoch hoặc hỏng → huấn luyện lại
            print(f"Không chạy tiếp được ({e}); huấn luyện lại từ đầu")
            last.unlink()
            return train_one(data_yaml, model, project, name, epochs, imgsz, batch, seed, device, **train_kw)
    else:
        kw = {**DEFAULT_TRAIN_KW, **train_kw}
        YOLO(model).train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, seed=seed,
                          project=str(project), name=name, exist_ok=True, device=device, **kw)
    (run_dir / "DONE").write_text(f"{time.time() - t0:.0f} s\n")
    return best


def predict_records(weights: str | Path, records: list[Record], imgsz: int, device=None,
                    mm_per_px: float = ISBI_MM_PER_PX, gt: str = "mean") -> pd.DataFrame:
    """Chạy mô hình trên danh sách ảnh → bảng mỗi dòng một ảnh."""
    import cv2

    from .predict import LandmarkDetector

    det = LandmarkDetector(weights, imgsz=imgsz, device=device)
    rows = []
    for r in records:
        img = cv2.imread(str(r.image_path), cv2.IMREAD_COLOR)
        pred = det.predict(img)
        gt_pts = r.points(gt)
        row = {"id": r.id, "split": r.split}
        for k in LANDMARKS:
            row[f"{k}_gt_x"], row[f"{k}_gt_y"] = gt_pts[k]
            p = pred[k]
            if p is None:
                row[f"{k}_x"] = row[f"{k}_y"] = row[f"{k}_conf"] = np.nan
                row[f"{k}_err_mm"] = np.nan
            else:
                row[f"{k}_x"], row[f"{k}_y"], row[f"{k}_conf"] = p["x"], p["y"], p["conf"]
                row[f"{k}_err_mm"] = M.radial_error_mm((p["x"], p["y"]), gt_pts[k], mm_per_px)
        g = compute_angles(gt_pts)
        row.update({"SNA_gt": g["SNA"], "SNB_gt": g["SNB"], "ANB_gt": g["ANB"],
                    "class_gt": classify_anb(g["ANB"])})
        if all(pred[k] is not None for k in LANDMARKS):
            a = compute_angles({k: (pred[k]["x"], pred[k]["y"]) for k in LANDMARKS})
            row.update({"SNA": a["SNA"], "SNB": a["SNB"], "ANB": a["ANB"],
                        "class_pred": classify_anb(a["ANB"])})
        else:
            row.update({"SNA": np.nan, "SNB": np.nan, "ANB": np.nan, "class_pred": "?"})
        rows.append(row)
    return pd.DataFrame(rows)


def error_summary(df: pd.DataFrame) -> dict:
    """MRE / SDR gộp 4 điểm và theo từng điểm."""
    allerr = np.concatenate([df[f"{k}_err_mm"].to_numpy() for k in LANDMARKS])
    out = {"overall": M.mre_sdr(allerr)}
    for k in LANDMARKS:
        out[k] = M.mre_sdr(df[f"{k}_err_mm"].to_numpy())
    return out


def classification_summary(df: pd.DataFrame, p0: float = 0.9, n_boot: int = 10_000,
                           groups_col: str | None = None) -> dict:
    """Độ trùng phân loại AI vs đáp án chuẩn + κ, các khoảng tin cậy, kiểm định nhị thức.

    Ảnh mà AI thiếu điểm được tính là phân loại sai (không bỏ ra ngoài).
    groups_col: tên cột mã bệnh nhân nếu một bệnh nhân xuất hiện nhiều lần
    (ví dụ gộp nhiều mô hình như bài báo) → dùng cluster bootstrap.
    """
    gt = df["class_gt"].to_numpy()
    pr = df["class_pred"].to_numpy()
    agree = (gt == pr)
    n, k = len(agree), int(agree.sum())
    groups = df[groups_col].to_numpy() if groups_col else None
    out = {
        "n": n,
        "agree": k,
        "concordance": k / n if n else float("nan"),
        "kappa": M.cohen_kappa(gt, pr, labels=CLASSES),
        "ci_bootstrap": M.bootstrap_ci(lambda i: agree[i].mean(), n, n_boot=n_boot, groups=groups),
        "ci_kappa_bootstrap": M.bootstrap_ci(lambda i: M.cohen_kappa(gt[i], pr[i], CLASSES), n,
                                             n_boot=min(n_boot, 2000), groups=groups),
        "ci_wilson": M.wilson_ci(k, n),
        "binomial_p_vs_" + f"{int(p0 * 100)}pct": M.binomial_p_greater(k, n, p0),
        "missing_landmarks": int((pr == "?").sum()),
        "confusion_labels": CLASSES,
        "confusion_col_labels": CLASSES + ["?"],
        "confusion": M.confusion(gt, pr, CLASSES, CLASSES + ["?"]).tolist(),
        "per_class": {},
    }
    for c in CLASSES:
        m = gt == c
        kk, nn = int((agree & m).sum()), int(m.sum())
        out["per_class"][c] = {"n": nn, "agree": kk, "recall": kk / nn if nn else float("nan"),
                               "ci_wilson": M.wilson_ci(kk, nn)}
    valid = ~np.isnan(df["ANB"].to_numpy())
    d = (df["ANB"] - df["ANB_gt"]).to_numpy()[valid]
    out["anb_error"] = {"mean_signed": float(d.mean()) if len(d) else float("nan"),
                        "mean_abs": float(np.abs(d).mean()) if len(d) else float("nan")}
    wrong = df[~agree]
    out["errors_in_gray_zone"] = int(sum(in_gray_zone(a) for a in wrong["ANB_gt"]))
    out["errors_total"] = int(len(wrong))
    return out


def inter_observer(records: list[Record], mm_per_px: float = ISBI_MM_PER_PX) -> dict:
    """Mốc so sánh cho AI: bác sĩ senior vs junior (tương ứng σr và Bước 10 của bài)."""
    recs = [r for r in records if r.junior is not None]
    if not recs:
        return {}
    per_lm = {}
    for k in LANDMARKS:
        e = [M.radial_error_mm(r.points("senior")[k], r.points("junior")[k], mm_per_px) for r in recs]
        per_lm[k] = {"mean_mm": float(np.mean(e)), "sd_mm": float(np.std(e, ddof=1))}
    cs = [classify_anb(compute_angles(r.points("senior"))["ANB"]) for r in recs]
    cj = [classify_anb(compute_angles(r.points("junior"))["ANB"]) for r in recs]
    return {"n": len(recs), "radial_mm": per_lm,
            "class_concordance": M.concordance(cs, cj),
            "class_kappa": M.cohen_kappa(cs, cj, CLASSES)}


# ---------------------------------------------------------------- hình vẽ

def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10})
    return plt


def plot_box_effect(table: pd.DataFrame, path: Path):
    """Tương đương Hình 2: MRE và SDR@4mm theo kích thước box (gộp các mô hình)."""
    plt = _plt()
    g = table.groupby("box").agg(MRE=("test_MRE", "mean"), SDR4=("test_SDR@4mm", "mean")).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    labels = [f"{b}×{b}" for b in g["box"]]
    ax[0].bar(labels, g["MRE"], color="#1D7F72")
    ax[0].set_ylabel("MRE (mm)")
    ax[0].set_title("Sai số trung bình (thấp hơn là tốt)")
    for i, v in enumerate(g["MRE"]):
        ax[0].text(i, v, f"{v:.2f}", ha="center", va="bottom")
    ax[1].bar(labels, g["SDR4"], color="#C4561F")
    ax[1].axhline(80, ls="--", c="#14213D", lw=1)
    ax[1].text(-0.4, 82, "mục tiêu 80%", ha="left", fontsize=8)
    ax[1].set_ylabel("SDR@4mm (%)")
    ax[1].set_ylim(0, 105)
    ax[1].set_title("Tỉ lệ trúng trong 4 mm (cao hơn là tốt)")
    for i, v in enumerate(g["SDR4"]):
        ax[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom")
    for a in ax:
        a.set_xlabel("Kích thước box (px)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_per_landmark(err: dict, inter: dict, path: Path, title: str):
    """Tương đương Hình 3: sai số từng điểm của AI so với mức lệch giữa 2 bác sĩ."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(LANDMARKS))
    ai = [err[k]["MRE"] for k in LANDMARKS]
    ax.bar(x - 0.2, ai, 0.4, label="AI (MRE)", color="#14213D")
    if inter:
        hu = [inter["radial_mm"][k]["mean_mm"] for k in LANDMARKS]
        ax.bar(x + 0.2, hu, 0.4, label="Senior vs junior", color="#9DB6D3")
    ax.axhline(2, ls="--", c="#1D7F72", lw=1)
    ax.axhline(4, ls="--", c="#C4561F", lw=1)
    ax.set_xticks(x, LANDMARKS)
    ax.set_ylabel("Sai số (mm)")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_anb_scatter(df: pd.DataFrame, path: Path, title: str):
    """Tương đương Hình 5b: ANB của AI so với đáp án chuẩn."""
    plt = _plt()
    d = df.dropna(subset=["ANB"])
    wrong = d["class_pred"] != d["class_gt"]
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    if d.empty:
        ax.text(0.5, 0.5, "Không có ảnh nào đủ 4 điểm", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        fig.savefig(path)
        plt.close(fig)
        return
    lo = float(min(d["ANB_gt"].min(), d["ANB"].min(), -2)) - 1
    hi = float(max(d["ANB_gt"].max(), d["ANB"].max(), 8)) + 1
    ax.axvspan(2, 6, color="#FBE6D8", zorder=0, label="vùng xám 2–6°")
    ax.plot([lo, hi], [lo, hi], ls="--", c="#8A93A3", lw=1)
    for t in (0, 4):
        ax.axvline(t, c="#14213D", lw=0.6)
        ax.axhline(t, c="#14213D", lw=0.6)
    ax.scatter(d.loc[~wrong, "ANB_gt"], d.loc[~wrong, "ANB"], s=16, c="#1D7F72", label="phân loại đúng")
    ax.scatter(d.loc[wrong, "ANB_gt"], d.loc[wrong, "ANB"], s=30, c="#C4561F", marker="x", label="phân loại sai")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("ANB đáp án chuẩn (°)")
    ax.set_ylabel("ANB của AI (°)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(cls_sum: dict, path: Path, title: str):
    """Tương đương Hình 5a: ma trận nhầm lẫn."""
    plt = _plt()
    cm = np.asarray(cls_sum["confusion"])
    rows = cls_sum["confusion_labels"]
    cols = cls_sum.get("confusion_col_labels", rows)
    if cm[:, len(rows):].sum() == 0:  # không có ảnh thiếu điểm → bỏ cột "?"
        cm, cols = cm[:, : len(rows)], cols[: len(rows)]
    fig, ax = plt.subplots(figsize=(4.2 + 0.8 * (len(cols) - len(rows)), 3.8))
    ax.imshow(cm, cmap="Greens", vmin=0, vmax=max(1, cm.max()))
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#14213D", fontsize=12)
    ax.set_xticks(range(len(cols)), ["Thiếu điểm" if l == "?" else f"Đoán {l}" for l in cols])
    ax.set_yticks(range(len(rows)), [f"Thật {l}" for l in rows])
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def export_model(weights: str | Path, out_dir: str | Path, meta: dict) -> Path:
    """Chép best.pt + model_meta.json để mang về ứng dụng local."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "best.pt"
    shutil.copy2(weights, dst)
    (out_dir / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return dst


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and obj != obj:
        return None
    return obj
