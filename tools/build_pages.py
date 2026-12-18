"""Đóng gói phiên bản web tĩnh cho GitHub Pages (export best.pt → ONNX).

Ví dụ:
    python tools/build_pages.py --out _site
    python tools/build_pages.py --out _site --ort-dir /tmp/ort-dist
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist"


def export_to_onnx(weights: Path, dest_onnx: Path, imgsz: int, opset: int, verify: bool) -> None:
    """Export trọng số YOLO (.pt) sang ONNX và đối chiếu đầu ra với PyTorch."""
    import numpy as np
    import torch
    from ultralytics import YOLO

    dest_onnx.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_pt = Path(tmp) / weights.name
        shutil.copy2(weights, tmp_pt)
        yolo = YOLO(str(tmp_pt))
        exported = Path(yolo.export(format="onnx", imgsz=imgsz, opset=opset, simplify=False))
        shutil.copy2(exported, dest_onnx)

    if verify:
        import onnxruntime as ort

        yolo = YOLO(str(weights))
        yolo.model.eval()
        sample = np.random.default_rng(0).random((1, 3, imgsz, imgsz), dtype=np.float32)
        with torch.no_grad():
            pt_out = yolo.model(torch.from_numpy(sample))[0].cpu().numpy()

        sess = ort.InferenceSession(str(dest_onnx), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        ort_out = sess.run(None, {in_name: sample})[0]

        if pt_out.shape != ort_out.shape:
            raise AssertionError(f"Lệch shape PyTorch {pt_out.shape} vs ONNX {ort_out.shape}")
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        print(f"ONNX verified: shape={ort_out.shape}, max_abs_diff={max_diff:.6e}")
        if not np.allclose(pt_out, ort_out, rtol=1e-3, atol=1e-3):
            raise AssertionError(f"Đầu ra ONNX lệch quá ngưỡng cho phép (max_diff={max_diff})")


def copy_ort_assets(ort_dir: Path, dest_dir: Path) -> None:
    """Chép các file runtime của onnxruntime-web để self-host trên GitHub Pages."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for pattern in ("ort*.js", "ort*.mjs", "ort*.wasm"):
        for src in ort_dir.glob(pattern):
            if src.is_file():
                shutil.copy2(src, dest_dir / src.name)
                copied += 1
    if not (dest_dir / "ort.min.js").exists():
        raise FileNotFoundError(f"Không thấy ort.min.js trong {ort_dir}")
    print(f"Đã chép {copied} file onnxruntime-web vào {dest_dir}")


def build_site(
    weights: Path,
    meta_path: Path,
    out_dir: Path,
    ort_dir: Path | None = None,
    imgsz: int | None = None,
    opset: int = 17,
    verify: bool = True,
    onnx_src: Path | None = None,
) -> None:
    """Tạo thư mục web tĩnh hoàn chỉnh cho GitHub Pages."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta: dict = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    target_imgsz = imgsz or int(meta.get("imgsz", 1024))

    model_dir = out_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    dest_onnx = model_dir / "best.onnx"
    if onnx_src is not None:
        shutil.copy2(onnx_src, dest_onnx)
    else:
        export_to_onnx(weights, dest_onnx, imgsz=target_imgsz, opset=opset, verify=verify)

    if not meta:
        meta = {"imgsz": target_imgsz, "landmarks": ["S", "N", "A", "B"]}
    (model_dir / "model_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    static_dir = ROOT / "app" / "static"
    for name in ("style.css", "app.js"):
        shutil.copy2(static_dir / name, out_dir / name)

    html = (static_dir / "index.html").read_text(encoding="utf-8")
    html = html.replace('"/static/', '"./')
    html = html.replace(
        '<script src="./app.js"></script>',
        '<script src="./config.js"></script>\n<script src="./app.js"></script>',
    )
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    if ort_dir is not None:
        copy_ort_assets(ort_dir, out_dir / "vendor" / "ort")
        ort_url = "./vendor/ort/ort.min.js"
        wasm_paths = "./vendor/ort/"
    else:
        ort_url = f"{DEFAULT_ORT_CDN}/ort.min.js"
        wasm_paths = f"{DEFAULT_ORT_CDN}/"

    config = {
        "mode": "onnx",
        "modelUrl": "./model/best.onnx",
        "metaUrl": "./model/model_meta.json",
        "ortUrl": ort_url,
        "wasmPaths": wasm_paths,
        "imgsz": target_imgsz,
        "conf": 0.01,
    }
    (out_dir / "config.js").write_text(
        f"window.CEPH_CONFIG = {json.dumps(config, ensure_ascii=False, indent=2)};\n",
        encoding="utf-8",
    )
    print(f"Đã đóng gói site tĩnh tại {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build static GitHub Pages bundle with ONNX model")
    ap.add_argument("--weights", type=Path, default=ROOT / "models" / "best.pt")
    ap.add_argument("--meta", type=Path, default=ROOT / "models" / "model_meta.json")
    ap.add_argument("--out", type=Path, default=ROOT / "_site")
    ap.add_argument("--ort-dir", type=Path, default=None, help="Thư mục dist/ của onnxruntime-web")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--onnx-src", type=Path, default=None, help="Dùng file .onnx có sẵn thay vì export lại")
    args = ap.parse_args()
    build_site(
        weights=args.weights,
        meta_path=args.meta,
        out_dir=args.out,
        ort_dir=args.ort_dir,
        imgsz=args.imgsz,
        opset=args.opset,
        verify=not args.no_verify,
        onnx_src=args.onnx_src,
    )


if __name__ == "__main__":
    main()
