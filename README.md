# ceph-yolo-anb

Tái lập phương pháp của bài *Kotula et al., "Automated YOLO-Based Cephalometric Landmark Detection for ANB-Based
Skeletal Classification", J. Clin. Med. 2026* trên bộ dữ liệu công khai **ISBI 2015**, rồi dựng một **ứng dụng chạy
trên máy** để tải ảnh phim sọ nghiêng lên và nhận diện 4 điểm **S, N, A, B**, tính **SNA, SNB, ANB** và xếp **Class I / II / III**.

```
Colab (GPU)                                   Máy của bạn (MacBook / PC)
──────────────────────────────                ───────────────────────────────────
ISBI 2015 → chuyển nhãn → huấn luyện   ──►    models/best.pt + model_meta.json
→ đánh giá → bảng + hình + best.pt            → uvicorn app.server:app → http://localhost:8000
```

> Công cụ phục vụ học tập, nghiên cứu. **Không** dùng để chẩn đoán hay quyết định điều trị.

---

## Cấu trúc

```
ceph/                     code dùng chung cho notebook và ứng dụng
  landmarks.py            4 điểm mốc, vị trí trong bộ ISBI (S=L1, N=L2, A=L5, B=L6)
  isbi.py                 đọc ISBI 2015 (tự tìm ảnh + chú thích senior/junior)
  convert.py              điểm → hộp YOLO (40/100/150 px), augmentation nhiễu / làm mờ
  geometry.py             SNA, SNB, ANB, phân loại (ngưỡng 0° và 4°), vùng xám 2–6°
  metrics.py              MRE, SDR, Cohen's κ, bootstrap (cả cluster bootstrap), Wilson, nhị thức
  predict.py              chạy YOLO → tâm hộp tự tin nhất mỗi lớp = điểm mốc
  experiment.py           huấn luyện lưới cấu hình, đánh giá, vẽ hình, xuất model
notebooks/train_colab.ipynb   notebook chạy toàn bộ thực nghiệm trên Colab
app/server.py             API FastAPI (/api/predict, /api/health, /docs)
app/static/               giao diện web: tải ảnh, xem điểm, kéo chỉnh, tải kết quả
tools/make_fake_isbi.py   tạo dữ liệu giả để chạy thử khi chưa có ISBI
tests/                    kiểm thử phần lõi
models/                   đặt best.pt + model_meta.json vào đây
```

---

## Bước 1. Đưa repo lên GitHub

```bash
cd ceph-yolo-anb
git init && git add . && git commit -m "ceph-yolo-anb"
git branch -M main
git remote add origin https://github.com/<ten-ban>/ceph-yolo-anb.git
git push -u origin main
```

Repo có thể để private; khi đó dùng cách "upload zip" ở Bước 3.

## Bước 2. Tải bộ dữ liệu ISBI 2015 lên Google Drive

- 400 phim sọ nghiêng 1935 × 2400 px (≈ 0,1 mm/px), 19 điểm mốc, mỗi phim có chú thích của 2 bác sĩ (senior, junior).
- Nguồn: bản phát hành kèm bài Lindner et al., *Scientific Reports* 6:33581 (2016) trên figshare
  `https://figshare.com/s/37ec464af8e81ae6ebbf` (nút **Download all**, khoảng 1 GB).
  Khi dùng dữ liệu, hãy trích dẫn Lindner et al. (2016) và Wang et al. (2016).

**Cách A (đơn giản):** tải file zip về máy → vào drive.google.com → tạo thư mục `ceph-yolo-anb/data/` →
kéo thả file zip vào, đổi tên thành `ISBI2015.zip`. **Không cần giải nén trên Drive**: notebook tự giải nén.
File zip này chứa 3 file RAR: `RawImage.rar` (ảnh .bmp trong `TrainingData`, `Test1Data`, `Test2Data`),
`AnnotationsByMD.rar` (chú thích của 2 bác sĩ) và `EvaluationCode.rar` (mã chấm điểm của cuộc thi, notebook bỏ qua).
Notebook tự cài `unrar` trên Colab nếu chưa có. `ISBI_PATH` cũng có thể là một thư mục chứa sẵn các file `.rar` đó.

**Cách B (nhanh hơn, không tốn mạng nhà):** bấm **Download all** trên figshare, mở trang tải xuống của trình duyệt
(Chrome: `Ctrl/Cmd + J`), chuột phải vào file đang tải → *Copy link address*, huỷ tải, rồi dán link vào
`ISBI_URL` trong ô cấu hình của notebook. Notebook sẽ tự tải thẳng về Drive. Link kiểu này thường chỉ sống
một thời gian ngắn: dán và chạy ngay.

Notebook tự tìm mọi ảnh `.bmp/.png/.jpg` và mọi file `.txt` nằm trong thư mục có chữ `senior` / `junior`,
nên không cần đúng cấu trúc thư mục. Nếu ô 2 báo không tìm thấy, xem các thư mục đã giải nén trong `/content/work/isbi`.

## Bước 3. Chạy thực nghiệm trên Colab

1. Mở notebook từ GitHub:
   `https://colab.research.google.com/github/<ten-ban>/ceph-yolo-anb/blob/main/notebooks/train_colab.ipynb`
   (hoặc upload `notebooks/train_colab.ipynb` lên Colab).
2. `Runtime → Change runtime type → T4 GPU`.
3. Sửa ô **Cấu hình**: `REPO_URL`, `DRIVE_ROOT`, `ISBI_PATH`, `MODE`.
   - Không dùng GitHub: để `REPO_URL = ""` và upload file `ceph-yolo-anb.zip` vào `DRIVE_ROOT`.
   - **Chạy thử trước** với `USE_FAKE_DATA = True`, `MODE = "quick"` (vài phút) để chắc mọi thứ thông.
4. `Runtime → Run all`. Nếu Colab ngắt giữa chừng, chạy lại: cấu hình đã xong được bỏ qua,
   cấu hình dở dang chạy tiếp từ `last.pt`.

| MODE | Cấu hình | Ước lượng trên T4 |
|---|---|---|
| `quick` | yolo11n × box 40, ảnh 640, 30 epoch | ~10 phút |
| `standard` | {yolo11n, yolo11s} × {40, 100, 150} px, ảnh 1024, 100 epoch | ~2–3 giờ |
| `full` | {n, s, l} × {40, 100, 150} px, ảnh 1280, 200 epoch | rất lâu, nên chia nhiều phiên |

(thời gian chỉ là ước lượng, tuỳ GPU Colab cấp)

### Kết quả nhận được (`MyDrive/ceph-yolo-anb/results/` và `ceph_results.zip`)

| File | Tương ứng trong bài |
|---|---|
| `table1_configs.csv` | Bảng 1: MRE, SDR@2/2,5/3/4 mm của mọi cấu hình |
| `fig2_box_effect.png` | Hình 2: ảnh hưởng của kích thước box |
| `fig3_per_landmark.png` | Hình 3: sai số từng điểm so với mức lệch giữa 2 bác sĩ |
| `fig5a_confusion.png`, `fig5b_anb_scatter.png` | Hình 5: ma trận nhầm lẫn, ANB của AI so với đáp án chuẩn |
| `summary.json` | độ trùng, κ, bootstrap CI, Wilson CI, p-value, sai số ANB, ca sai ở vùng xám |
| `best_model_test_predictions.csv` | toạ độ dự đoán, sai số, góc, Class của từng ảnh test |
| `export/best.pt`, `export/model_meta.json` | model để chạy ứng dụng local |

### Khác biệt so với bài gốc (nên nêu trong báo cáo)

- Dữ liệu: ISBI 2015 (2 bác sĩ) thay cho 120 phim riêng (4 bác sĩ × 11 lần chấm).
  Đáp án chuẩn = trung bình senior và junior.
- Chia dữ liệu chính thức: 150 train, 150 Test1 làm **validation** (chọn mô hình), 100 Test2 làm **test** (báo cáo).
- Thiết kế **giai thừa** (mọi mô hình × mọi box, cùng số ảnh, cùng epoch) để tách riêng ảnh hưởng của box.
- Mô hình tốt nhất chọn theo val, không chọn theo test.
- Độ trùng báo cáo cho **mô hình tốt nhất trên ảnh độc lập**; phần "gộp mọi mô hình như bài" dùng cluster bootstrap
  theo bệnh nhân.
- Tắt lật ngang và mosaic khi huấn luyện (phim sọ nghiêng luôn quay cùng hướng). Muốn giống mặc định Ultralytics:
  `TRAIN_KW = {"mosaic": 1.0, "fliplr": 0.5}`.
- Phân loại dùng ngưỡng của bài (0° và 4°) tính từ điểm chuẩn, không dùng nhãn phân loại sẵn của ISBI
  (ISBI có thể dùng ngưỡng khác).

## Bước 4. Chạy ứng dụng trên máy

```bash
git clone https://github.com/<ten-ban>/ceph-yolo-anb.git
cd ceph-yolo-anb
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# chép best.pt và model_meta.json từ ceph_results.zip (thư mục export/) vào models/
uvicorn app.server:app --reload
```

Mở `http://localhost:8000`, kéo thả ảnh phim sọ nghiêng (JPG, PNG, BMP, TIFF):

- ảnh hiện 4 điểm kèm độ tự tin, đường S–N, N–A, N–B;
- bảng SNA, SNB, ANB (kèm giá trị chuẩn Steiner), Class I / II / III, cảnh báo khi ANB ở vùng xám 2–6°,
  khi thiếu điểm, khi độ tự tin thấp, hoặc khi ảnh có màu (có vẻ không phải X-quang);
- **kéo chấm màu để chỉnh tay**: góc và Class cập nhật ngay; nếu mô hình bỏ sót điểm, bấm vào ảnh để đặt điểm đó;
- tải ảnh kết quả (PNG, độ phân giải gốc) hoặc JSON.

Tuỳ chọn:

```bash
CEPH_DEVICE=mps uvicorn app.server:app        # dùng GPU Apple Silicon (M1/M2/M3); mặc định cpu
CEPH_MODEL=/duong/dan/khac/best.pt uvicorn app.server:app
```

API (xem thử tại `http://localhost:8000/docs`):

```bash
curl -F "file=@phim.png" http://localhost:8000/api/predict
```

```json
{
  "points": {"S": {"x": 812.4, "y": 1003.2, "conf": 0.93}, "N": {...}, "A": {...}, "B": {...}},
  "angles": {"SNA": 82.1, "SNB": 79.3, "ANB": 2.8},
  "skeletal_class": "I",
  "gray_zone": true,
  "warnings": ["ANB nằm trong vùng xám 2–6°: bác sĩ nên kiểm tra lại phân loại."]
}
```

**Lưu ý về "ảnh bất kỳ":** mô hình chỉ học phim sọ nghiêng của ISBI (một loại máy chụp, mặt quay sang phải).
Ảnh từ máy khác, ảnh chụp lại bằng điện thoại, phim bị lật, hay ảnh không phải X-quang có thể cho điểm sai.
Góc không phụ thuộc tỉ lệ ảnh nên phân loại không cần biết mm/pixel, nhưng vẫn nên kiểm tra bằng mắt.

## Chạy thử không cần GPU, không cần ISBI

```bash
pip install -r requirements-train.txt pytest
python -m pytest tests -q                       # kiểm thử phần lõi và API
python tools/make_fake_isbi.py --out fake_isbi  # dữ liệu giả để thử notebook / app
```

## Docker & GitHub Actions

Build và chạy local bằng Docker:

```bash
docker build -t ceph-yolo-anb .
docker run --rm -p 8000:8000 ceph-yolo-anb
```

Workflow [`.github/workflows/ci-build.yml`](.github/workflows/ci-build.yml) tự động chạy khi push / PR vào `main` (hoặc chạy tay qua `workflow_dispatch`):

1. Chạy `pytest tests` và kiểm tra tạo/đọc dữ liệu giả bằng `tools/make_fake_isbi.py`.
2. Build Docker image, chạy container smoke test kiểm tra `/api/health`.
3. Khi push lên `main` (hoặc chạy tay), đẩy image lên GitHub Container Registry:

```bash
docker pull ghcr.io/lahoangtu0402/ceph-yolo-anb:latest
docker run --rm -p 8000:8000 ghcr.io/lahoangtu0402/ceph-yolo-anb:latest
```

### GitHub Pages (chạy thuần ONNX trên trình duyệt)

Workflow [`.github/workflows/pages.yml`](.github/workflows/pages.yml) tự động export `models/best.pt` sang ONNX, đóng gói cùng `onnxruntime-web` và deploy lên GitHub Pages (không cần server backend):

1. Trên GitHub repo, vào **Settings → Pages**, ở mục **Build and deployment → Source** chọn **GitHub Actions**.
2. Push lên `main` (hoặc chạy tay workflow **Deploy GitHub Pages (ONNX)**).
3. Nếu muốn tự đóng gói local để thử (cần `onnx` và `onnxruntime`):

```bash
pip install "onnx>=1.12,<2.0" onnxruntime
python tools/build_pages.py --out _site
python -m http.server 8080 -d _site
```

> Lưu ý: bản chạy thuần trình duyệt dùng giải mã ảnh của trình duyệt nên hỗ trợ tốt JPG, PNG, BMP, WebP; ảnh TIFF cần mở bằng server local (`uvicorn` / Docker).

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Notebook báo "KHÔNG có GPU" | `Runtime → Change runtime type → T4 GPU`, rồi chạy lại từ ô 1 |
| `Không tìm thấy file chú thích .txt` | kiểm tra `ISBI_PATH`; chú thích phải nằm trong thư mục có chữ `senior` / `junior` |
| Hết bộ nhớ GPU | đặt `BATCH = 4` hoặc giảm `imgsz` trong `PRESETS` |
| App báo "Chưa có model" | chép `best.pt` và `model_meta.json` vào `models/` |
| App chậm trên Mac | thử `CEPH_DEVICE=mps`; model nhỏ (yolo11n/s) nhanh hơn yolo11l |
