// Giao diện: tải ảnh → gọi /api/predict (server local) hoặc chạy ONNX (GitHub Pages) → vẽ điểm, cho kéo chỉnh.
const LANDMARKS = ["S", "N", "A", "B"];
const COLORS = { S: "#B4B2A9", N: "#F2A36B", A: "#3FC7A8", B: "#A39BF2" };
const NAMES = { S: "Sella", N: "Nasion", A: "A-point", B: "B-point" };
const LOW_CONF = 0.25;
const CLASS_TEXT = {
  I: "Class I: tương quan hai hàm bình thường (0° ≤ ANB ≤ 4°)",
  II: "Class II: hàm dưới lùi so với hàm trên (ANB > 4°)",
  III: "Class III: hàm dưới đưa ra trước (ANB < 0°)",
};

const CFG = window.CEPH_CONFIG || null;
const IS_ONNX = Boolean(CFG && CFG.mode === "onnx");

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
let image = null;        // HTMLImageElement
let result = null;       // phản hồi gốc của server hoặc ONNX
let points = {};         // {S: {x, y, conf, edited}} theo toạ độ ảnh gốc
let scale = 1;           // pixel canvas / pixel ảnh
let dragging = null;

let ortSession = null;
let onnxMeta = {};
let onnxReadyPromise = null;

// ---------------- hình học (giống ceph/geometry.py)
function angleDeg(p, v, q) {
  const ux = p.x - v.x, uy = p.y - v.y, vx = q.x - v.x, vy = q.y - v.y;
  const nu = Math.hypot(ux, uy), nv = Math.hypot(vx, vy);
  if (!nu || !nv) return NaN;
  const c = Math.max(-1, Math.min(1, (ux * vx + uy * vy) / (nu * nv)));
  return (Math.acos(c) * 180) / Math.PI;
}
function computeAngles(p) {
  if (LANDMARKS.some((k) => !p[k])) return null;
  const SNA = angleDeg(p.S, p.N, p.A), SNB = angleDeg(p.S, p.N, p.B);
  return { SNA, SNB, ANB: SNA - SNB };
}
const classify = (anb) => (anb < 0 ? "III" : anb > 4 ? "II" : "I");
const inGray = (anb) => anb >= 2 && anb <= 6;

function formatModelMeta(m) {
  const meta = m || {};
  const bits = [
    meta.run,
    meta.trained_on && `huấn luyện trên ${meta.trained_on}`,
    meta.test_MRE_mm != null && `MRE test ${meta.test_MRE_mm} mm`,
    meta.test_class_concordance != null && `trùng Class ${(meta.test_class_concordance * 100).toFixed(1)}%`,
  ];
  return bits.filter(Boolean).join(" · ");
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.async = true;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error(`Không tải được ${src}`));
    document.head.appendChild(s);
  });
}

// ---------------- model status & ONNX init
async function initOnnx() {
  if (onnxReadyPromise) return onnxReadyPromise;
  onnxReadyPromise = (async () => {
    $("status").className = "status";
    $("status").textContent = "Đang tải model ONNX…";
    try {
      const baseUri = document.baseURI || window.location.href;
      const metaUrl = new URL(CFG.metaUrl, baseUri).href;
      const ortUrl = new URL(CFG.ortUrl, baseUri).href;
      const wasmPaths = new URL(CFG.wasmPaths, baseUri).href;
      const modelUrl = new URL(CFG.modelUrl, baseUri).href;

      const [metaResp] = await Promise.all([
        fetch(metaUrl).catch(() => null),
        window.ort ? Promise.resolve() : loadScript(ortUrl),
      ]);
      if (metaResp && metaResp.ok) {
        onnxMeta = await metaResp.json();
      }
      const ort = window.ort;
      if (!ort) throw new Error("Không khởi tạo được ONNX Runtime Web");
      ort.env.wasm.wasmPaths = wasmPaths;
      ort.env.wasm.numThreads = 1;
      ortSession = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ["wasm"],
      });
      $("status").className = "status ok";
      $("status").textContent = "Model ONNX sẵn sàng · trình duyệt (WASM)";
      $("modelMeta").textContent = formatModelMeta(onnxMeta);
      return ortSession;
    } catch (e) {
      onnxReadyPromise = null;
      $("status").className = "status err";
      $("status").textContent = `Không nạp được model ONNX: ${e.message}`;
      throw e;
    }
  })();
  return onnxReadyPromise;
}

async function checkHealth() {
  if (IS_ONNX) {
    try {
      await initOnnx();
    } catch (_) {
      // trạng thái lỗi đã hiển thị trong initOnnx
    }
    return;
  }
  try {
    const r = await fetch("/api/health");
    const h = await r.json();
    if (h.model_loaded) {
      $("status").className = "status ok";
      $("status").textContent = `Model sẵn sàng · ${h.device}`;
      $("modelMeta").textContent = formatModelMeta(h.meta);
    } else {
      $("status").className = "status err";
      $("status").textContent = h.error || "Chưa nạp được model";
    }
  } catch (e) {
    $("status").className = "status err";
    $("status").textContent = "Không kết nối được server";
  }
}

// ---------------- tải ảnh & suy luận
const drop = $("drop");
$("file").addEventListener("change", (e) => e.target.files[0] && handleFile(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && handleFile(e.dataTransfer.files[0]));

function applyPrediction(data, img) {
  result = data;
  image = img;
  points = {};
  for (const k of LANDMARKS) points[k] = data.points[k] ? { ...data.points[k], edited: false } : null;
  ["resetBtn", "pngBtn", "jsonBtn"].forEach((id) => ($(id).disabled = false));
  $("hint").hidden = false;
  fitCanvas();
  update();
  setWarnings(data.warnings || []);
}

async function handleFile(file) {
  $("stage").hidden = false;
  $("busy").hidden = false;
  setWarnings([]);
  try {
    if (IS_ONNX) {
      await predictViaOnnx(file);
    } else {
      await predictViaBackend(file);
    }
  } catch (e) {
    setWarnings([`Lỗi: ${e.message}`]);
  } finally {
    $("busy").hidden = true;
  }
}

async function predictViaBackend(file) {
  const form = new FormData();
  form.append("file", file);
  const r = await fetch("/api/predict", { method: "POST", body: form });
  const data = await r.json();
  if (!r.ok) throw new Error(data.detail || r.statusText);
  const img = await loadImage(file, data.width, data.height);
  applyPrediction(data, img);
}

function loadLocalImage(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Trình duyệt không đọc được định dạng ảnh này (ví dụ TIFF). Hãy chuyển sang PNG/JPG hoặc chạy bản server local."));
    };
    img.src = url;
  });
}

function preprocessForYolo(img, imgsz) {
  const origW = img.naturalWidth || img.width;
  const origH = img.naturalHeight || img.height;
  const r = Math.min(imgsz / origH, imgsz / origW);
  const newW = Math.max(Math.round(origW * r), 1);
  const newH = Math.max(Math.round(origH * r), 1);
  const padLeft = Math.round((imgsz - newW) / 2 - 0.1);
  const padTop = Math.round((imgsz - newH) / 2 - 0.1);

  const off = document.createElement("canvas");
  off.width = imgsz;
  off.height = imgsz;
  const g = off.getContext("2d", { willReadFrequently: true });
  g.fillStyle = "rgb(114, 114, 114)";
  g.fillRect(0, 0, imgsz, imgsz);
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = "high";
  g.drawImage(img, padLeft, padTop, newW, newH);

  const rgba = g.getImageData(0, 0, imgsz, imgsz).data;
  const plane = imgsz * imgsz;
  const input = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const j = i * 4;
    input[i] = rgba[j] / 255;
    input[plane + i] = rgba[j + 1] / 255;
    input[2 * plane + i] = rgba[j + 2] / 255;
  }

  let satSum = 0;
  let satCount = 0;
  const xEnd = Math.min(imgsz, padLeft + newW);
  const yEnd = Math.min(imgsz, padTop + newH);
  for (let y = padTop; y < yEnd; y += 4) {
    for (let x = padLeft; x < xEnd; x += 4) {
      const j = (y * imgsz + x) * 4;
      const rVal = rgba[j], gVal = rgba[j + 1], bVal = rgba[j + 2];
      const maxC = Math.max(rVal, gVal, bVal);
      const minC = Math.min(rVal, gVal, bVal);
      satSum += maxC > 0 ? (255 * (maxC - minC)) / maxC : 0;
      satCount++;
    }
  }
  const looksLikeXray = satCount > 0 ? satSum / satCount < 25 : true;

  return { input, origW, origH, r, padLeft, padTop, looksLikeXray };
}

function decodeYoloOutput(out, prep, confThresh) {
  const { dims, data } = out;
  const { origW, origH, r, padLeft, padTop } = prep;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const pts = { S: null, N: null, A: null, B: null };

  if (dims.length === 3 && dims[1] === 4 + LANDMARKS.length) {
    const numAnchors = dims[2];
    for (let k = 0; k < LANDMARKS.length; k++) {
      let bestIdx = -1;
      let bestConf = confThresh;
      const offset = (4 + k) * numAnchors;
      for (let a = 0; a < numAnchors; a++) {
        const s = data[offset + a];
        if (s >= bestConf) {
          bestConf = s;
          bestIdx = a;
        }
      }
      if (bestIdx !== -1) {
        const cx = data[bestIdx];
        const cy = data[numAnchors + bestIdx];
        pts[LANDMARKS[k]] = {
          x: clamp((cx - padLeft) / r, 0, origW),
          y: clamp((cy - padTop) / r, 0, origH),
          conf: bestConf,
        };
      }
    }
  } else if (dims.length === 3 && dims[2] === 6) {
    // Dự phòng nếu ONNX được export kèm NMS: [1, max_det, 6] (x1, y1, x2, y2, conf, cls)
    const numDet = dims[1];
    for (let i = 0; i < numDet; i++) {
      const base = i * 6;
      const conf = data[base + 4];
      const cls = Math.round(data[base + 5]);
      if (conf < confThresh || cls < 0 || cls >= LANDMARKS.length) continue;
      const name = LANDMARKS[cls];
      if (!pts[name] || conf > pts[name].conf) {
        const cx = (data[base] + data[base + 2]) / 2;
        const cy = (data[base + 1] + data[base + 3]) / 2;
        pts[name] = {
          x: clamp((cx - padLeft) / r, 0, origW),
          y: clamp((cy - padTop) / r, 0, origH),
          conf,
        };
      }
    }
  } else {
    throw new Error(`Shape đầu ra ONNX không hỗ trợ: [${dims.join(", ")}]`);
  }
  return pts;
}

async function predictViaOnnx(file) {
  const session = await initOnnx();
  const img = await loadLocalImage(file);
  const imgsz = Number(onnxMeta.imgsz || CFG.imgsz || 1024);
  const confThresh = Number(CFG.conf ?? 0.01);

  const t0 = performance.now();
  const prep = preprocessForYolo(img, imgsz);
  const ort = window.ort;
  const tensor = new ort.Tensor("float32", prep.input, [1, 3, imgsz, imgsz]);
  const inName = session.inputNames[0];
  const outName = session.outputNames[0];
  let outputs = null;
  let pts;
  try {
    outputs = await session.run({ [inName]: tensor });
    pts = decodeYoloOutput(outputs[outName], prep, confThresh);
  } finally {
    if (typeof tensor.dispose === "function") tensor.dispose();
    if (outputs && outputs[outName] && typeof outputs[outName].dispose === "function") {
      outputs[outName].dispose();
    }
  }
  const elapsed = performance.now() - t0;

  const ang = computeAngles(pts);
  const skeletalClass = ang ? classify(ang.ANB) : null;
  const grayZone = ang ? inGray(ang.ANB) : null;

  const warnings = [];
  if (!prep.looksLikeXray) {
    warnings.push("Ảnh có màu, có vẻ không phải phim X-quang: kết quả có thể vô nghĩa.");
  }
  const missing = LANDMARKS.filter((k) => !pts[k]);
  if (missing.length) {
    warnings.push(`Không tìm thấy điểm: ${missing.join(", ")}. Không tính được góc.`);
  }
  const low = LANDMARKS.filter((k) => pts[k] && pts[k].conf < LOW_CONF);
  if (low.length) {
    warnings.push(`Độ tự tin thấp ở điểm ${low.join(", ")}: nên kiểm tra và kéo chỉnh tay.`);
  }
  if (grayZone) {
    warnings.push("ANB nằm trong vùng xám 2–6°: bác sĩ nên kiểm tra lại phân loại.");
  }

  applyPrediction({
    filename: file.name,
    width: prep.origW,
    height: prep.origH,
    points: pts,
    angles: ang,
    skeletal_class: skeletalClass,
    gray_zone: grayZone,
    warnings,
    elapsed_ms: Math.round(elapsed * 10) / 10,
    model: { path: "best.onnx", imgsz, meta: onnxMeta },
  }, img);
}

function loadImage(file, w, h) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = async () => {
      // trình duyệt không tự hiển thị được định dạng này (ví dụ TIFF): nhờ server đổi sang JPEG
      const form = new FormData();
      form.append("file", file);
      const r = await fetch("/api/preview", { method: "POST", body: form });
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => resolve(blankImage(w, h));
      im.src = r.ok ? URL.createObjectURL(await r.blob()) : "";
    };
    img.src = url;
  });
}

function blankImage(w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d");
  g.fillStyle = "#333"; g.fillRect(0, 0, w, h);
  const im = new Image();
  im.src = c.toDataURL();
  return im;
}

// ---------------- vẽ
function fitCanvas() {
  const maxW = $("stage").clientWidth;
  const maxH = Math.max(420, window.innerHeight - 200);
  scale = Math.min(maxW / image.width, maxH / image.height, 1);
  canvas.width = Math.round(image.width * scale);
  canvas.height = Math.round(image.height * scale);
}
window.addEventListener("resize", () => { if (image) { fitCanvas(); draw(); } });

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
  const P = (k) => points[k] && { x: points[k].x * scale, y: points[k].y * scale };
  const line = (a, b, color, w = 2, dash = []) => {
    const pa = P(a), pb = P(b);
    if (!pa || !pb) return;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash);
    ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke(); ctx.restore();
  };
  line("N", "S", "rgba(230,230,230,.85)", 2, [6, 5]);
  line("N", "A", COLORS.A, 2.5);
  line("N", "B", COLORS.B, 2.5);
  const r = Math.max(6, Math.min(10, canvas.width / 90));
  ctx.font = `600 ${Math.max(13, r * 1.6)}px sans-serif`;
  for (const k of LANDMARKS) {
    const p = P(k);
    if (!p) continue;
    const low = points[k].conf < LOW_CONF && !points[k].edited;
    ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
    ctx.fillStyle = COLORS[k]; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = low ? "#FF5A36" : "#111"; ctx.stroke();
    const label = points[k].edited ? `${k} ✎` : `${k} ${(points[k].conf * 100).toFixed(0)}%`;
    ctx.lineWidth = 4; ctx.strokeStyle = "rgba(0,0,0,.75)";
    ctx.strokeText(label, p.x + r + 4, p.y - r);
    ctx.fillStyle = "#fff"; ctx.fillText(label, p.x + r + 4, p.y - r);
  }
}

function fmt(v) { return v == null || Number.isNaN(v) ? "—" : v.toFixed(1) + "°"; }

function update() {
  draw();
  const ang = computeAngles(points);
  $("SNA").textContent = fmt(ang && ang.SNA);
  $("SNB").textContent = fmt(ang && ang.SNB);
  $("ANB").textContent = fmt(ang && ang.ANB);
  const badge = $("classBadge");
  if (ang) {
    const c = classify(ang.ANB);
    badge.className = `badge ${c}`;
    badge.textContent = `Class ${c}`;
    $("classNote").textContent = CLASS_TEXT[c] + (inGray(ang.ANB) ? " · vùng xám 2–6°: nên kiểm tra lại" : "");
  } else {
    badge.className = "badge none";
    badge.textContent = "—";
    $("classNote").textContent = "Thiếu điểm, không tính được góc.";
  }
  const tb = $("pointsTable").querySelector("tbody");
  tb.innerHTML = "";
  for (const k of LANDMARKS) {
    const p = points[k];
    const tr = document.createElement("tr");
    const conf = p ? (p.edited ? "chỉnh tay" : `${(p.conf * 100).toFixed(0)}%`) : "không thấy";
    const low = p && !p.edited && p.conf < LOW_CONF;
    tr.innerHTML = `<th><span class="dot" style="background:${COLORS[k]}"></span>${k} · ${NAMES[k]}</th>
      <td>${p ? `${Math.round(p.x)}, ${Math.round(p.y)}` : "—"}</td>
      <td class="conf ${low ? "low" : ""}">${conf}</td>`;
    tb.appendChild(tr);
  }
}

function setWarnings(list) {
  $("warnCard").hidden = !list.length;
  $("warnings").innerHTML = list.map((w) => `<li>${w.replace(/</g, "&lt;")}</li>`).join("");
}

// ---------------- kéo chỉnh điểm
function toImage(e) {
  const rect = canvas.getBoundingClientRect();
  const sx = canvas.width / rect.width, sy = canvas.height / rect.height;
  return { x: ((e.clientX - rect.left) * sx) / scale, y: ((e.clientY - rect.top) * sy) / scale };
}
canvas.addEventListener("pointerdown", (e) => {
  if (!image) return;
  const m = toImage(e);
  let best = null, bestD = 18 / scale;
  for (const k of LANDMARKS) {
    const p = points[k];
    if (!p) continue;
    const d = Math.hypot(p.x - m.x, p.y - m.y);
    if (d < bestD) { best = k; bestD = d; }
  }
  // nếu mô hình bỏ sót điểm: bấm vào ảnh để đặt điểm còn thiếu
  if (!best) {
    const missing = LANDMARKS.find((k) => !points[k]);
    if (missing) { points[missing] = { ...m, conf: 1, edited: true }; update(); return; }
    return;
  }
  dragging = best;
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", (e) => {
  if (!dragging) return;
  const m = toImage(e);
  points[dragging] = { ...points[dragging], x: m.x, y: m.y, edited: true };
  update();
});
canvas.addEventListener("pointerup", () => (dragging = null));

// ---------------- nút
$("resetBtn").addEventListener("click", () => {
  for (const k of LANDMARKS) points[k] = result.points[k] ? { ...result.points[k], edited: false } : null;
  update();
});
$("pngBtn").addEventListener("click", () => {
  // vẽ lại ở độ phân giải gốc để ảnh tải về rõ nét
  const keep = scale;
  scale = 1; canvas.width = image.width; canvas.height = image.height; draw();
  const a = document.createElement("a");
  a.href = canvas.toDataURL("image/png");
  a.download = (result.filename || "ceph").replace(/\.[^.]+$/, "") + "_snab.png";
  a.click();
  scale = keep; fitCanvas(); draw();
});
$("jsonBtn").addEventListener("click", () => {
  const ang = computeAngles(points);
  const out = { filename: result.filename, width: result.width, height: result.height, points,
                angles: ang, skeletal_class: ang ? classify(ang.ANB) : null,
                gray_zone: ang ? inGray(ang.ANB) : null, model: result.model };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)], { type: "application/json" }));
  a.download = (result.filename || "ceph").replace(/\.[^.]+$/, "") + "_snab.json";
  a.click();
});

checkHealth();
