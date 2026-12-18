// Giao diện: tải ảnh → gọi /api/predict → vẽ điểm, cho kéo chỉnh, tính lại góc ngay trên trình duyệt.
const LANDMARKS = ["S", "N", "A", "B"];
const COLORS = { S: "#B4B2A9", N: "#F2A36B", A: "#3FC7A8", B: "#A39BF2" };
const NAMES = { S: "Sella", N: "Nasion", A: "A-point", B: "B-point" };
const LOW_CONF = 0.25;
const CLASS_TEXT = {
  I: "Class I: tương quan hai hàm bình thường (0° ≤ ANB ≤ 4°)",
  II: "Class II: hàm dưới lùi so với hàm trên (ANB > 4°)",
  III: "Class III: hàm dưới đưa ra trước (ANB < 0°)",
};

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
let image = null;        // HTMLImageElement
let result = null;       // phản hồi gốc của server
let points = {};         // {S: {x, y, conf, edited}} theo toạ độ ảnh gốc
let scale = 1;           // pixel canvas / pixel ảnh
let dragging = null;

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

// ---------------- model status
async function checkHealth() {
  try {
    const r = await fetch("/api/health");
    const h = await r.json();
    if (h.model_loaded) {
      $("status").className = "status ok";
      $("status").textContent = `Model sẵn sàng · ${h.device}`;
      const m = h.meta || {};
      const bits = [m.run, m.trained_on && `huấn luyện trên ${m.trained_on}`,
        m.test_MRE_mm != null && `MRE test ${m.test_MRE_mm} mm`,
        m.test_class_concordance != null && `trùng Class ${(m.test_class_concordance * 100).toFixed(1)}%`];
      $("modelMeta").textContent = bits.filter(Boolean).join(" · ");
    } else {
      $("status").className = "status err";
      $("status").textContent = h.error || "Chưa nạp được model";
    }
  } catch (e) {
    $("status").className = "status err";
    $("status").textContent = "Không kết nối được server";
  }
}

// ---------------- tải ảnh
const drop = $("drop");
$("file").addEventListener("change", (e) => e.target.files[0] && handleFile(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && handleFile(e.dataTransfer.files[0]));

async function handleFile(file) {
  $("stage").hidden = false;
  $("busy").hidden = false;
  setWarnings([]);
  const form = new FormData();
  form.append("file", file);
  try {
    const r = await fetch("/api/predict", { method: "POST", body: form });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    result = data;
        image = await loadImage(file, data.width, data.height);
    points = {};
    for (const k of LANDMARKS) points[k] = data.points[k] ? { ...data.points[k], edited: false } : null;
    ["resetBtn", "pngBtn", "jsonBtn"].forEach((id) => ($(id).disabled = false));
    $("hint").hidden = false;
    fitCanvas();
    update();
    setWarnings(data.warnings);
  } catch (e) {
    setWarnings([`Lỗi: ${e.message}`]);
  } finally {
    $("busy").hidden = true;
  }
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
