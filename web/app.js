// ─────────────────────────────────────────────────────────────
// Pixelar Menores — demo en el navegador
// Replica el pipeline del backend (face-detection → orchestrator-2 →
// age-detection → pixelation) con los mismos modelos exportados a ONNX.
// ─────────────────────────────────────────────────────────────
import * as ort from './vendor/ort.wasm.min.mjs';

const CFG = {
  detConf: 0.4,        // YOLO_CONF_THRESHOLD del servicio face-detection
  detIou: 0.7,         // NMS por defecto de Ultralytics
  detSize: 640,
  cropMargin: 0.1,     // CROP_MARGIN_RATIO de orchestrator-2
  minorThreshold: 0.9, // MINOR_PROB_THRESHOLD de age-detection
  ageSize: 224,
  pixelBlock: 40,      // PIXEL_BLOCK_SIZE de pixelation
  maxSide: 2400,       // las fotos de móvil se reducen para no agotar memoria
};

const MODELS = {
  face: 'models/yolov8n-face.onnx',
  age: 'models/age_classifier.int8.onnx',
};

ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
ort.env.wasm.proxy = true; // inferencia en un Web Worker: la interfaz no se congela

const $ = id => document.getElementById(id);
const nextFrame = () => new Promise(r => requestAnimationFrame(() => setTimeout(r, 0)));

// ══════════════════════════════════════════════════════════════
//  Carga de modelos
// ══════════════════════════════════════════════════════════════
let sessions = null;

async function fetchWithProgress(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`No se pudo descargar ${url} (HTTP ${res.status})`);
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onBytes(value.length);
  }
  const out = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

async function loadModels() {
  const sizes = { face: 12.7e6, age: 21.8e6 };
  const total = sizes.face + sizes.age;
  let loaded = 0;
  const onBytes = n => {
    loaded += n;
    $('status-text').textContent = `Cargando modelos ${Math.min(99, Math.round(loaded / total * 100))}%`;
  };
  log('info', 'Descargando modelos', `${(total / 1e6).toFixed(0)} MB, solo la primera vez`);
  const [faceBytes, ageBytes] = await Promise.all([
    fetchWithProgress(MODELS.face, onBytes),
    fetchWithProgress(MODELS.age, onBytes),
  ]);
  $('status-text').textContent = 'Preparando modelos';
  const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  const [face, age] = await Promise.all([
    ort.InferenceSession.create(faceBytes, opts),
    ort.InferenceSession.create(ageBytes, opts),
  ]);
  return { face, age };
}

const ready = loadModels().then(s => {
  sessions = s;
  setBadge('', 'En espera');
  const threads = ort.env.wasm.numThreads;
  log('success', 'Modelos listos', `WebAssembly · ${threads} hilo${threads > 1 ? 's' : ''}`);
  return s;
}).catch(err => {
  setBadge('error', 'Error al cargar');
  log('error', 'No se pudieron cargar los modelos', err.message);
  throw err;
});

// ══════════════════════════════════════════════════════════════
//  Utilidades de imagen (equivalentes a OpenCV)
// ══════════════════════════════════════════════════════════════
// Resize bilineal como cv2.INTER_LINEAR sobre RGBA → RGB float
function resizeBilinear(src, sw, sh, dw, dh) {
  const out = new Float32Array(dw * dh * 3);
  const sx = sw / dw, sy = sh / dh;
  for (let y = 0; y < dh; y++) {
    let fy = (y + 0.5) * sy - 0.5;
    let y0 = Math.floor(fy); fy -= y0;
    if (y0 < 0) { y0 = 0; fy = 0; }
    if (y0 >= sh - 1) { y0 = sh - 1; fy = 0; }
    const y1 = Math.min(y0 + 1, sh - 1);
    for (let x = 0; x < dw; x++) {
      let fx = (x + 0.5) * sx - 0.5;
      let x0 = Math.floor(fx); fx -= x0;
      if (x0 < 0) { x0 = 0; fx = 0; }
      if (x0 >= sw - 1) { x0 = sw - 1; fx = 0; }
      const x1 = Math.min(x0 + 1, sw - 1);
      const a = (y0 * sw + x0) * 4, b = (y0 * sw + x1) * 4;
      const c = (y1 * sw + x0) * 4, d = (y1 * sw + x1) * 4;
      const o = (y * dw + x) * 3;
      for (let k = 0; k < 3; k++) {
        const top = src[a + k] + (src[b + k] - src[a + k]) * fx;
        const bot = src[c + k] + (src[d + k] - src[c + k]) * fx;
        out[o + k] = Math.round(top + (bot - top) * fy); // cv2 devuelve uint8
      }
    }
  }
  return out;
}

function getRegion(ctx, x, y, w, h) {
  return ctx.getImageData(x, y, w, h).data;
}

async function jpegRoundTrip(canvas, quality = 0.95) {
  // El backend guarda cada recorte como JPEG antes de clasificarlo
  const blob = await new Promise(r => canvas.toBlob(r, 'image/jpeg', quality));
  const bmp = await createImageBitmap(blob);
  const c = document.createElement('canvas');
  c.width = bmp.width; c.height = bmp.height;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  return ctx.getImageData(0, 0, c.width, c.height);
}

// ══════════════════════════════════════════════════════════════
//  1. Detección de caras (YOLOv8n-face)
// ══════════════════════════════════════════════════════════════
async function detectFaces(ctx, W, H) {
  // Letterbox como Ultralytics (auto=True): lado mayor a 640, relleno hasta múltiplo de 32
  const S = CFG.detSize;
  const r = Math.min(S / H, S / W);
  const nw = Math.round(W * r), nh = Math.round(H * r);
  const tw = Math.ceil(nw / 32) * 32, th = Math.ceil(nh / 32) * 32;
  const left = Math.round((tw - nw) / 2 - 0.1), top = Math.round((th - nh) / 2 - 0.1);

  const resized = resizeBilinear(getRegion(ctx, 0, 0, W, H), W, H, nw, nh);
  const input = new Float32Array(3 * th * tw).fill(114 / 255);
  const plane = th * tw;
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const i = (y * nw + x) * 3, o = (y + top) * tw + (x + left);
      input[o] = resized[i] / 255;
      input[plane + o] = resized[i + 1] / 255;
      input[2 * plane + o] = resized[i + 2] / 255;
    }
  }

  const res = await sessions.face.run({ images: new ort.Tensor('float32', input, [1, 3, th, tw]) });
  const out = res[sessions.face.outputNames[0]];
  const [, C, N] = out.dims; // [1, 20, N]: cx, cy, w, h, conf, 5 puntos faciales
  const d = out.data;

  const cand = [];
  for (let i = 0; i < N; i++) {
    const conf = d[4 * N + i];
    if (conf <= CFG.detConf) continue;
    const cx = d[i], cy = d[N + i], w = d[2 * N + i], h = d[3 * N + i];
    cand.push({ box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], conf });
  }
  cand.sort((a, b) => b.conf - a.conf);

  const iou = (a, b) => {
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = ix * iy;
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
  };
  const keep = [];
  for (const c of cand) if (keep.every(k => iou(k.box, c.box) <= CFG.detIou)) keep.push(c);

  const clamp = (v, max) => Math.min(Math.max(v, 0), max);
  return keep.map((k, i) => {
    const x1 = clamp((k.box[0] - left) / r, W), y1 = clamp((k.box[1] - top) / r, H);
    const x2 = clamp((k.box[2] - left) / r, W), y2 = clamp((k.box[3] - top) / r, H);
    return {
      num_cara: i + 1, confianza: k.conf,
      x: Math.trunc(x1), y: Math.trunc(y1), w: Math.trunc(x2 - x1), h: Math.trunc(y2 - y1),
    };
  });
}

// ══════════════════════════════════════════════════════════════
//  2. Recorte + clasificación de edad (EfficientNetV2-S)
// ══════════════════════════════════════════════════════════════
async function cropFace(srcCanvas, f, W, H) {
  const m = Math.trunc(Math.min(f.w, f.h) * CFG.cropMargin);
  const x1 = Math.max(0, f.x - m), y1 = Math.max(0, f.y - m);
  const x2 = Math.min(W, f.x + f.w + m), y2 = Math.min(H, f.y + f.h + m);
  const c = document.createElement('canvas');
  c.width = x2 - x1; c.height = y2 - y1;
  c.getContext('2d').drawImage(srcCanvas, x1, y1, c.width, c.height, 0, 0, c.width, c.height);
  return c;
}

function ageInput(img) {
  // Padding cuadrado replicando bordes (cv2.BORDER_REPLICATE) + resize a 224
  const { width: cw, height: ch, data } = img;
  const s = Math.max(cw, ch);
  const t = Math.floor((s - ch) / 2), l = Math.floor((s - cw) / 2);
  const sq = new Uint8ClampedArray(s * s * 4);
  for (let y = 0; y < s; y++) {
    const sy = Math.min(Math.max(y - t, 0), ch - 1);
    for (let x = 0; x < s; x++) {
      const sx = Math.min(Math.max(x - l, 0), cw - 1);
      const i = (sy * cw + sx) * 4, o = (y * s + x) * 4;
      sq[o] = data[i]; sq[o + 1] = data[i + 1]; sq[o + 2] = data[i + 2];
    }
  }
  // El modelo incluye su propio reescalado: entrada RGB 0-255 en NHWC
  return resizeBilinear(sq, s, s, CFG.ageSize, CFG.ageSize);
}

async function classifyFaces(srcCanvas, faces, W, H) {
  const A = CFG.ageSize;
  const batch = new Float32Array(faces.length * A * A * 3);
  for (let i = 0; i < faces.length; i++) {
    const crop = await cropFace(srcCanvas, faces[i], W, H);
    faces[i].thumb = crop.toDataURL('image/jpeg', 0.85);
    batch.set(ageInput(await jpegRoundTrip(crop)), i * A * A * 3);
  }
  const name = sessions.age.inputNames[0];
  const res = await sessions.age.run({ [name]: new ort.Tensor('float32', batch, [faces.length, A, A, 3]) });
  const probs = res[sessions.age.outputNames[0]].data;
  faces.forEach((f, i) => {
    f.prob = probs[i];
    f.es_menor = probs[i] >= CFG.minorThreshold;
    f.escore = Math.abs(probs[i] - 0.5) * 2; // misma "confianza" que muestra el backend
  });
}

// ══════════════════════════════════════════════════════════════
//  3. Pixelado (equivalente a pixelation/main.py)
// ══════════════════════════════════════════════════════════════
function gaussianKernel(ksize) {
  const sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8; // sigma automático de OpenCV
  const k = new Float32Array(ksize), c = (ksize - 1) / 2;
  let sum = 0;
  for (let i = 0; i < ksize; i++) { k[i] = Math.exp(-((i - c) ** 2) / (2 * sigma * sigma)); sum += k[i]; }
  return k.map(v => v / sum);
}

function reflect101(i, n) {
  if (n === 1) return 0;
  while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
  return i;
}

function pixelateRegion(ctx, W, H, f) {
  const block = CFG.pixelBlock;
  const x = f.x, y = f.y, x2 = Math.min(x + f.w, W), y2 = Math.min(y + f.h, H);
  const rw = x2 - x, rh = y2 - y;
  if (rw <= 0 || rh <= 0) return;
  const img = ctx.getImageData(x, y, rw, rh);
  const src = img.data;

  // Reducción bilineal a bloques y ampliación por vecino más cercano
  const sw = Math.max(1, Math.floor(rw / block)), sh = Math.max(1, Math.floor(rh / block));
  const small = resizeBilinear(src, rw, rh, sw, sh);
  const px = new Float32Array(rw * rh * 3);
  for (let yy = 0; yy < rh; yy++) {
    const sy = Math.min(Math.floor(yy * sh / rh), sh - 1);
    for (let xx = 0; xx < rw; xx++) {
      const sx = Math.min(Math.floor(xx * sw / rw), sw - 1);
      const i = (sy * sw + sx) * 3, o = (yy * rw + xx) * 3;
      px[o] = small[i]; px[o + 1] = small[i + 1]; px[o + 2] = small[i + 2];
    }
  }

  // Desenfoque gaussiano separable (ksize impar ≥ bloque, borde reflect-101)
  const ksize = Math.max(3, block | 1), k = gaussianKernel(ksize), r = (ksize - 1) / 2;
  const tmp = new Float32Array(px.length);
  for (let yy = 0; yy < rh; yy++) for (let xx = 0; xx < rw; xx++) {
    let a = 0, b = 0, c = 0;
    for (let j = -r; j <= r; j++) {
      const i = (yy * rw + reflect101(xx + j, rw)) * 3, w = k[j + r];
      a += px[i] * w; b += px[i + 1] * w; c += px[i + 2] * w;
    }
    const o = (yy * rw + xx) * 3; tmp[o] = a; tmp[o + 1] = b; tmp[o + 2] = c;
  }
  for (let yy = 0; yy < rh; yy++) for (let xx = 0; xx < rw; xx++) {
    let a = 0, b = 0, c = 0;
    for (let j = -r; j <= r; j++) {
      const i = (reflect101(yy + j, rh) * rw + xx) * 3, w = k[j + r];
      a += tmp[i] * w; b += tmp[i + 1] * w; c += tmp[i + 2] * w;
    }
    const o = (yy * rw + xx) * 4;
    src[o] = a; src[o + 1] = b; src[o + 2] = c;
  }
  ctx.putImageData(img, x, y);
}

// ══════════════════════════════════════════════════════════════
//  Interfaz
// ══════════════════════════════════════════════════════════════
const STATE_ORDER = ['PENDING', 'FACE_DETECTION', 'AGE_DETECTION', 'PIXELATION', 'COMPLETED'];
let faces = [], resultUrl = null, busy = false;

function esc(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }

function log(level, title, detail) {
  const body = $('log-body');
  const ts = new Date().toLocaleTimeString('es-ES', { hour12: false });
  const item = document.createElement('div');
  item.className = 'log-item';
  item.innerHTML = `<div class="log-dot ${level}"></div><div class="log-text"><b>${esc(title)}</b>${detail ? ' — ' + esc(detail) : ''}</div><div class="log-time">${ts}</div>`;
  body.appendChild(item);
  body.scrollTop = body.scrollHeight;
}

function setBadge(cls, text) {
  const badge = $('status-badge');
  badge.className = 'status-badge' + (cls ? ' ' + cls : '');
  $('status-text').textContent = text;
}

function updatePipeline(estado) {
  const idx = STATE_ORDER.indexOf(estado);
  for (let i = 0; i <= 4; i++) {
    const step = $(`step-${i}`), line = $(`line-${i}`);
    step.classList.remove('done', 'active', 'error');
    if (line) line.style.background = '';
    if (i < idx || estado === 'COMPLETED') { step.classList.add('done'); if (line) line.style.background = 'var(--accent)'; }
    else if (i === idx) step.classList.add('active');
  }
  const map = {
    PENDING: ['pending', 'Preparando'],
    FACE_DETECTION: ['active', 'Detectando caras'],
    AGE_DETECTION: ['active', 'Analizando edades'],
    PIXELATION: ['active', 'Protegiendo'],
    COMPLETED: ['completed', 'Completado'],
  };
  const [cls, txt] = map[estado];
  setBadge(cls, txt);
  const proc = {
    PENDING: 'Esperando a los modelos...', FACE_DETECTION: 'Detectando caras...',
    AGE_DETECTION: 'Analizando edades...', PIXELATION: 'Aplicando pixelado...', COMPLETED: 'Listo',
  };
  $('proc-msg').textContent = proc[estado];
}

function syncCanvas() {
  const img = $('preview-img'), canvas = $('bbox-canvas');
  canvas.width = img.offsetWidth;
  canvas.height = img.offsetHeight;
}

function drawBoxes() {
  const img = $('preview-img'), canvas = $('bbox-canvas');
  if (!img.naturalWidth) return;
  syncCanvas();
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const s = canvas.width / img.naturalWidth;
  for (const f of faces) {
    const x = f.x * s, y = f.y * s, w = f.w * s, h = f.h * s;
    const color = f.es_menor === true ? '#F43F5E' : f.es_menor === false ? '#10B981' : '#F59E0B';
    ctx.strokeStyle = color; ctx.lineWidth = 2;
    ctx.shadowColor = color; ctx.shadowBlur = 6;
    ctx.strokeRect(x, y, w, h);
    ctx.shadowBlur = 0;
    const label = f.es_menor === true ? `Menor #${f.num_cara}` : f.es_menor === false ? `Adulto #${f.num_cara}` : `Persona #${f.num_cara}`;
    ctx.font = '600 11px Inter, system-ui, sans-serif';
    const tw = ctx.measureText(label).width;
    const ly = y > 20 ? y - 20 : y + h + 2;
    ctx.fillStyle = color + 'CC'; ctx.fillRect(x, ly, tw + 10, 18);
    ctx.fillStyle = '#fff'; ctx.fillText(label, x + 5, ly + 13);
  }
}
window.addEventListener('resize', drawBoxes);

function renderFaces() {
  const scroll = $('faces-scroll');
  if (!faces.length) {
    scroll.innerHTML = `<div class="faces-empty"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg><p>${busy ? 'Analizando imagen...' : 'Carga una imagen para iniciar el análisis automático de personas'}</p></div>`;
    return;
  }
  scroll.innerHTML = '';
  for (const f of faces) {
    const cls = f.es_menor === true ? 'minor' : f.es_menor === false ? 'adult' : 'pending-face';
    const verdict = f.es_menor === true ? 'Menor de edad' : f.es_menor === false ? 'Adulto' : 'Analizando...';
    const icon = f.es_menor === true
      ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
      : f.es_menor === false
        ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>'
        : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>';
    const card = document.createElement('div');
    card.className = `face-card ${cls}`;
    card.innerHTML = `${f.thumb ? `<img class="face-thumb" src="${f.thumb}" alt="Cara ${f.num_cara}" />` : '<div class="face-thumb-ph"></div>'}
      <div class="face-info">
        <div class="face-num">Persona #${f.num_cara}</div>
        <div class="face-verdict ${cls}">${verdict}</div>
        ${f.prob != null ? `<div class="face-conf">P(menor) ${(f.prob * 100).toFixed(1)}% · umbral ${CFG.minorThreshold * 100}%</div>` : ''}
      </div>
      <div class="face-icon ${cls}">${icon}</div>`;
    scroll.appendChild(card);
  }
}

function updateMetrics(t) {
  const fmt = v => `${Math.round(v)}ms`;
  const pct = v => Math.max(3, Math.round(v / t.total * 100));
  const menores = faces.filter(f => f.es_menor).length;
  $('m-total').textContent = faces.length;
  $('m-menores').textContent = menores;
  $('m-adultos').textContent = faces.length - menores;
  $('val-total').textContent = fmt(t.total);
  $('val-faces').textContent = fmt(t.det);
  $('val-age').textContent = fmt(t.age);
  $('val-pix').textContent = fmt(t.pix);
  setTimeout(() => {
    $('bar-total').style.width = '100%';
    $('bar-faces').style.width = pct(t.det) + '%';
    $('bar-age').style.width = pct(t.age) + '%';
    $('bar-pix').style.width = pct(t.pix) + '%';
  }, 100);
  const chip = $('conf-chip');
  if (faces.length) {
    const p = Math.round(faces.reduce((a, f) => a + f.escore, 0) / faces.length * 100);
    const color = p >= 70 ? 'var(--green)' : p >= 50 ? 'var(--amber)' : 'var(--red)';
    chip.style.display = 'flex';
    $('conf-val').textContent = p + '%';
    $('conf-val').style.color = color;
    $('conf-bar').style.background = color;
    setTimeout(() => { $('conf-bar').style.width = p + '%'; }, 150);
  } else {
    chip.style.display = 'none';
  }
  $('summary-block').classList.add('visible');
  $('metrics-block').classList.add('visible');
}

function resetView() {
  faces = [];
  if (resultUrl) URL.revokeObjectURL(resultUrl);
  resultUrl = null;
  $('result-frame').classList.remove('visible');
  $('image-viewport').classList.remove('visible');
  $('image-viewport').style.display = '';
  $('summary-block').classList.remove('visible');
  $('metrics-block').classList.remove('visible');
  $('conf-chip').style.display = 'none';
  $('conf-bar').style.width = '0%';
  $('proc-spinner').style.display = '';
  ['bar-total', 'bar-faces', 'bar-age', 'bar-pix'].forEach(id => { $(id).style.width = '0%'; });
}

function resetApp() {
  if (busy) return;
  resetView();
  renderFaces();
  $('upload-zone').style.display = '';
  $('image-meta').textContent = '';
  $('file-input').value = '';
  for (let i = 0; i <= 4; i++) {
    $(`step-${i}`).classList.remove('done', 'active', 'error');
    const l = $(`line-${i}`); if (l) l.style.background = '';
  }
  setBadge(sessions ? '' : 'pending', sessions ? 'En espera' : 'Cargando modelos');
  log('info', 'Nueva sesión', 'Listo para analizar otra imagen');
}

// ══════════════════════════════════════════════════════════════
//  Pipeline completo
// ══════════════════════════════════════════════════════════════
async function processFile(file) {
  if (busy) return;
  if (!file || !/^image\/(jpeg|png|webp)$/.test(file.type)) {
    log('error', 'Archivo no válido', 'Selecciona una imagen JPG, PNG o WEBP');
    return;
  }
  busy = true;
  resetView();
  renderFaces();

  try {
    const bmp = await createImageBitmap(file); // aplica la orientación EXIF
    const scale = Math.min(1, CFG.maxSide / Math.max(bmp.width, bmp.height));
    const W = Math.round(bmp.width * scale), H = Math.round(bmp.height * scale);
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(bmp, 0, 0, W, H);
    bmp.close();

    $('upload-zone').style.display = 'none';
    $('image-meta').textContent = file.name;
    $('image-viewport').classList.add('visible');
    const preview = $('preview-img');
    preview.onload = drawBoxes;
    preview.src = canvas.toDataURL('image/jpeg', 0.9);
    log('info', 'Imagen cargada', `${file.name} · ${W}×${H}`);

    updatePipeline('PENDING');
    if (!sessions) log('info', 'Esperando a los modelos', 'Se están descargando');
    await ready;

    const t0 = performance.now();
    updatePipeline('FACE_DETECTION');
    await nextFrame();
    faces = await detectFaces(ctx, W, H);
    const t1 = performance.now();
    log('info', `${faces.length} persona${faces.length === 1 ? '' : 's'} detectada${faces.length === 1 ? '' : 's'}`, `${Math.round(t1 - t0)} ms`);
    renderFaces();
    drawBoxes();

    if (faces.length) {
      updatePipeline('AGE_DETECTION');
      await nextFrame();
      await classifyFaces(canvas, faces, W, H);
      for (const f of faces) {
        log(f.es_menor ? 'warn' : 'info', `Persona #${f.num_cara}: ${f.es_menor ? 'menor detectado' : 'adulto'}`,
            `P(menor) ${(f.prob * 100).toFixed(0)}%`);
      }
      renderFaces();
      drawBoxes();
    }
    const t2 = performance.now();

    updatePipeline('PIXELATION');
    await nextFrame();
    const menores = faces.filter(f => f.es_menor);
    for (const f of menores) pixelateRegion(ctx, W, H, f);
    const blob = await new Promise(r => canvas.toBlob(r, 'image/jpeg', 0.92));
    const t3 = performance.now();

    resultUrl = URL.createObjectURL(blob);
    $('image-viewport').style.display = 'none';
    $('result-img').src = resultUrl;
    $('result-frame').classList.add('visible');
    $('image-meta').textContent = 'Imagen protegida';
    updatePipeline('COMPLETED');
    updateMetrics({ total: t3 - t0, det: t1 - t0, age: t2 - t1, pix: t3 - t2 });
    log('success', 'Proceso completado',
        menores.length ? `${menores.length} cara${menores.length > 1 ? 's' : ''} pixelada${menores.length > 1 ? 's' : ''}` : 'No hay menores que proteger');
  } catch (err) {
    console.error(err);
    setBadge('error', 'Error');
    $('proc-spinner').style.display = 'none';
    $('proc-msg').textContent = 'No se pudo procesar la imagen';
    log('error', 'Error al procesar la imagen', err.message || String(err));
  } finally {
    busy = false;
  }
}

async function useExample(name) {
  try {
    const r = await fetch(`ejemplos/${name}`);
    const blob = await r.blob();
    processFile(new File([blob], name, { type: 'image/jpeg' }));
  } catch (err) {
    log('error', 'No se pudo cargar el ejemplo', err.message);
  }
}

function downloadResult() {
  if (!resultUrl) return;
  const a = document.createElement('a');
  a.href = resultUrl;
  a.download = 'imagen-protegida.jpg';
  a.click();
}

// ── Eventos ──
const zone = $('upload-zone');
zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag-over'); });
zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
zone.addEventListener('drop', e => { e.preventDefault(); zone.classList.remove('drag-over'); processFile(e.dataTransfer.files[0]); });
zone.addEventListener('click', e => {
  if (e.target.closest('#examples, #privacy-note, #file-input')) return;
  $('file-input').click();
});
$('file-input').addEventListener('change', e => processFile(e.target.files[0]));
document.querySelectorAll('[data-example]').forEach(b =>
  b.addEventListener('click', e => { e.stopPropagation(); useExample(b.dataset.example); }));
$('download-btn').addEventListener('click', downloadResult);
$('reset-btn').addEventListener('click', resetApp);
$('log-header').addEventListener('click', () => {
  $('log-body').classList.toggle('collapsed');
  $('log-chevron').classList.toggle('open');
});

renderFaces();
