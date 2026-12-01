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
  const total = 12.4e6 + 21.8e6;
  let loaded = 0;
  const onBytes = n => {
    loaded += n;
    const pct = Math.min(99, Math.round(loaded / total * 100));
    $('model-bar').style.width = pct + '%';
    $('model-pct').textContent = `${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(0)} MB`;
    $('status-text').textContent = `Cargando modelos ${pct}%`;
  };
  log('info', `Descargando modelos (${(total / 1e6).toFixed(0)} MB)`);
  const [faceBytes, ageBytes] = await Promise.all([
    fetchWithProgress(MODELS.face, onBytes),
    fetchWithProgress(MODELS.age, onBytes),
  ]);
  $('model-bar').style.width = '100%';
  $('model-label').textContent = 'Preparando modelos';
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
  if (!busy) setStatus('ok', 'Listo');
  $('model-load').hidden = true;
  const threads = ort.env.wasm.numThreads;
  log('success', `Modelos listos · WebAssembly · ${threads} hilo${threads > 1 ? 's' : ''}`);
  return s;
}).catch(err => {
  setStatus('err', 'Error al cargar');
  $('model-label').textContent = 'No se pudieron cargar los modelos';
  log('error', `No se pudieron cargar los modelos: ${err.message}`);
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
let faces = [], resultUrl = null, busy = false, imgW = 0, imgH = 0;

function log(level, text) {
  const list = $('log');
  const row = document.createElement('div');
  const time = document.createElement('time');
  time.textContent = new Date().toLocaleTimeString('es-ES', { hour12: false });
  const msg = document.createElement('span');
  msg.className = level;
  msg.textContent = text;
  row.append(time, msg);
  list.appendChild(row);
  list.scrollTop = list.scrollHeight;
}

function setStatus(kind, text) {
  $('status').className = `pill ${kind}`;
  $('status-text').textContent = text;
}

const STEP_TEXT = ['Preparando', 'Detectando caras', 'Estimando edades', 'Pixelando menores', 'Completado'];
function setStep(i) {
  document.querySelectorAll('#steps li').forEach(li => {
    const n = +li.dataset.step;
    li.classList.toggle('done', n < i || i === 4);
    li.classList.toggle('active', n === i && i !== 4);
  });
  if (i < 0) return;
  setStatus(i === 4 ? 'ok' : 'busy', STEP_TEXT[i]);
  setStageMsg(i === 4 ? null : `${STEP_TEXT[i]}…`);
}

function setStageMsg(text, doneText) {
  const el = $('stage-msg');
  el.replaceChildren();
  if (text) {
    const s = document.createElement('span'); s.className = 'spin';
    const t = document.createElement('span'); t.textContent = text;
    el.append(s, t);
  } else if (doneText) {
    el.insertAdjacentHTML('beforeend', '<svg class="ok" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>');
    const t = document.createElement('span'); t.innerHTML = doneText;
    el.append(t);
  }
}

// ── Encaje de la imagen en el visor ──
function fitFrame() {
  if (!imgW) return;
  const area = $('stage-area');
  const pad = parseFloat(getComputedStyle(area).paddingLeft) * 2;
  const maxW = area.clientWidth - pad;
  const maxH = Math.max(280, Math.min(area.clientHeight - pad, window.innerHeight * 0.72));
  const s = Math.min(maxW / imgW, maxH / imgH);
  const frame = $('frame');
  frame.style.width = `${Math.floor(imgW * s)}px`;
  frame.style.height = `${Math.floor(imgH * s)}px`;
}
window.addEventListener('resize', fitFrame);

// ── Cajas de detección ──
function renderBoxes() {
  const box = $('boxes');
  box.replaceChildren();
  faces.forEach((f, i) => {
    const cls = f.es_menor == null ? 'pending' : f.es_menor ? 'minor' : 'adult';
    const d = document.createElement('div');
    d.className = `fbox ${cls}`;
    Object.assign(d.style, {
      left: `${f.x / imgW * 100}%`, top: `${f.y / imgH * 100}%`,
      width: `${f.w / imgW * 100}%`, height: `${f.h / imgH * 100}%`,
      animationDelay: `${i * 60}ms`,
    });
    const label = document.createElement('span');
    label.textContent = f.es_menor == null ? `#${f.num_cara}` : `${f.es_menor ? 'Menor' : 'Adulto'} #${f.num_cara}`;
    d.appendChild(label);
    box.appendChild(d);
  });
}

// ── Panel de resultados ──
function renderSide() {
  const known = faces.filter(f => f.es_menor != null);
  const minors = known.filter(f => f.es_menor).length;
  $('s-total').textContent = faces.length || (busy ? '…' : '—');
  $('s-minors').textContent = known.length ? minors : (busy ? '…' : '—');
  $('s-adults').textContent = known.length ? known.length - minors : (busy ? '…' : '—');

  const list = $('faces');
  if (!faces.length) {
    list.innerHTML = `<div class="empty">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
      <span>${busy ? 'Buscando caras…' : imgW ? 'No se ha detectado ninguna cara' : 'Las personas detectadas aparecerán aquí'}</span></div>`;
    return;
  }
  list.replaceChildren();
  faces.forEach((f, i) => {
    const cls = f.es_menor == null ? 'pending' : f.es_menor ? 'minor' : 'adult';
    const card = document.createElement('div');
    card.className = 'face';
    card.style.animationDelay = `${i * 50}ms`;
    const thumb = f.thumb ? `<img src="${f.thumb}" alt="Cara ${f.num_cara}" />` : '<div class="ph"></div>';
    const chip = { pending: 'Analizando', minor: 'Menor', adult: 'Adulto' }[cls];
    const prob = f.prob != null ? f.prob * 100 : 0;
    card.innerHTML = `${thumb}
      <div>
        <div class="face-row"><span class="face-name">Persona ${String(f.num_cara).padStart(2, '0')}</span><span class="chip ${cls}">${chip}</span></div>
        <div class="prob ${cls}" title="Probabilidad de ser menor; la marca blanca es el umbral (${CFG.minorThreshold * 100}%)">
          <i style="width:0"></i><em style="left:${CFG.minorThreshold * 100}%"></em>
        </div>
        <div class="prob-l"><span>P(menor) <b>${f.prob != null ? prob.toFixed(1) + '%' : '—'}</b></span><span>umbral ${CFG.minorThreshold * 100}%</span></div>
      </div>`;
    list.appendChild(card);
    if (f.prob != null) requestAnimationFrame(() => { card.querySelector('.prob i').style.width = `${prob}%`; });
  });
}

function renderTiming(t) {
  const ms = v => `${Math.round(v)} ms`;
  $('t-total').textContent = t ? ms(t.total) : '—';
  $('l-det').textContent = t ? ms(t.det) : '—';
  $('l-age').textContent = t ? ms(t.age) : '—';
  $('l-pix').textContent = t ? ms(t.pix) : '—';
  for (const k of ['det', 'age', 'pix']) $(`t-${k}`).style.width = t ? `${Math.max(2, t[k] / t.total * 100)}%` : '0';
}

// ── Comparador antes/después ──
function setSplit(v) { $('frame').style.setProperty('--split', `${v}%`); }
$('cmp-range').addEventListener('input', e => setSplit(e.target.value));

function animateSplit(to) {
  const start = performance.now(), from = 100;
  const step = now => {
    const k = Math.min(1, (now - start) / 900);
    const e = 1 - Math.pow(1 - k, 3);
    setSplit(from + (to - from) * e);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function showStage() {
  $('drop').style.display = 'none';
  $('stage').classList.add('on');
}

function resetUI() {
  faces = [];
  imgW = imgH = 0;
  if (resultUrl) URL.revokeObjectURL(resultUrl);
  resultUrl = null;
  $('stage').classList.remove('on');
  $('drop').style.display = '';
  $('frame').classList.remove('compare');
  $('img-after').removeAttribute('src');
  $('img-before').removeAttribute('src');
  setSplit(100);
  $('result-actions').classList.remove('on');
  $('boxes').replaceChildren();
  $('file-input').value = '';
  setStep(-1);
  setStatus(sessions ? 'ok' : 'loading', sessions ? 'Listo' : 'Cargando modelos');
  renderSide();
  renderTiming(null);
}

// ══════════════════════════════════════════════════════════════
//  Pipeline completo
// ══════════════════════════════════════════════════════════════
async function processFile(file) {
  if (busy) return;
  if (!file || !/^image\/(jpeg|png|webp)$/.test(file.type)) {
    log('error', 'Archivo no válido: usa JPG, PNG o WEBP');
    setStatus('err', 'Formato no válido');
    return;
  }
  busy = true;
  faces = [];
  renderTiming(null);

  try {
    const bmp = await createImageBitmap(file); // aplica la orientación EXIF
    const scale = Math.min(1, CFG.maxSide / Math.max(bmp.width, bmp.height));
    const W = Math.round(bmp.width * scale), H = Math.round(bmp.height * scale);
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(bmp, 0, 0, W, H);
    bmp.close();

    imgW = W; imgH = H;
    $('img-before').src = canvas.toDataURL('image/jpeg', 0.92);
    showStage();
    fitFrame();
    $('scan').classList.add('on');
    renderSide();
    log('info', `Imagen cargada: ${file.name} (${W}×${H})`);

    setStep(0);
    if (!sessions) setStageMsg('Esperando a que terminen de cargar los modelos…');
    await ready;

    const t0 = performance.now();
    setStep(1);
    await nextFrame();
    faces = await detectFaces(ctx, W, H);
    const t1 = performance.now();
    log('info', `${faces.length} cara${faces.length === 1 ? '' : 's'} detectada${faces.length === 1 ? '' : 's'} (${Math.round(t1 - t0)} ms)`);
    renderBoxes();
    renderSide();

    if (faces.length) {
      setStep(2);
      await nextFrame();
      await classifyFaces(canvas, faces, W, H);
      for (const f of faces) {
        log(f.es_menor ? 'warn' : 'info', `Persona ${f.num_cara}: ${f.es_menor ? 'menor' : 'adulto'} · P(menor) ${(f.prob * 100).toFixed(1)}%`);
      }
      renderBoxes();
      renderSide();
    }
    const t2 = performance.now();

    setStep(3);
    await nextFrame();
    const minors = faces.filter(f => f.es_menor);
    for (const f of minors) pixelateRegion(ctx, W, H, f);
    const blob = await new Promise(r => canvas.toBlob(r, 'image/jpeg', 0.92));
    const t3 = performance.now();

    resultUrl = URL.createObjectURL(blob);
    await new Promise(res => { $('img-after').onload = res; $('img-after').src = resultUrl; });
    $('scan').classList.remove('on');
    setStep(4);
    renderTiming({ total: t3 - t0, det: t1 - t0, age: t2 - t1, pix: t3 - t2 });
    $('result-actions').classList.add('on');

    const n = minors.length;
    if (n) {
      $('frame').classList.add('compare');
      $('cmp-range').value = 50;
      animateSplit(50);
      setStageMsg(null, `<b>${n} menor${n > 1 ? 'es' : ''} protegido${n > 1 ? 's' : ''}</b> · arrastra para comparar`);
    } else {
      setSplit(0);
      setStageMsg(null, faces.length ? '<b>No hay menores</b> · la imagen no necesita cambios' : '<b>No se han detectado caras</b>');
    }
    log('success', `Completado en ${Math.round(t3 - t0)} ms · ${n} cara${n === 1 ? '' : 's'} pixelada${n === 1 ? '' : 's'}`);
  } catch (err) {
    console.error(err);
    $('scan').classList.remove('on');
    setStatus('err', 'Error');
    setStageMsg(null, '<b>No se pudo procesar la imagen</b>');
    $('result-actions').classList.add('on');
    log('error', `Error: ${err.message || err}`);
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
    log('error', `No se pudo cargar el ejemplo: ${err.message}`);
  }
}

// ── Eventos ──
const drop = $('drop');
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', e => { e.preventDefault(); drop.classList.remove('over'); processFile(e.dataTransfer.files[0]); });
drop.addEventListener('click', e => {
  if (e.target.closest('.ex, #file-input')) return;
  $('file-input').click();
});
$('file-input').addEventListener('change', e => processFile(e.target.files[0]));
document.querySelectorAll('[data-example]').forEach(b =>
  b.addEventListener('click', e => { e.stopPropagation(); useExample(b.dataset.example); }));
$('btn-reset').addEventListener('click', () => { if (!busy) resetUI(); });
$('btn-download').addEventListener('click', () => {
  if (!resultUrl) return;
  const a = document.createElement('a');
  a.href = resultUrl; a.download = 'imagen-protegida.jpg'; a.click();
});
$('toggle-boxes').addEventListener('change', e => $('boxes').classList.toggle('hide', !e.target.checked));

// Animaciones de entrada al hacer scroll
const io = new IntersectionObserver(entries => entries.forEach(en => {
  if (en.isIntersecting) { en.target.classList.add('in'); io.unobserve(en.target); }
}), { threshold: 0.12 });
document.querySelectorAll('.reveal').forEach(el => io.observe(el));

renderSide();
