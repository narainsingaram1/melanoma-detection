/* In-browser inference for the melanoma demo.
 * Mirrors the training pipeline (experiments/train_multi.py, src/multi_site.py):
 *   decode -> crop a black circular frame -> PIL-equivalent bilinear resize to 384x384 -> ImageNet normalize
 *   -> ONNX graph (resize to 288, calibrated probs, out-of-distribution score, per-class Grad-CAM at 9x9)
 *   -> ReLU, OpenCV-equivalent bilinear upsample to 384, min-max normalize, inferno colormap.
 * The ONNX graph is built and checked against PyTorch by scripts/build_web_next.py. */
'use strict';

const ORT_VERSION = '1.22.0';
const SIZE = 384;   // prepared image
const CAM = 9;      // Grad-CAM grid
const MAX_BYTES = 10 * 1024 * 1024;
const MAX_PIXELS = 40_000_000;
const CLASS_NAMES = {
  akiec: 'Actinic Keratoses', bcc: 'Basal Cell Carcinoma', bkl: 'Benign Keratosis',
  df: 'Dermatofibroma', mel: 'Melanoma', nv: 'Melanocytic Nevi', vasc: 'Vascular Lesions',
};
const RISK = { mel: 'malignant', bcc: 'malignant', akiec: 'pre-malignant', bkl: 'benign', df: 'benign', nv: 'benign', vasc: 'benign' };
const RISK_LABEL = { malignant: 'Malignant class', 'pre-malignant': 'Pre-malignant class', benign: 'Benign class' };
const SAMPLES = ['akiec_ISIC_0024511', 'bcc_ISIC_0024345', 'bkl_ISIC_0024336', 'df_ISIC_0024994',
  'mel_ISIC_0024367', 'nv_ISIC_0024306', 'vasc_ISIC_0024669'];

const $ = (id) => document.getElementById(id);
const state = { session: null, meta: null, lut: null, conformal: null, bitmap: null, busy: false,
  pool: null, truth: null, tally: { right: 0, total: 0 }, lastRandom: null };

/* ---------- Tabs ---------- */
document.querySelectorAll('.tabs button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tabs button').forEach((b) => b.setAttribute('aria-selected', String(b === btn)));
    document.querySelectorAll('.panel').forEach((p) => { p.hidden = p.id !== 'tab-' + btn.dataset.tab; });
  });
});

/* ---------- Static content ---------- */
$('classRef').innerHTML = ['mel', 'bcc', 'akiec', 'bkl', 'df', 'nv', 'vasc'].map((c) =>
  `<li><span class="mx-dot risk-${RISK[c]}"></span><span class="mx-cls">${CLASS_NAMES[c]}</span>` +
  `<span class="mx-code">${c}</span><span class="mx-risk">${RISK_LABEL[RISK[c]].replace(' class', '')}</span></li>`).join('');

$('samples').innerHTML = SAMPLES.map((s) =>
  `<button type="button" data-src="samples/${s}.jpg" title="${CLASS_NAMES[s.split('_')[0]]} (test image)">` +
  `<img src="samples/${s}.jpg" alt="${CLASS_NAMES[s.split('_')[0]]} sample" loading="lazy"></button>`).join('');

/* ---------- Random held-out test image (pool built by scripts/build_web_next.py) ---------- */
fetch('data/test_pool.json?v=2').then((r) => r.json()).then((pool) => {
  const byClass = pool.classes.map(() => []);
  for (const [id, k] of pool.images) byClass[k].push(id);
  state.pool = { classes: pool.classes, byClass, n: pool.images.length };
  $('randomClass').insertAdjacentHTML('beforeend', pool.classes.map((c, k) =>
    `<option value="${k}">${CLASS_NAMES[c]} (${byClass[k].length})</option>`).join(''));
  $('randomHint').textContent = `Draws from all ${pool.images.length.toLocaleString()} held-out test images, ` +
    'which the model never saw in training. "Any class" gives each class equal odds';
  $('random').disabled = false;
}).catch(() => { $('random').hidden = $('randomClass').hidden = true; $('randomHint').textContent = 'Random test images are unavailable.'; });

$('random').addEventListener('click', async () => {
  const p = state.pool;
  if (!p || state.busy) return;
  const sel = $('randomClass').value;
  // Any class: pick the class uniformly first, so rare classes show up instead of ~67% nevi
  const k = sel === '' ? Math.floor(Math.random() * p.classes.length) : Number(sel);
  const ids = p.byClass[k];
  let id = ids[Math.floor(Math.random() * ids.length)];
  if (id === state.lastRandom && ids.length > 1) id = ids[(ids.indexOf(id) + 1) % ids.length];
  state.lastRandom = id;
  clearActiveSample();
  const btn = $('random'); btn.disabled = true;
  try {
    const blob = await fetch(`test/${id}.webp`).then((r) => { if (!r.ok) throw new Error(r.status); return r.blob(); });
    await setImageFromBlob(blob, { auto: true, truth: { id, cls: p.classes[k], counted: true, prepared: true } });
  } catch (e) {
    showNote('Could not load the test image', `${id} failed to download. Try again.`, true);
  } finally { btn.disabled = false; }
});

fetch('data/results.html?v=2').then((r) => r.text()).then((html) => { $('resultsBody').innerHTML = html; })
  .catch(() => { $('resultsBody').textContent = 'Could not load results.'; });

/* ---------- Model loading ---------- */
async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length; onProgress(Math.min(got / total, 1));
  }
  const out = new Uint8Array(got); let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

async function loadModel() {
  const btn = $('analyze'), bar = $('progressBar'), prog = $('progress');
  prog.hidden = false;
  try {
    if (typeof ort === 'undefined') throw new Error('ONNX Runtime failed to load (check your connection or ad blocker)');
    ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    const [meta, conformal, lut, bytes] = await Promise.all([
      fetch('data/model.json?v=2').then((r) => r.json()),
      fetch('data/conformal.json?v=2').then((r) => r.json()).catch(() => null),
      fetch('data/inferno.json?v=2').then((r) => r.json()),
      fetchWithProgress('model/lesion.onnx?v=2', (f) => {
        bar.style.width = `${Math.round(f * 100)}%`;
        btn.textContent = `Loading model… ${Math.round(f * 100)}%`;
      }),
    ]);
    btn.textContent = 'Preparing model…';
    state.session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    state.meta = meta; state.lut = lut; state.conformal = conformal;
    $('meta').textContent = `${meta.model} · runs in your browser (ONNX Runtime Web)`;
    prog.hidden = true;
    btn.textContent = 'Analyze image';
    btn.disabled = !state.bitmap;
    if (state.bitmap) analyze();
  } catch (err) {
    console.error(err);
    prog.hidden = true;
    btn.textContent = 'Model failed to load';
    showNote('The model could not be loaded',
      `${escapeHtml(err.message || String(err))}. Reload the page to try again. A recent desktop or mobile browser is required.`, true);
  }
}

/* ---------- Image input ---------- */
async function setImageFromBlob(blob, { auto = false, truth = null } = {}) {
  state.truth = truth;
  if (!blob || !blob.type.startsWith('image/')) return showNote('Unsupported file', 'Choose a JPEG, PNG or WebP image.', true);
  if (blob.size > MAX_BYTES) return showNote('Image too large', 'Upload an image under 10 MB.', true);
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image', premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
  } catch (e) {
    return showNote('Could not read this image', 'The file may be corrupt or in a format this browser cannot decode.', true);
  }
  if (bitmap.width * bitmap.height > MAX_PIXELS) return showNote('Image too large', 'Upload a photo under 40 megapixels.', true);
  if (state.bitmap) state.bitmap.close();
  state.bitmap = bitmap;
  const prev = $('preview');
  if (prev.src.startsWith('blob:')) URL.revokeObjectURL(prev.src);
  prev.src = URL.createObjectURL(blob);
  prev.hidden = false; $('dropEmpty').hidden = true;
  $('analyze').disabled = !state.session;
  if (auto && state.session) analyze();
  else if (!state.session) showNote('Loading the model', 'The image will be analyzed as soon as the model has loaded.');
}

$('file').addEventListener('change', (e) => {
  clearActiveSample();
  setImageFromBlob(e.target.files[0], { auto: true });
  e.target.value = '';
});
const drop = $('drop');
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file').click(); } });
['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('is-over'); }));
['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, () => drop.classList.remove('is-over')));
drop.addEventListener('drop', (e) => {
  e.preventDefault();
  clearActiveSample();
  setImageFromBlob(e.dataTransfer.files[0], { auto: true });
});
window.addEventListener('paste', (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith('image/'));
  if (item) { clearActiveSample(); setImageFromBlob(item.getAsFile(), { auto: true }); }
});
$('samples').addEventListener('click', async (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  clearActiveSample(); b.classList.add('is-active');
  const blob = await fetch(b.dataset.src).then((r) => r.blob());
  const [cls, ...rest] = b.dataset.src.split('/').pop().replace('.jpg', '').split('_');
  setImageFromBlob(blob, { auto: true, truth: { id: rest.join('_'), cls } });
});
function clearActiveSample() { document.querySelectorAll('.samples button').forEach((x) => x.classList.remove('is-active')); }
$('analyze').addEventListener('click', () => analyze());

/* ---------- Preprocessing: port of Pillow's resample (BILINEAR, 8-bit fixed point) ---------- */
const PRECISION_BITS = 32 - 8 - 2;
function coeffs(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = 1.0 * filterscale;
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kk = new Float64Array(outSize * ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const ss = 1.0 / filterscale;
    let xmin = Math.trunc(center - support + 0.5); if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5); if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0;
    const k = new Float64Array(ksize);
    for (let x = 0; x < xmax; x++) {
      const t = Math.abs((x + xmin - center + 0.5) * ss);
      const w = t < 1 ? 1 - t : 0;
      k[x] = w; ww += w;
    }
    for (let x = 0; x < xmax; x++) {
      const v = ww !== 0 ? k[x] / ww : k[x];
      // normalize_coeffs_8bpc
      kk[xx * ksize + x] = v < 0 ? Math.trunc(-0.5 + v * (1 << PRECISION_BITS)) : Math.trunc(0.5 + v * (1 << PRECISION_BITS));
    }
    bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
  }
  return { ksize, bounds, kk };
}
const clip8 = (ss) => { const v = Math.floor(ss / (1 << PRECISION_BITS)); return v < 0 ? 0 : v > 255 ? 255 : v; };

function resizeRGB(src, w, h, ow, oh) {
  // src: RGBA Uint8ClampedArray. Horizontal pass then vertical pass, each rounded to 8 bits (as Pillow does).
  let cur = src, cw = w, stride = 4;
  if (ow !== w) {
    const { ksize, bounds, kk } = coeffs(w, ow);
    const out = new Uint8ClampedArray(ow * h * 3);
    for (let y = 0; y < h; y++) {
      for (let xx = 0; xx < ow; xx++) {
        const xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1];
        for (let c = 0; c < 3; c++) {
          let ss = 1 << (PRECISION_BITS - 1);
          for (let x = 0; x < xmax; x++) ss += cur[(y * cw + x + xmin) * stride + c] * kk[xx * ksize + x];
          out[(y * ow + xx) * 3 + c] = clip8(ss);
        }
      }
    }
    cur = out; cw = ow; stride = 3;
  }
  if (oh !== h) {
    const { ksize, bounds, kk } = coeffs(h, oh);
    const out = new Uint8ClampedArray(ow * oh * 3);
    for (let yy = 0; yy < oh; yy++) {
      const ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1];
      for (let x = 0; x < ow; x++) {
        for (let c = 0; c < 3; c++) {
          let ss = 1 << (PRECISION_BITS - 1);
          for (let y = 0; y < ymax; y++) ss += cur[((y + ymin) * cw + x) * stride + c] * kk[yy * ksize + y];
          out[(yy * ow + x) * 3 + c] = clip8(ss);
        }
      }
    }
    cur = out; stride = 3;
  }
  if (stride === 4) { // no resize needed: drop alpha
    const out = new Uint8ClampedArray(ow * oh * 3);
    for (let i = 0, j = 0; i < out.length; i += 3, j += 4) { out[i] = cur[j]; out[i + 1] = cur[j + 1]; out[i + 2] = cur[j + 2]; }
    cur = out;
  }
  return cur;
}

/* Port of dark_border_box in src/multi_site.py: the lit area of a photo that is a circle on black, else null. */
function median(a) { const v = Array.from(a).sort((x, y) => x - y), m = v.length >> 1; return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2; }
function roundHalfEven(x) { const f = Math.floor(x), d = x - f; return d < 0.5 ? f : d > 0.5 ? f + 1 : f + (f % 2); }
function darkBorderBox(rgba, w, h, dark = 30, minGain = 0.80) {
  const s = Math.max(1, Math.floor(Math.max(w, h) / 256));
  const gw = Math.max(1, Math.floor(w / s)), gh = Math.max(1, Math.floor(h / s));
  const luma = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < luma.length; i += 4) {   // Pillow's RGB -> L
    luma[i] = luma[i + 1] = luma[i + 2] = (rgba[i] * 19595 + rgba[i + 1] * 38470 + rgba[i + 2] * 7471 + 0x8000) >> 16;
  }
  const small = resizeRGB(luma, w, h, gw, gh), g = (y, x) => small[(y * gw + x) * 3];
  const c = Math.max(2, Math.floor(Math.min(gw, gh) / 20));
  const corner = (y0, x0) => {
    const v = [];
    for (let y = Math.max(0, y0); y < Math.min(gh, y0 + c); y++) for (let x = Math.max(0, x0); x < Math.min(gw, x0 + c); x++) v.push(g(y, x));
    return median(v);
  };
  if ([corner(0, 0), corner(0, gw - c), corner(gh - c, 0), corner(gh - c, gw - c)].filter((m) => m < dark).length < 3) return null;
  const rows = new Int32Array(gh), cols = new Int32Array(gw);
  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) if (g(y, x) > dark) { rows[y]++; cols[x]++; }
  const span = (n, len) => { let a = -1, b = -1; n.forEach((v, i) => { if (v / len > 0.05) { if (a < 0) a = i; b = i + 1; } }); return a < 0 ? null : [a, b]; };
  const ys = span(rows, gw), xs = span(cols, gh);
  if (!ys || !xs) return null;
  const frac = (ys[1] - ys[0]) * (xs[1] - xs[0]) / (gw * gh);
  if (frac > minGain || frac < 0.05) return null;
  const sx = w / gw, sy = h / gh;
  return [Math.trunc(xs[0] * sx), Math.trunc(ys[0] * sy), roundHalfEven(xs[1] * sx), roundHalfEven(ys[1] * sy)];
}
function cropRGBA(src, w, [x0, y0, x1, y1]) {
  const cw = x1 - x0, out = new Uint8ClampedArray(cw * (y1 - y0) * 4);
  for (let y = y0; y < y1; y++) out.set(src.subarray((y * w + x0) * 4, (y * w + x1) * 4), (y - y0) * cw * 4);
  return out;
}
/* Any photo -> the 384x384 RGB square the model was trained on. */
function prepare(rgba, w, h) {
  const box = darkBorderBox(rgba, w, h);
  if (!box) return { rgb: resizeRGB(rgba, w, h, SIZE, SIZE), box };
  return { rgb: resizeRGB(cropRGBA(rgba, w, box), box[2] - box[0], box[3] - box[1], SIZE, SIZE), box };
}

function bitmapPixels(bitmap) {
  const canvas = document.createElement('canvas');
  canvas.width = bitmap.width; canvas.height = bitmap.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  // Opaque backdrop for transparent PNGs (PIL convert('RGB') drops alpha; lesion photos have none)
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(bitmap, 0, 0);
  return ctx.getImageData(0, 0, canvas.width, canvas.height).data;
}

function toTensor(rgb, mean, std) {
  const n = SIZE * SIZE, data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      const v = Math.fround(rgb[i * 3 + c] / 255);
      data[c * n + i] = Math.fround(Math.fround(v - mean[c]) / std[c]);
    }
  }
  return new ort.Tensor('float32', data, [1, 3, SIZE, SIZE]);
}

/* ---------- Grad-CAM post-processing: ReLU -> cv2.resize INTER_LINEAR -> min-max ---------- */
function upsampleCam(cam) {
  const relu = cam.map((v) => (v > 0 ? v : 0));
  const out = new Float32Array(SIZE * SIZE), s = CAM / SIZE, last = CAM - 1;
  for (let y = 0; y < SIZE; y++) {
    const fy = (y + 0.5) * s - 0.5; let y0 = Math.floor(fy); let dy = fy - y0;
    if (y0 < 0) { y0 = 0; dy = 0; } if (y0 >= last) { y0 = last; dy = 0; }
    const y1 = Math.min(y0 + 1, last);
    for (let x = 0; x < SIZE; x++) {
      const fx = (x + 0.5) * s - 0.5; let x0 = Math.floor(fx); let dx = fx - x0;
      if (x0 < 0) { x0 = 0; dx = 0; } if (x0 >= last) { x0 = last; dx = 0; }
      const x1 = Math.min(x0 + 1, last);
      out[y * SIZE + x] = (1 - dy) * ((1 - dx) * relu[y0 * CAM + x0] + dx * relu[y0 * CAM + x1]) +
        dy * ((1 - dx) * relu[y1 * CAM + x0] + dx * relu[y1 * CAM + x1]);
    }
  }
  let mx = -Infinity;
  for (const v of out) if (v > mx) mx = v;
  if (mx > 0) {
    let mn = Infinity; for (const v of out) if (v < mn) mn = v;
    for (let i = 0; i < out.length; i++) out[i] -= mn;
    let m2 = -Infinity; for (const v of out) if (v > m2) m2 = v;
    if (m2 > 0) for (let i = 0; i < out.length; i++) out[i] /= m2;
  }
  return out;
}

/* ---------- Inference ---------- */
async function runModel(bitmap, prepared = false) {
  const t0 = performance.now();
  const px = bitmapPixels(bitmap);
  // Test-pool images are stored already prepared (384x384), so they are not cropped a second time
  const { rgb, box } = prepared ? { rgb: resizeRGB(px, bitmap.width, bitmap.height, SIZE, SIZE), box: null } : prepare(px, bitmap.width, bitmap.height);
  const feeds = { image: toTensor(rgb, state.meta.mean, state.meta.std) };
  const out = await state.session.run(feeds);
  const probs = Array.from(out.probs.data);
  const ood = out.ood.data[0];
  const top = probs.indexOf(Math.max(...probs));
  const cam = out.cam.data.slice(top * CAM * CAM, (top + 1) * CAM * CAM);
  return { rgb, box, probs, ood, top, cam, ms: performance.now() - t0 };
}

async function analyze() {
  if (!state.session || !state.bitmap || state.busy) return;
  state.busy = true;
  const btn = $('analyze');
  btn.disabled = true; btn.textContent = 'Analyzing…';
  try {
    const bmp = state.bitmap;
    const r = await runModel(bmp, Boolean(state.truth && state.truth.prepared));
    const m = state.meta, classes = m.classes;
    const tag = `${bmp.width}×${bmp.height} → 384×384${r.box ? ' (black frame cropped)' : ''} · T = ${m.temperature.toFixed(2)} · ` +
      `OOD ${r.ood.toFixed(2)} (limit ${m.ood_threshold}) · ${Math.round(r.ms)} ms`;
    if (!(r.ood <= m.ood_threshold)) {
      showNote('Too unusual to judge',
        (state.truth ? `This is a real test photo (ground truth: ${CLASS_NAMES[state.truth.cls]}) that the safety check wrongly turned away. `
          : 'This may not be a dermoscopy image, or it shows something the model rarely saw in training. ') +
        'No prediction is shown. That is not an all-clear: see a dermatologist about any concerning lesion.' +
        `<span class="mx-tag">${tag}</span>`);
      $('plate').innerHTML = '';
    } else {
      const t = state.truth;
      if (t && t.counted) {  // count each random draw once, even if re-analyzed
        t.counted = false;
        state.tally.total += 1; state.tally.right += Number(classes[r.top] === t.cls);
        const tri = triage(classes, r.probs);
        if (tri) {
          state.tally.inSet = (state.tally.inSet || 0) + Number(tri.set.includes(t.cls));
          if (RISK[t.cls] !== 'benign') {
            state.tally.mal = (state.tally.mal || 0) + 1;
            state.tally.malRef = (state.tally.malRef || 0) + Number(tri.refer);
          }
        }
        const { right, total, inSet, mal, malRef } = state.tally;
        $('tally').hidden = false;
        $('tally').textContent = `This session: top class right in ${right} of ${total} random draws ` +
          `(${Math.round(100 * right / total)}%)` + (tri ? `; true class in the set ${inSet} of ${total}` +
          (mal ? `; ${malRef} of ${mal} malignant lesions referred` : '') : '');
      }
      renderResult(classes, r, tag);
      renderPlate(r, classes[r.top]);
    }
    // Single-column layout: the result sits below the inputs, so bring it into view
    const res = $('result');
    if (res.getBoundingClientRect().bottom < 80) res.scrollIntoView({ block: 'start' });
    if (matchMedia('(max-width: 900px)').matches && res.getBoundingClientRect().top > innerHeight * 0.6) {
      window.scrollTo({ top: window.scrollY + res.getBoundingClientRect().top - 16, behavior: 'auto' });
    }
  } catch (err) {
    console.error(err);
    showNote('Analysis failed', escapeHtml(err.message || String(err)), true);
  } finally {
    state.busy = false;
    btn.disabled = false; btn.textContent = 'Analyze image';
  }
}

/* ---------- Rendering ---------- */
function escapeHtml(s) { return s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }

function showNote(title, body, isError = false) {
  $('result').innerHTML = `<div class="mx-card mx-note${isError ? ' is-error' : ''}"><div class="mx-note-title">${title}</div><p>${body}</p></div>`;
  $('plate').innerHTML = '';
}

/* Conformal prediction set (experiments/conformal_report.py): class c is in the set iff 1 - p_c <= q_c.
 * Refer whenever the set holds a malignant / pre-malignant class, or is empty (atypical image). */
function triage(classes, probs) {
  const cf = state.conformal;
  if (!cf) return null;
  const set = classes.filter((c, i) => 1 - probs[i] <= cf.thresholds[i] + 1e-12)
    .sort((a, b) => probs[classes.indexOf(b)] - probs[classes.indexOf(a)]);
  const refer = set.length === 0 || set.some((c) => cf.malignant.includes(c));
  return { set, refer };
}

function triageHtml(classes, probs) {
  const tri = triage(classes, probs), cf = state.conformal;
  if (!tri) return '';
  const chips = tri.set.length
    ? tri.set.map((c) => `<span class="mx-chip"><span class="mx-dot risk-${RISK[c]}"></span>${CLASS_NAMES[c]}</span>`).join('')
    : '<span class="mx-chip">Empty: unlike any class the model knows</span>';
  const pct = (x) => `${Math.round(100 * x)}%`;
  const verdict = tri.refer
    ? ['is-refer', 'Refer to a dermatologist', tri.set.length === 0
      ? 'No class is plausible enough to include, so the image is treated as atypical.'
      : 'A malignant or pre-malignant class cannot be ruled out.']
    : ['is-clear', 'Low risk under this model', 'Every plausible class is benign. This is a model output, not a diagnosis.'];
  return `
      <div class="mx-triage ${verdict[0]}">
        <div class="mx-kicker">Conformal triage</div>
        <div class="mx-verdict">${verdict[1]}</div>
        <p>${verdict[2]}</p>
        <div class="mx-chips" aria-label="Prediction set">${chips}</div>
        <p class="mx-fine">Prediction set: every class the model cannot rule out. If a lesion is malignant, its class is in
          the set about ${pct(1 - cf.alpha_malignant)} of the time or more (${pct(1 - cf.alpha)} for benign classes), but only for
          photos like those it was tuned on. On held-out photos from the same collection it flags
          ${pct(cf.test.mel_sensitivity)} of melanomas and clears ${pct(cf.test.benign_cleared)} of benign lesions. On photos from
          other sources it flags fewer: ${pct(cf.elsewhere.bcn.mel_sensitivity)} (Barcelona) and
          ${pct(cf.elsewhere.external.mel_sensitivity)} (collections it never saw).</p>
      </div>`;
}

function renderResult(classes, r, tag) {
  const ranked = classes.map((c, i) => [c, r.probs[i]]).sort((a, b) => b[1] - a[1]);
  const code = ranked[0][0];
  const rows = ranked.map(([c, p], i) =>
    `<li class="mx-row${i === 0 ? ' is-top' : ''}"><span class="mx-dot risk-${RISK[c]}"></span>` +
    `<span class="mx-cls">${CLASS_NAMES[c]}</span><span class="mx-code">${c}</span>` +
    `<span class="mx-track"><span class="mx-fill" style="width:${Math.max(p * 100, 0.5).toFixed(1)}%"></span></span>` +
    `<span class="mx-pct">${(p * 100).toFixed(1)}%</span></li>`).join('');
  const [[, p1], [c2, p2]] = ranked;
  const close = p1 - p2 < 0.10
    ? `<p class="mx-close">Close call: ${CLASS_NAMES[c2]} is ${((p1 - p2) * 100).toFixed(1)} points behind</p>` : '';
  $('result').innerHTML = `
    <div class="mx-card">
      <div class="mx-kicker">Most likely</div>
      <div class="mx-head"><div class="mx-title">${CLASS_NAMES[code]}</div><div class="mx-big">${(p1 * 100).toFixed(1)}%</div></div>
      <div class="mx-sub"><span class="mx-dot risk-${RISK[code]}"></span>${RISK_LABEL[RISK[code]]} · calibrated probability</div>${close}
${truthHtml(code)}${triageHtml(classes, r.probs)}
      <ol class="mx-list">${rows}</ol>
      <div class="mx-tag">${tag}</div>
    </div>`;
}

function truthHtml(pred) {
  const t = state.truth;
  if (!t) return '';
  const ok = pred === t.cls;
  return `<div class="mx-truth${ok ? '' : ' is-wrong'}"><span>${ok ? 'Correct' : 'Incorrect'}</span>` +
    `<span>Ground truth: <b>${CLASS_NAMES[t.cls]}</b></span><span class="mx-code">${t.id}</span></div>`;
}

function renderPlate(r, code) {
  const heat = upsampleCam(r.cam), lut = state.lut, n = SIZE * SIZE;
  const inp = new Uint8ClampedArray(n * 4), hm = new Uint8ClampedArray(n * 4), ov = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    const li = Math.trunc(255 * heat[i]) * 3;  // np.uint8(255 * heatmap) truncates
    for (let c = 0; c < 3; c++) {
      const a = r.rgb[i * 3 + c], h = lut[li + c];
      inp[i * 4 + c] = a; hm[i * 4 + c] = h;
      ov[i * 4 + c] = Math.trunc(Math.min(255, Math.max(0, 0.55 * a + 0.45 * h)));
    }
    inp[i * 4 + 3] = hm[i * 4 + 3] = ov[i * 4 + 3] = 255;
  }
  const cells = [['Input', inp], ['Grad-CAM', hm], [`Overlay · ${CLASS_NAMES[code]}`, ov]];
  $('plate').innerHTML = `
    <div class="mx-card">
      <div class="mx-kicker">Where the model looked</div>
      <div class="mx-plate">${cells.map(([t]) => `<figure><canvas width="${SIZE}" height="${SIZE}" aria-label="${t}"></canvas><figcaption>${t}</figcaption></figure>`).join('')}</div>
      <p class="mx-caption">Brighter regions contributed more to the predicted class. Grad-CAM on the last
        convolutional stage of ConvNeXt-Nano, upsampled from 9×9</p>
    </div>`;
  $('plate').querySelectorAll('canvas').forEach((cv, i) => cv.getContext('2d').putImageData(new ImageData(cells[i][1], SIZE, SIZE), 0, 0));
}

/* Exposed for automated checks against the Python reference (scripts/build_web_next.py) */
window.__mx = {
  async check() {
    const rows = [];
    for (const s of SAMPLES) {
      const blob = await fetch(`samples/${s}.jpg`).then((x) => x.blob());
      const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image', premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
      const r = await runModel(bmp);
      const ref = state.meta.reference[`${s}.jpg`];
      const err = Math.max(...r.probs.map((p, i) => Math.abs(p - ref.probs[i])));
      rows.push({ s, pred: state.meta.classes[r.top], ref: ref.pred, maxProbErr: +err.toFixed(5), ood: +r.ood.toFixed(3), refOod: +ref.ood.toFixed(3), ms: Math.round(r.ms) });
    }
    return rows;
  },
  prepare, bitmapPixels, runModel,
};

loadModel();
