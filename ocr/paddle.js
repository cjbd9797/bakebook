/* PaddleOCR (PP-OCRv4) on the phone: find text boxes, read each one, put them back into rows.
   paddleRead(canvas) -> text with one receipt row per line. Needs ocr/ort.min.js loaded first. */
(function () {
  let det = null, rec = null, dict = null;
  const base = new URL('./', document.currentScript ? document.currentScript.src : location.href).href;
  async function load() {
    if (det) return;
    ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = base;
    const o = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    [det, rec, dict] = await Promise.all([
      ort.InferenceSession.create(base + 'pp-det.onnx', o),
      ort.InferenceSession.create(base + 'pp-rec.onnx', o),
      fetch(base + 'pp-keys.txt').then(r => r.text()).then(t => ['', ...t.split('\n').filter((x, i, a) => i < a.length - 1 || x), ' '])
    ]);
  }
  const px = (c, w, h) => { const t = document.createElement('canvas'); t.width = w; t.height = h; const x = t.getContext('2d', { willReadFrequently: true }); x.drawImage(c, 0, 0, w, h); return x.getImageData(0, 0, w, h).data; };

  // 1. detection: probability that each pixel is text
  async function boxes(c) {
    const s = Math.min(1, 1280 / Math.max(c.width, c.height));
    const W = Math.max(32, Math.round(c.width * s / 32) * 32), H = Math.max(32, Math.round(c.height * s / 32) * 32);
    const d = px(c, W, H), f = new Float32Array(3 * W * H), m = [.485, .456, .406], sd = [.229, .224, .225];
    for (let i = 0; i < W * H; i++) for (let k = 0; k < 3; k++) f[k * W * H + i] = (d[i * 4 + 2 - k] / 255 - m[k]) / sd[k];
    const out = await det.run({ [det.inputNames[0]]: new ort.Tensor('float32', f, [1, 3, H, W]) });
    const p = out[det.outputNames[0]].data, seen = new Uint8Array(W * H), res = [];
    // connected regions above the threshold; each becomes a box
    for (let i = 0; i < W * H; i++) {
      if (seen[i] || p[i] < .3) continue;
      let x0 = W, y0 = H, x1 = 0, y1 = 0, n = 0, sc = 0; const st = [i]; seen[i] = 1;
      while (st.length) {
        const j = st.pop(), x = j % W, y = (j / W) | 0; n++; sc += p[j];
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        for (const k of [j - 1, j + 1, j - W, j + W]) if (k >= 0 && k < W * H && !seen[k] && p[k] >= .3 && Math.abs((k % W) - x) <= 1) { seen[k] = 1; st.push(k); }
      }
      if (n < 12 || sc / n < .55 || y1 - y0 < 3) continue;
      // grow the box: the model marks a shrunk core of each word
      const w = x1 - x0 + 1, h = y1 - y0 + 1, g = (w * h * 1.6) / (2 * (w + h));
      res.push({ x0: Math.max(0, (x0 - g) / W * c.width), y0: Math.max(0, (y0 - g) / H * c.height), x1: Math.min(c.width, (x1 + 1 + g) / W * c.width), y1: Math.min(c.height, (y1 + 1 + g) / H * c.height) });
    }
    return res;
  }

  // 2. recognition: read one box (48px high), then collapse repeats and blanks
  async function read(c, b) {
    const bw = b.x1 - b.x0, bh = b.y1 - b.y0, H = 48, W = Math.max(16, Math.min(1600, Math.round(bw / bh * H)));
    const t = document.createElement('canvas'); t.width = W; t.height = H; const x = t.getContext('2d', { willReadFrequently: true });
    x.drawImage(c, b.x0, b.y0, bw, bh, 0, 0, W, H); const d = x.getImageData(0, 0, W, H).data, f = new Float32Array(3 * W * H);
    for (let i = 0; i < W * H; i++) for (let k = 0; k < 3; k++) f[k * W * H + i] = (d[i * 4 + 2 - k] / 255 - .5) / .5;
    const out = await rec.run({ [rec.inputNames[0]]: new ort.Tensor('float32', f, [1, 3, H, W]) }), o = out[rec.outputNames[0]];
    const T = o.dims[1], C = o.dims[2], v = o.data; let s = '', last = 0, conf = 0, cn = 0;
    for (let t2 = 0; t2 < T; t2++) {
      let bi = 0, bv = -1e9; for (let k = 0; k < C; k++) if (v[t2 * C + k] > bv) { bv = v[t2 * C + k]; bi = k; }
      if (bi && bi !== last) { s += dict[bi] || ''; conf += bv; cn++; } last = bi;
    }
    return { ...b, text: s, conf: cn ? conf / cn : 0 };
  }

  // 3. rows: boxes whose middles share a band go on one line, left to right, wide gaps kept as spaces
  window.paddleRead = async function (c, onStep) {
    await load(); onStep && onStep('finding text');
    const bs = (await boxes(c)).sort((a, b) => (a.y0 + a.y1) - (b.y0 + b.y1));
    const got = []; for (let i = 0; i < bs.length; i++) { onStep && onStep(`reading ${i + 1}/${bs.length}`); const r = await read(c, bs[i]); if (r.text.trim()) got.push(r); }
    const rows = [];
    for (const b of got) {
      const mid = (b.y0 + b.y1) / 2, h = b.y1 - b.y0;
      const row = rows.find(r => Math.abs(r.mid - mid) < Math.min(r.h, h) * .5);
      if (row) { row.items.push(b); row.mid = (row.mid * (row.items.length - 1) + mid) / row.items.length; } else rows.push({ mid, h, items: [b] });
    }
    rows.sort((a, b) => a.mid - b.mid);
    return rows.map(r => { r.items.sort((a, b) => a.x0 - b.x0); let s = '', end = null;
      for (const b of r.items) { if (end != null) s += b.x0 - end > r.h * 1.5 ? '      ' : ' '; s += b.text; end = b.x1; } return s; }).join('\n');
  };
})();
