/* Canvas stack, pan/zoom, and coordinate transforms.

   Three stacked canvases:
     image-canvas       — the acquisition (raw channel)
     mask-canvas        — binary mask, tinted red at adjustable opacity
     check-canvas       — smoothing check rings (empty unless the check is on)
     interaction-canvas — transparent; captures input and draws the cursor

   All three share one transform so image pixels line up exactly. Editing maps
   screen coords back through that transform, so a brush lands on the pixel
   under the cursor at any zoom.
*/
const CanvasView = (() => {
  let W = 0, H = 0;
  let zoom = 1, panX = 0, panY = 0;
  let fitted = false;     // true until the operator zooms or pans away from fit()
  let minZoom = 0.5, maxZoom = 8;
  let maskOpacity = 0.55;

  const el = {};
  let rawImg = null;      // HTMLImageElement, raw channel (520 nm)
  // Channel views, loaded on demand: 580 nm and the ratio z-map.
  const channelImg = { c580: null, ratio: null };
  const CHANNEL_VIEWS = new Set(['raw', 'c580', 'ratio']);
  // Overlay first: it is the only view in which the mask and the image the
  // operator is judging it against are both visible.
  let view = 'overlay';
  // Smoothing check result for the field on screen (null = check off). Set
  // by setSmoothing(); `dependentMask` marks the detector's smoothing-
  // dependent objects, `dependent_boxes` their bounding boxes.
  let smooth = null;
  let smoothRgb = [255, 196, 0];
  let ringsZoom = null;   // zoom the rings were last drawn at

  function init(bounds) {
    el.stack = document.getElementById('canvas-stack');
    el.image = document.getElementById('image-canvas');
    el.mask = document.getElementById('mask-canvas');
    el.check = document.getElementById('check-canvas');
    el.inter = document.getElementById('interaction-canvas');
    el.wrap = document.getElementById('canvas-wrap');
    el.empty = document.getElementById('canvas-empty');
    if (bounds) { minZoom = bounds[0]; maxZoom = bounds[1]; }

    el.wrap.addEventListener('wheel', onWheel, { passive: false });
    const op = document.getElementById('mask-opacity');
    op.addEventListener('input', () => {
      maskOpacity = op.value / 100;
      el.mask.style.opacity = maskAlpha();
    });
  }

  /** Zoom limits from /api/health, applied after init() has wired the DOM. */
  function setZoomBounds(bounds) {
    if (bounds && bounds.length === 2) { minZoom = bounds[0]; maxZoom = bounds[1]; }
  }

  function setSize(w, h) {
    W = w; H = h;
    [el.image, el.mask, el.check, el.inter].forEach(c => { c.width = w; c.height = h; });
    ringsZoom = null;
    el.stack.style.width = w + 'px';
    el.stack.style.height = h + 'px';
    el.empty.classList.add('hidden');
    fit();
  }

  /** Scale the image to fit the viewport, then centre it. */
  function fit() {
    const r = el.wrap.getBoundingClientRect();
    if (!W || !H) return;
    zoom = Math.min(r.width / W, r.height / H) * 0.92;
    zoom = Math.max(minZoom, Math.min(maxZoom, zoom));
    panX = (r.width - W * zoom) / 2;
    panY = (r.height - H * zoom) / 2;
    fitted = true;
    applyTransform();
  }

  /** Window resized: keep the operator's zoom and pan. Re-fit only while the
   *  view is still the automatic fit, or when the image has left the visible
   *  area entirely. */
  function onResize() {
    if (!W || !H) return;
    const r = el.wrap.getBoundingClientRect();
    const visible = panX < r.width && panX + W * zoom > 0 &&
                    panY < r.height && panY + H * zoom > 0;
    if (fitted || !visible) fit();
    else applyTransform();
  }

  function applyTransform() {
    const t = `translate(${panX}px, ${panY}px) scale(${zoom})`;
    [el.image, el.mask, el.check, el.inter].forEach(c => { c.style.transform = t; });
    const z = document.getElementById('zoom-readout');
    if (z) z.textContent = Math.round(zoom * 100) + '%';
    // Ring strokes are sized in screen pixels, so they are redrawn on zoom.
    if (smooth && ringsZoom !== zoom) drawSmoothing();
  }

  /** Zoom about the cursor so the pixel under it stays put. */
  function onWheel(e) {
    if (!W) return;
    e.preventDefault();
    const r = el.wrap.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const before = screenToImage(mx, my);

    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    zoom = Math.max(minZoom, Math.min(maxZoom, zoom * factor));

    // Re-anchor: keep `before` under the same screen point.
    panX = mx - before.x * zoom;
    panY = my - before.y * zoom;
    fitted = false;
    applyTransform();
  }

  function panBy(dx, dy) { panX += dx; panY += dy; fitted = false; applyTransform(); }

  /** Zoom to an absolute level, keeping the given screen point fixed.
   *  Used by pinch-to-zoom, where the anchor is the midpoint between fingers. */
  function zoomTo(newZoom, clientX, clientY) {
    if (!W) return;
    const r = el.wrap.getBoundingClientRect();
    const mx = clientX - r.left, my = clientY - r.top;
    const before = screenToImage(mx, my);
    zoom = Math.max(minZoom, Math.min(maxZoom, newZoom));
    panX = mx - before.x * zoom;
    panY = my - before.y * zoom;
    fitted = false;
    applyTransform();
  }

  /** Screen (wrap-relative) -> image pixel coordinates. */
  function screenToImage(sx, sy) {
    return { x: (sx - panX) / zoom, y: (sy - panY) / zoom };
  }

  /** Mouse event -> integer image pixel. */
  function eventToPixel(e) {
    const r = el.wrap.getBoundingClientRect();
    const p = screenToImage(e.clientX - r.left, e.clientY - r.top);
    return { x: Math.floor(p.x), y: Math.floor(p.y) };
  }

  /** Load the acquisition image. The overlay is composited live from the mask
   *  layer, so only the raw channel needs to come over the wire. */
  function loadImage(rawB64) {
    return new Promise(resolve => {
      rawImg = new Image();
      const done = () => { drawImage(); resolve(); };
      rawImg.onload = done; rawImg.onerror = done;
      rawImg.src = 'data:image/png;base64,' + rawB64;
    });
  }

  /** Images for the 580 and Ratio views; resolves once both are decoded.
   *  `stillWanted` (optional) is checked after decoding: if it returns false
   *  the images are discarded and the promise resolves false. */
  function setChannelImages(c580B64, ratioB64, stillWanted) {
    const load = b64 => new Promise(resolve => {
      const im = new Image();
      im.onload = im.onerror = () => resolve(im);
      im.src = 'data:image/png;base64,' + b64;
    });
    return Promise.all([load(c580B64), load(ratioB64)]).then(([a, b]) => {
      if (stillWanted && !stillWanted()) return false;
      channelImg.c580 = a; channelImg.ratio = b;
      drawImage();
      return true;
    });
  }

  function clearChannels() { channelImg.c580 = null; channelImg.ratio = null; }

  /* The views, all derived from LIVE state:
       raw     — the 520 nm acquisition alone, no mask
       c580    — the 580 nm channel alone, no mask
       ratio   — the ratio z-map the detector cuts on, no mask
       mask    — the mask alone, on black
       overlay — the 520 nm acquisition with the mask painted over it

     The overlay used to draw a PNG the server rendered when the FOV was opened,
     while the live mask layer was hidden. That made the overlay structurally
     incapable of showing an operator's corrections: it was a snapshot of the
     detector's original output, frozen at load. Deriving all three views from
     the same mask the operator is editing is the only way the tab can tell the
     truth after an edit. */
  function drawImage() {
    const ctx = el.image.getContext('2d');
    ctx.clearRect(0, 0, W, H);
    if (view === 'mask') { ctx.fillStyle = '#000'; ctx.fillRect(0, 0, W, H); return; }
    const img = view === 'c580' || view === 'ratio' ? channelImg[view] : rawImg;
    if (img && img.complete && img.naturalWidth) ctx.drawImage(img, 0, 0, W, H);
    else { ctx.fillStyle = '#000'; ctx.fillRect(0, 0, W, H); }
  }

  /** Mask layer opacity for the active view. */
  function maskAlpha() {
    if (CHANNEL_VIEWS.has(view)) return 0;   // a channel alone, no mask
    if (view === 'mask') return 1;     // mask only, fully opaque on black
    return maskOpacity;                // overlay: operator-controlled blend
  }

  /** Render the binary mask as red pixels. With the smoothing check on,
   *  mask pixels inside the detector's smoothing-dependent objects take the
   *  check's colour instead (pixels the operator added are never tinted). */
  function drawMask(mask, selection) {
    const ctx = el.mask.getContext('2d');
    const img = ctx.createImageData(W, H);
    const d = img.data;
    const dep = smooth && smooth.width === W && smooth.height === H ? smooth.dependentMask : null;
    for (let i = 0; i < W * H; i++) {
      if (!mask[i]) continue;
      const o = i * 4;
      const sel = selection && selection.has(i);
      if (!sel && dep && dep[i]) {
        d[o] = smoothRgb[0]; d[o + 1] = smoothRgb[1]; d[o + 2] = smoothRgb[2];
      } else {
        d[o] = sel ? 0 : 255;
        d[o + 1] = sel ? 255 : 0;
        d[o + 2] = sel ? 255 : 0;
      }
      d[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    el.mask.style.opacity = maskAlpha();
  }

  function setView(v) {
    view = v;
    drawImage();
    el.mask.style.opacity = maskAlpha();
    el.check.style.opacity = CHANNEL_VIEWS.has(view) ? 0 : 1;
  }

  /** '#rrggbb' -> [r, g, b]; the default colour if it does not parse. */
  function hexRgb(hex) {
    const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex || '');
    return m ? [1, 2, 3].map(i => parseInt(m[i], 16)) : [255, 196, 0];
  }

  /** Install (or with null, remove) the smoothing check result. The caller
   *  redraws the mask layer, which picks the tint up. */
  function setSmoothing(result) {
    smooth = result;
    if (result) smoothRgb = hexRgb(result.display && result.display.colour);
    drawSmoothing();
  }

  /** A dashed ring around each smoothing-dependent object, in screen pixels:
   *  a dark under-stroke, then the check's colour. Shape as well as colour,
   *  so it reads without telling red from another hue. */
  function drawSmoothing() {
    if (!el.check || !W) return;
    const ctx = el.check.getContext('2d');
    ctx.clearRect(0, 0, W, H);
    ringsZoom = zoom;
    el.check.style.opacity = CHANNEL_VIEWS.has(view) ? 0 : 1;
    if (!smooth || smooth.width !== W || smooth.height !== H) return;
    const disp = smooth.display || {};
    const pad = disp.ring_pad_px || 0;
    const dash = (disp.ring_dash_px || [4, 3]).map(v => v / zoom);
    ctx.beginPath();
    for (const [y0, x0, y1, x1] of smooth.dependent_boxes) {
      const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
      const r = Math.max(x1 - x0, y1 - y0) / 2 + pad / zoom + 1;
      ctx.moveTo(cx + r, cy);
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
    }
    ctx.setLineDash([]);
    ctx.strokeStyle = 'rgba(0, 0, 0, .75)';
    ctx.lineWidth = 3 / zoom;
    ctx.stroke();
    ctx.setLineDash(dash);
    ctx.strokeStyle = `rgb(${smoothRgb.join(',')})`;
    ctx.lineWidth = 1.5 / zoom;
    ctx.stroke();
  }

  /** Brush cursor + in-progress lasso live on the interaction canvas. */
  function drawCursor(px, py, radius, lasso) {
    const ctx = el.inter.getContext('2d');
    ctx.clearRect(0, 0, W, H);
    if (lasso && lasso.length > 1) {
      ctx.beginPath();
      ctx.moveTo(lasso[0][0], lasso[0][1]);
      for (let i = 1; i < lasso.length; i++) ctx.lineTo(lasso[i][0], lasso[i][1]);
      ctx.strokeStyle = '#00e5ff';
      ctx.lineWidth = 1 / zoom;   // one screen pixel at any zoom
      ctx.stroke();
    }
    if (px !== null && radius) {
      ctx.beginPath();
      ctx.arc(px, py, radius, 0, Math.PI * 2);
      ctx.strokeStyle = '#00e5ff';
      ctx.lineWidth = 1 / zoom;   // one screen pixel at any zoom
      ctx.stroke();
    }
  }

  function clearCursor() {
    if (!W) return;
    el.inter.getContext('2d').clearRect(0, 0, W, H);
  }

  /** Blank every layer and show the empty state (used when no FOV is loaded). */
  function clear() {
    [el.image, el.mask, el.check, el.inter].forEach(c => {
      if (c && c.width) c.getContext('2d').clearRect(0, 0, c.width, c.height);
    });
    smooth = null;
    rawImg = null;
    clearChannels();
    W = H = 0;
    if (el.stack) { el.stack.style.width = '0px'; el.stack.style.height = '0px'; }
    if (el.empty) el.empty.classList.remove('hidden');
  }

  return {
    init, setZoomBounds, setSize, fit, onResize, loadImage, drawImage, drawMask, setView, setChannelImages, clearChannels,
    setSmoothing,
    isChannelView: v => CHANNEL_VIEWS.has(v === undefined ? view : v),
    drawCursor, clearCursor, clear, eventToPixel, panBy, zoomTo, applyTransform,
    get width() { return W; }, get height() { return H; },
    get zoom() { return zoom; }, get el() { return el; }, get view() { return view; },
  };
})();
