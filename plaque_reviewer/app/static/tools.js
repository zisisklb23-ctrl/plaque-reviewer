/* Editing tools: eraser, add brush, click-select, lasso.

   Every tool mutates App.state.mask locally for instant feedback AND records
   the correction operation that reproduces the change on the server. The op is
   handed to UndoTree.push together with the pixel diff, so the visible mask and
   the saved operation log can never disagree (see undo.js).

   Client and server must rasterise identically: the client paints a disk of
   `brush` and the server stamps `skimage.draw.disk` of the same radius at the
   same centres.
*/
const Tools = (() => {
  let tool = 'eraser';
  let brush = 8;
  let drawing = false;
  let panning = false;
  let spaceDown = false;
  let lastPan = null;
  let stroke = [];        // brush centres for the current stroke
  let lasso = [];         // polygon vertices
  let selection = new Set();
  let selectedSeeds = []; // one [x, y] inside each selected region
  let beforeMask = null;  // snapshot for the undo diff
  let cursorShown = false; // brush ring currently drawn on the interaction canvas

  // One quiet line per tool. A mouse or trackpad gets the keyboard version;
  // a tablet (primary pointer coarse) gets the pen/finger version.
  const HINTS = {
    eraser: ['Drag to erase.', 'Pen erases.'],
    add:    ['Drag to paint plaque.', 'Pen paints plaque.'],
    select: ['Click a region; Shift-click to add more. Delete removes them.', 'Tap a region, then Remove.'],
    lasso:  ['Draw around an area, then mark it plaque or not plaque.', 'Draw around an area with the pen, then label it.'],
  };

  function renderHint() {
    const el = document.getElementById('tool-hint');
    if (!el) return;
    const fine = !window.matchMedia || window.matchMedia('(pointer: fine)').matches;
    const [desk, touch] = HINTS[tool] || ['', ''];
    el.textContent = fine
      ? `${desk} Space-drag to pan, scroll to zoom.`
      : `${touch} One finger pans, two fingers zoom.`;
  }

  function setTool(t) {
    tool = t;
    clearSelection();
    cancelGesture();
    document.querySelectorAll('.tool-btn').forEach(b => {
      b.classList.toggle('active', b.dataset.tool === t);
      b.setAttribute('aria-checked', String(b.dataset.tool === t));
    });
    // Brush size only means something to the two brushes; hiding it for
    // Select and Lasso keeps a control that does nothing off the screen.
    const bf = document.getElementById('brush-field');
    if (bf) bf.classList.toggle('hidden', !(t === 'eraser' || t === 'add'));
    renderHint();
    App.redraw();
    App.syncActionState();
  }

  /** Abandon an in-progress lasso (Escape, tool change). Brush strokes are
   *  committed on release, so there is nothing to abandon for them. */
  function cancelGesture() {
    if (drawing && tool === 'lasso') {
      drawing = false;
      lasso = [];
      CanvasView.clearCursor();
    }
  }

  /** Brush limits from /api/health (`brush_bounds`), else 1–50. */
  function brushBounds() {
    const h = typeof App !== 'undefined' && App.state.health;
    const b = h && Array.isArray(h.brush_bounds) ? h.brush_bounds : null;
    return b && b.length === 2 && b[0] >= 1 && b[1] >= b[0] ? [b[0], b[1]] : [1, 50];
  }

  function setBrush(n) {
    const [lo, hi] = brushBounds();
    brush = Math.max(lo, Math.min(hi, n | 0));
    const s = document.getElementById('brush-size');
    const r = document.getElementById('brush-readout');
    if (s) s.value = brush;
    if (r) r.textContent = brush;
  }

  function bumpBrush(d) { setBrush(brush + d); }

  /** Stamp a filled disk into the mask.
   *
   *  Must match ``skimage.draw.disk`` exactly, because the server replays the
   *  op log with that function and the operator must save what they saw.
   *  skimage uses a STRICT inequality (d^2 < r^2); using `<=` here adds a ring
   *  of boundary pixels and makes the client mask drift from the saved one. */
  function inTissue(i) {
    const t = App.state.tissue;
    return !t || t[i] === 1;
  }

  /** Keep a stroke centre on the image. Pointer capture keeps delivering moves
   *  after the pointer leaves the canvas; the server ignores off-image centres,
   *  so painting them here showed edits that were never saved. */
  function clampToImage(p) {
    return {
      x: Math.max(0, Math.min(CanvasView.width - 1, p.x)),
      y: Math.max(0, Math.min(CanvasView.height - 1, p.y)),
    };
  }

  function paintDisk(mask, cx, cy, r, value) {
    const W = CanvasView.width, H = CanvasView.height;
    const r2 = r * r;
    for (let y = Math.max(0, cy - r); y <= Math.min(H - 1, cy + r); y++) {
      for (let x = Math.max(0, cx - r); x <= Math.min(W - 1, cx + r); x++) {
        const dx = x - cx, dy = y - cy;
        // Plaque is only painted inside tissue, as the server's replay does.
        if (dx * dx + dy * dy < r2 && (!value || inTissue(y * W + x))) mask[y * W + x] = value;
      }
    }
  }

  /** Paint from `a` to `b`, appending every stamped centre to `stroke`.
   *
   *  Pointer events arrive sampled, not continuous: a quick pen flick can jump
   *  40+ px between events, and stamping only at those points leaves a dotted
   *  line of disconnected blobs instead of a stroke. Interpolating along the
   *  segment is what makes drawing feel continuous.
   *
   *  The interpolated centres go into the op log too, so the server replays the
   *  identical set of stamps — the smoothing must not exist only on screen. */
  function paintSegment(mask, a, b, value) {
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const dist = Math.hypot(dx, dy);
    // Overlap successive stamps by half a radius so the union has no gaps.
    const step = Math.max(1, brush / 2);
    const n = Math.max(1, Math.ceil(dist / step));
    for (let i = 1; i <= n; i++) {
      const x = Math.round(a[0] + (dx * i) / n);
      const y = Math.round(a[1] + (dy * i) / n);
      const last = stroke[stroke.length - 1];
      if (last && last[0] === x && last[1] === y) continue;
      paintDisk(mask, x, y, brush, value);
      stroke.push([x, y]);
    }
  }

  function pointInPolygon(x, y, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }

  function fillPolygon(mask, poly, value) {
    const W = CanvasView.width, H = CanvasView.height;
    const xs = poly.map(p => p[0]), ys = poly.map(p => p[1]);
    const x0 = Math.max(0, Math.floor(Math.min(...xs)));
    const x1 = Math.min(W - 1, Math.ceil(Math.max(...xs)));
    const y0 = Math.max(0, Math.floor(Math.min(...ys)));
    const y1 = Math.min(H - 1, Math.ceil(Math.max(...ys)));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        if (pointInPolygon(x + 0.5, y + 0.5, poly) && (!value || inTissue(y * W + x))) mask[y * W + x] = value;
      }
    }
  }

  /** Flood-fill the contiguous mask region containing (x, y). */
  function regionAt(mask, x, y) {
    const W = CanvasView.width, H = CanvasView.height;
    const start = y * W + x;
    const out = new Set();
    if (!mask[start]) return out;
    const stack = [start];
    const seen = new Uint8Array(W * H);
    seen[start] = 1;
    while (stack.length) {
      const p = stack.pop();
      out.add(p);
      const px = p % W, py = (p / W) | 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = px + dx, ny = py + dy;
          if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
          const np = ny * W + nx;
          if (mask[np] && !seen[np]) { seen[np] = 1; stack.push(np); }
        }
      }
    }
    return out;
  }

  function clearSelection() {
    selection.clear();
    selectedSeeds = [];
  }

  /** Remove every selected region.
   *
   *  Each removal is recorded by a SEED PIXEL inside the region, not by a label
   *  index. Label indices are not stable under replay: the server re-labels the
   *  mask after every removal, so deleting regions 2 and 4 in one action
   *  removed 2 and then whatever had become 4 — a different plaque. Verified by
   *  reproduction before this was changed. A seed identifies the region by
   *  where it is, which no amount of re-labelling can shift.
   *
   *  The whole deletion is ONE undo node carrying an ARRAY of ops, so undoing a
   *  multi-region delete takes back all of it, and the op log matches exactly.
   */
  function deleteSelection() {
    if (!selection.size || App.state.preview || App.state.saving) return;
    const mask = App.state.mask;
    const snapshot = Uint8Array.from(mask);
    const seeds = selectedSeeds.slice();
    selection.forEach(p => { mask[p] = 0; });
    const ops = seeds.map(s => ({ type: 'select_remove', seed: s }));
    clearSelection();
    App.commitEdit(snapshot, `Remove ${ops.length} region${ops.length === 1 ? '' : 's'}`, ops);
  }

  function onDown(e) {
    if (!App.state.fov) return;
    if (spaceDown || e.button === 1) {
      panning = true;
      lastPan = { x: e.clientX, y: e.clientY };
      CanvasView.el.inter.classList.add('panning');
      return;
    }
    if (e.button !== 0) return;

    // While a sensitivity preview is on screen the mask is a proposal, not the
    // base the op log replays onto, so editing it would save something other
    // than what is shown. Apply or Cancel first. `preview` is set the moment
    // the slider moves; `previewK` only once the server answers (never, if the
    // request fails), so the lock must test `preview`.
    if (App.state.preview) {
      App.toast('Apply or cancel the sensitivity preview before editing.');
      return;
    }
    // A save in flight resets the history to the mask on screen when it
    // returns; an edit made meanwhile would become part of that baseline
    // without having been saved.
    if (App.state.saving) {
      App.toast('Saving… edit again once it is done.');
      return;
    }
    // The model post-filter is view only: edits on a filtered mask could not
    // be saved (the server replays onto the unfiltered mask).
    if (App.state.modelFiltered) {
      App.toast('Switch the model off to edit.');
      return;
    }

    const p = CanvasView.eventToPixel(e);
    const mask = App.state.mask;
    if (!mask) return;
    if (p.x < 0 || p.y < 0 || p.x >= CanvasView.width || p.y >= CanvasView.height) return;
    beforeMask = Uint8Array.from(mask);

    if (tool === 'select') {
      const region = regionAt(mask, p.x, p.y);
      if (!region.size) {
        if (!e.shiftKey) clearSelection();
        App.redraw();
        return;
      }
      const already = selection.has(p.y * CanvasView.width + p.x);
      if (!e.shiftKey) clearSelection();
      if (already && e.shiftKey) {
        // Shift-clicking a selected region deselects it, so a mis-click during
        // multi-select is recoverable without starting the selection over.
        region.forEach(v => selection.delete(v));
        selectedSeeds = selectedSeeds.filter(s => !region.has(s[1] * CanvasView.width + s[0]));
      } else {
        region.forEach(v => selection.add(v));
        selectedSeeds.push([p.x, p.y]);
      }
      App.redraw();
      App.syncActionState();
      return;
    }

    if (tool === 'lasso') { drawing = true; lasso = [[p.x, p.y]]; return; }

    drawing = true;
    stroke = [[p.x, p.y]];
    paintDisk(mask, p.x, p.y, brush, tool === 'add' ? 1 : 0);
    App.redraw();
  }

  function onMove(e) {
    if (panning) {
      CanvasView.panBy(e.clientX - lastPan.x, e.clientY - lastPan.y);
      lastPan = { x: e.clientX, y: e.clientY };
      return;
    }
    const p = CanvasView.eventToPixel(e);

    if (drawing && tool === 'lasso') {
      lasso.push([p.x, p.y]);
      CanvasView.drawCursor(null, null, 0, lasso);
      return;
    }
    if (drawing && (tool === 'eraser' || tool === 'add')) {
      const last = stroke[stroke.length - 1];
      const q = clampToImage(p);
      if (last) paintSegment(App.state.mask, last, [q.x, q.y], tool === 'add' ? 1 : 0);
      App.redraw();
    }
    // The brush ring only while the pointer is over the image on the Review
    // page; pointermove is a window listener and fires everywhere.
    const over = App.page === 'review' && App.state.fov &&
                 e.target === CanvasView.el.inter;
    if (over && (tool === 'eraser' || tool === 'add')) {
      CanvasView.drawCursor(p.x, p.y, brush, null);
      cursorShown = true;
    } else if (cursorShown) {
      CanvasView.clearCursor();
      cursorShown = false;
    }
  }

  function onUp() {
    if (panning) {
      panning = false;
      CanvasView.el.inter.classList.remove('panning');
      return;
    }
    if (!drawing) return;
    drawing = false;

    if (tool === 'lasso') {
      if (lasso.length > 2) {
        const polygon = lasso.map(p => [p[0], p[1]]);
        const snapshot = beforeMask;
        // Bind the dialog to the FOV that was open when the lasso was drawn.
        // Without this, switching FOV while the dialog is up applies the
        // polygon to the NEW acquisition's mask and files the op against it.
        const gen = App.state.gen;
        lasso = [];
        CanvasView.clearCursor();
        // Async so the gesture ends cleanly before the dialog appears; the
        // native confirm() used to freeze mid-drag.
        // Three outcomes. Escape or a click outside used to count as
        // "not plaque" and silently erased the enclosed area; now it cancels.
        Modal.choose({
          title: 'Label this area',
          body: 'Is the enclosed area plaque?',
          confirmLabel: 'Plaque',
          altLabel: 'Not plaque',
          cancelLabel: 'Cancel',
        }).then(add => {
          if (add === null) { App.redraw(); return; }
          if (App.state.gen !== gen || !App.state.mask) return;
          fillPolygon(App.state.mask, polygon, add ? 1 : 0);
          App.commitEdit(snapshot, add ? 'Lasso: plaque' : 'Lasso: not plaque',
                         { type: add ? 'lasso_add' : 'lasso_remove', polygon });
        });
        return;
      }
      lasso = [];
      CanvasView.clearCursor();
      App.redraw();
      return;
    }

    if (stroke.length) {
      const pixels = stroke;
      stroke = [];
      App.commitEdit(beforeMask, `${tool === 'add' ? 'Add' : 'Erase'} · ${brush} px brush`,
                     { type: tool === 'add' ? 'add' : 'erase', pixels, brush_size: brush });
    }
  }

  // ------------------------------------------------------------------ input
  // Pointer Events, not mouse events: they deliver mouse, Apple Pencil and
  // finger through one path and expose `pointerType`, which is what makes
  // tablet use work at all. With mouse-only listeners the Pencil did not draw.
  //
  // Division of labour on a tablet, chosen to match how drawing apps behave:
  //   pen    -> draws (the precise instrument does the precise work)
  //   touch  -> pans, and two fingers pinch-zoom
  // That split also gives palm rejection for free: a resting palm registers as
  // touch, so it pans harmlessly instead of painting.
  const activeTouches = new Map();
  let pinchStart = null;

  function isPen(e) { return e.pointerType === 'pen'; }
  function isTouch(e) { return e.pointerType === 'touch'; }

  function onPointerDown(e) {
    if (!App.state.fov) return;
    const c = CanvasView.el.inter;

    if (isTouch(e)) {
      activeTouches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (activeTouches.size === 2) {
        // Second finger: start a pinch, and abandon any pan in progress.
        const [a, b] = [...activeTouches.values()];
        pinchStart = {
          dist: Math.hypot(a.x - b.x, a.y - b.y),
          zoom: CanvasView.zoom,
          cx: (a.x + b.x) / 2,
          cy: (a.y + b.y) / 2,
        };
        panning = false;
      } else if (activeTouches.size === 1) {
        panning = true;
        lastPan = { x: e.clientX, y: e.clientY };
        c.classList.add('panning');
      }
      e.preventDefault();
      return;
    }

    // Pen or mouse from here on.
    try { c.setPointerCapture(e.pointerId); } catch (_) { /* not fatal */ }
    onDown(e);
    e.preventDefault();
  }

  function onPointerMove(e) {
    if (isTouch(e)) {
      if (!activeTouches.has(e.pointerId)) return;
      activeTouches.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (activeTouches.size === 2 && pinchStart) {
        const [a, b] = [...activeTouches.values()];
        const dist = Math.hypot(a.x - b.x, a.y - b.y);
        if (pinchStart.dist > 0) {
          CanvasView.zoomTo(pinchStart.zoom * (dist / pinchStart.dist),
                            pinchStart.cx, pinchStart.cy);
        }
      } else if (panning && lastPan) {
        CanvasView.panBy(e.clientX - lastPan.x, e.clientY - lastPan.y);
        lastPan = { x: e.clientX, y: e.clientY };
      }
      e.preventDefault();
      return;
    }
    onMove(e);
  }

  function onPointerUp(e) {
    if (isTouch(e)) {
      activeTouches.delete(e.pointerId);
      if (activeTouches.size < 2) pinchStart = null;
      if (activeTouches.size === 0) {
        panning = false;
        lastPan = null;
        CanvasView.el.inter.classList.remove('panning');
      }
      return;
    }
    try { CanvasView.el.inter.releasePointerCapture(e.pointerId); } catch (_) { /* ok */ }
    onUp(e);
  }

  function init() {
    const c = CanvasView.el.inter;
    c.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove, { passive: false });
    window.addEventListener('pointerup', onPointerUp);
    window.addEventListener('pointercancel', onPointerUp);
    c.addEventListener('pointerleave', e => { if (!isTouch(e)) CanvasView.clearCursor(); });

    // Stop Safari's own gestures (double-tap zoom, rubber-band scroll) from
    // fighting the canvas. touch-action in CSS covers most of it; these cover
    // the rest on iPadOS.
    ['gesturestart', 'gesturechange', 'gestureend'].forEach(g =>
      c.addEventListener(g, ev => ev.preventDefault()));
    c.addEventListener('contextmenu', ev => ev.preventDefault());

    document.querySelectorAll('.tool-btn').forEach(b =>
      b.addEventListener('click', () => setTool(b.dataset.tool)));

    const bs = document.getElementById('brush-size');
    bs.addEventListener('input', () => setBrush(+bs.value));

    // Space pans only when nothing else wants it: on a focused button,
    // checkbox or tree row Space must keep its normal "activate" meaning.
    window.addEventListener('keydown', e => {
      if (e.code !== 'Space') return;
      const t = e.target;
      const free = t === document.body || t === document.documentElement ||
                   (CanvasView.el.wrap && CanvasView.el.wrap.contains(t));
      if (!free) return;
      if (typeof Modal !== 'undefined' && Modal.isOpen) return;
      if (App.page !== 'review') return;
      spaceDown = true;
      e.preventDefault();
    });
    window.addEventListener('keyup', e => { if (e.code === 'Space') spaceDown = false; });
    // A keyup lost to another window (Cmd+Tab while holding Space) must not
    // leave every later click panning.
    window.addEventListener('blur', () => { spaceDown = false; });
    renderHint();
  }

  return {
    init, setTool, setBrush, bumpBrush, deleteSelection, clearSelection, cancelGesture,
    get selection() { return selection; },
    get tool() { return tool; },
    get brush() { return brush; },
  };
})();
