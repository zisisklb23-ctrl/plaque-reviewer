/* Small SVG line charts for the cohort view and the field profile.

   One y-axis per chart (never two). Lines 2 px, bands as a 10% wash, a dot with
   a surface ring only at the marked x, hairline recessive grid, text in text
   tokens. Hover is a crosshair that snaps to the nearest x and lists every
   series; a click picks that x. All labels go in with textContent. */
const Charts = (() => {
  const NS = 'http://www.w3.org/2000/svg';

  function el(name, attrs, parent) {
    const n = document.createElementNS(NS, name);
    for (const k in attrs) {
      // Styles go through the CSSOM, not a style="" attribute, so the page's
      // Content-Security-Policy does not need style-src 'unsafe-inline'.
      if (k === 'style') Object.entries(attrs[k]).forEach(([p, v]) => n.style.setProperty(p, v));
      else n.setAttribute(k, attrs[k]);
    }
    if (parent) parent.appendChild(n);
    return n;
  }

  /* Symmetric log, matching the sweep figures: linear to a true 0 inside
     ±L, log above it (matplotlib symlog, linthresh L, linscale S). */
  function symlog(L = 0.01, S = 0.4) {
    return v => {
      const a = Math.abs(v);
      const t = a <= L ? S * a / L : S + Math.log10(a / L);
      return v < 0 ? -t : t;
    };
  }

  /**
   * opts: {
   *   xs: [x...]                       shared x positions
   *   series: [{label, color, ys: [..], lo?: [..], hi?: [..]}]
   *   y: {scale: 'symlog'|'linear', linthresh?, min, max, ticks: [..], fmt: v => str}
   *   x: {ticks: [..], fmt: v => str, title}
   *   marker: x value to mark, or null
   *   height, tooltip: i => [{color, value, label}], title: i => str,
   *   onPick: x => void
   *   label: accessible name of the chart (optional; defaults to the series)
   * }
   */
  function line(host, opts) {
    host.innerHTML = '';
    host.classList.add('chart');
    const W = Math.max(200, host.clientWidth || 300);
    const H = opts.height || 180;
    const m = { l: 40, r: 10, t: 8, b: opts.x.title ? 34 : 22 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const tf = opts.y.scale === 'symlog' ? symlog(opts.y.linthresh) : (v => v);
    const y0 = tf(opts.y.min), y1 = tf(opts.y.max);
    const xs = opts.xs;
    const xmin = Math.min(...xs), xmax = Math.max(...xs);
    const X = v => m.l + (xmax === xmin ? iw / 2 : (v - xmin) / (xmax - xmin) * iw);
    const Y = v => m.t + ih - (tf(Math.max(opts.y.min, Math.min(opts.y.max, v))) - y0) / (y1 - y0) * ih;

    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img',
                            'aria-label': opts.label || 'Line chart: ' + opts.series.map(s => s.label).join(', ') }, host);

    // grid + y ticks
    const g = el('g', { class: 'axis' }, svg);
    opts.y.ticks.forEach(t => {
      const yy = Y(t);
      el('line', { x1: m.l, x2: m.l + iw, y1: yy, y2: yy, class: 'grid' }, g);
      const tx = el('text', { x: m.l - 6, y: yy + 3.5, 'text-anchor': 'end', class: 'tick' }, g);
      tx.textContent = opts.y.fmt(t);
    });
    (opts.x.ticks || xs).forEach(t => {
      const tx = el('text', { x: X(t), y: m.t + ih + 14, 'text-anchor': 'middle', class: 'tick' }, g);
      tx.textContent = opts.x.fmt ? opts.x.fmt(t) : String(t);
    });
    if (opts.x.title) {
      const tt = el('text', { x: m.l + iw / 2, y: H - 4, 'text-anchor': 'middle', class: 'axis-title' }, g);
      tt.textContent = opts.x.title;
    }

    // bands, then lines
    opts.series.forEach(s => {
      if (!s.lo || !s.hi) return;
      const pts = [];
      xs.forEach((x, i) => { if (s.lo[i] != null && s.hi[i] != null) pts.push([X(x), Y(s.hi[i])]); });
      for (let i = xs.length - 1; i >= 0; i--) if (s.lo[i] != null && s.hi[i] != null) pts.push([X(xs[i]), Y(s.lo[i])]);
      if (pts.length > 2) el('polygon', { points: pts.map(p => p.join(',')).join(' '), style: { fill: s.color }, class: 'band' }, svg);
    });
    opts.series.forEach(s => {
      let d = '';
      s.ys.forEach((v, i) => {
        if (v == null || Number.isNaN(v)) return;
        d += (d ? 'L' : 'M') + X(xs[i]).toFixed(1) + ',' + Y(v).toFixed(1);
      });
      if (d) el('path', { d, style: { stroke: s.color }, class: 'series' }, svg);
    });

    // marked x: hairline + ringed dots
    if (opts.marker != null) {
      const mi = xs.findIndex(x => Math.abs(x - opts.marker) < 1e-9);
      if (mi >= 0) {
        el('line', { x1: X(xs[mi]), x2: X(xs[mi]), y1: m.t, y2: m.t + ih, class: 'marker' }, svg);
        opts.series.forEach(s => {
          const v = s.ys[mi];
          if (v == null || Number.isNaN(v)) return;
          el('circle', { cx: X(xs[mi]), cy: Y(v), r: 4, style: { fill: s.color }, class: 'dot' }, svg);
        });
      }
    }

    // hover: crosshair + one tooltip listing every series
    const cross = el('line', { y1: m.t, y2: m.t + ih, class: 'crosshair', visibility: 'hidden' }, svg);
    const hit = el('rect', { x: m.l, y: m.t, width: iw, height: ih, fill: 'transparent', class: 'hit' }, svg);
    const tip = document.createElement('div');
    tip.className = 'chart-tip hidden';
    host.appendChild(tip);

    const nearest = clientX => {
      const r = svg.getBoundingClientRect();
      const px = (clientX - r.left) * (W / r.width);
      let best = 0, bd = Infinity;
      xs.forEach((x, i) => { const d = Math.abs(X(x) - px); if (d < bd) { bd = d; best = i; } });
      return best;
    };
    hit.addEventListener('pointermove', e => {
      const i = nearest(e.clientX);
      cross.setAttribute('x1', X(xs[i])); cross.setAttribute('x2', X(xs[i]));
      cross.setAttribute('visibility', 'visible');
      tip.innerHTML = '';
      const head = document.createElement('div');
      head.className = 'tip-head';
      head.textContent = opts.title ? opts.title(i) : String(xs[i]);
      tip.appendChild(head);
      (opts.tooltip ? opts.tooltip(i) : []).forEach(row => {
        const r = document.createElement('div');
        r.className = 'tip-row';
        const key = document.createElement('span');
        key.className = 'key';
        key.style.background = row.color;
        const val = document.createElement('b');
        val.textContent = row.value;
        const lab = document.createElement('span');
        lab.className = 'tip-label';
        lab.textContent = row.label;
        r.append(key, val, lab);
        tip.appendChild(r);
      });
      tip.classList.remove('hidden');
      const hr = host.getBoundingClientRect(), sr = svg.getBoundingClientRect();
      const left = (X(xs[i]) * sr.width / W) + (sr.left - hr.left);
      tip.style.left = Math.min(Math.max(left + 12, 0), hr.width - tip.offsetWidth - 4) + 'px';
      if (left + 12 + tip.offsetWidth > hr.width) tip.style.left = Math.max(0, left - tip.offsetWidth - 12) + 'px';
      tip.style.top = (m.t * sr.height / H + 4) + 'px';
    });
    hit.addEventListener('pointerleave', () => {
      cross.setAttribute('visibility', 'hidden');
      tip.classList.add('hidden');
    });
    if (opts.onPick) {
      hit.style.cursor = 'pointer';
      hit.addEventListener('click', e => opts.onPick(xs[nearest(e.clientX)]));
    }
    return svg;
  }

  /** Legend row: a short line key in the series colour, then the label in text ink. */
  function legend(host, items) {
    host.innerHTML = '';
    items.forEach(it => {
      const span = document.createElement('span');
      span.className = 'legend-item';
      const key = document.createElement('span');
      key.className = it.band ? 'key band-key' : 'key';
      key.style.background = it.color;
      const lab = document.createElement('span');
      lab.textContent = it.label;
      span.append(key, lab);
      host.appendChild(span);
    });
  }

  // Colours are passed as CSS values such as 'var(--fad)', so a theme switch
  // recolours every chart without re-rendering.
  return { line, legend, symlog };
})();
