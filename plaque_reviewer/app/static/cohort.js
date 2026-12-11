/* Cohort view: burden against the cut, 5xFAD against wild-type, with a
   separate cut for brain and for the eyes and the exact statistics updated
   live as the cuts move. Cuts read as +kσ and the page can show plaque
   density instead of burden. Every number
   comes from the server (burden and density from tools/sensitivity_sweep.py,
   tests from src/core/group_tests.py) — this file only draws and lists it. */
const Cohort = (() => {
  const GENO = [
    { id: 'FAD', label: '5xFAD', color: 'var(--fad)' },
    { id: 'WT', label: 'Wild-type', color: 'var(--wt)' },
  ];
  const $ = id => document.getElementById(id);

  const st = {
    info: null,        // /api/cohort
    source: null,      // 'sweep' (all analysed fields) | 'app' (recomputed here); null = server default
    variant: null,
    // Index on the sweep grid of each tissue group's cut. Null until the grid is
    // known; then the server's default (config REVIEWER.COHORT_DEFAULT_CUTS,
    // used with the default detector option).
    brainIdx: null,
    eyeIdx: null,
    metric: 'burden',  // 'burden' | 'density': what charts, readouts and statistics show
    summary: null,     // rows for the current variant
    tests: null,       // exact statistics for the current variant, every cut x tissue, per metric
    fields: null,      // rows at the current cuts
    loadedOnce: false,
    polling: null,
    pollErrors: 0,     // consecutive failed status checks while a recompute runs
    // Request generations: a response is used only if no newer request of the
    // same kind started meanwhile (switching option or source quickly must not
    // let a late answer overwrite the newer one).
    seqInfo: 0,
    seqVariant: 0,
    seqFields: 0,
  };

  const EYES = new Set(['L-Eye', 'R-Eye', 'Retina']);
  const brainCut = () => (st.info ? st.info.cuts[st.brainIdx] : null);
  const eyeCut = () => (st.info ? st.info.cuts[st.eyeIdx] : null);
  const idxFor = tissue => (EYES.has(tissue) ? st.eyeIdx : st.brainIdx);
  const cutFor = tissue => st.info.cuts[idxFor(tissue)];
  const near = (a, b) => Math.abs(a - b) < 1e-9;
  /** A cut as it is written on the page: "+2σ", "+1.5σ", "+0.75σ". */
  const sig = c => `+${Number(c.toFixed(2))}σ`;

  async function api(url, opts) {
    const r = await fetch(url, opts);
    if (!r.ok) {
      let d = r.statusText;
      try { d = (await r.json()).detail || d; } catch (_) { /* non-JSON */ }
      throw new Error(typeof d === 'string' ? d : JSON.stringify(d));
    }
    return r.json();
  }

  /** Burden as people read it: 0 is 0, small values keep their first digits. */
  function pct(v) {
    if (v == null || Number.isNaN(v)) return '—';
    if (v === 0) return '0%';
    if (v < 0.001) return '<0.001%';
    if (v < 0.1) return v.toFixed(3) + '%';
    if (v < 10) return v.toFixed(2) + '%';
    return v.toFixed(1) + '%';
  }
  const pm = (mean, sem) => pct(mean) + (sem != null && !Number.isNaN(sem) && mean !== 0 ? ` ± ${pct(sem).replace('%', '')}` : '');
  /** Plaques per mm²: whole numbers, one decimal below 10. */
  function densNum(v) {
    if (v == null || Number.isNaN(v)) return '—';
    return v === 0 ? '0' : v < 10 ? v.toFixed(1) : Math.round(v).toLocaleString('en-US');
  }
  const dens = v => (v == null || Number.isNaN(v) ? '—' : densNum(v) + ' /mm²');
  const pmDens = (mean, sem) => (mean == null || Number.isNaN(mean) ? '—'
    : densNum(mean) + (sem != null && !Number.isNaN(sem) && mean !== 0 ? ` ± ${densNum(sem)}` : '') + ' /mm²');
  /** p as it is reported: three decimals, never "0". */
  const pval = p => (p == null ? '—' : p < 0.001 ? '<0.001' : p.toFixed(3));
  /** A difference in percentage points, keeping small values readable. */
  function pp(v) {
    if (v == null || Number.isNaN(v)) return '—';
    const a = Math.abs(v);
    const s = a === 0 ? '0' : a < 0.01 ? a.toFixed(4) : a < 1 ? a.toFixed(3) : a.toFixed(2);
    return (v < 0 ? '−' : '') + s;
  }

  // The two quantities the page can show. Density: plaques per mm² of tissue;
  // linear below 100 /mm² (one plaque in a 100 × 100 µm field), log above.
  const METRIC = {
    burden: {
      mean: 'mean_burden', sem: 'sem_burden', one: pct, pm, title: 'Burden against the cut',
      sub: 'Plaque burden, % of field', shiftHead: 'Shift, points',
      shiftNote: 'Shift = Hodges–Lehmann difference in burden (percentage points), with its distribution-free interval. ',
      shift: pp, floor: 20,
      y: top => ({ scale: 'symlog', linthresh: 0.01, min: -0.002, max: top,
                   ticks: [0, 0.01, 0.1, 1, 10].concat(top > 50 ? [100] : []), fmt: v => (v === 0 ? '0' : String(v)) }),
    },
    density: {
      mean: 'mean_density', sem: 'sem_density', one: dens, pm: pmDens, title: 'Plaque density against the cut',
      sub: 'Plaque density, plaques per mm² of tissue', shiftHead: 'Shift, /mm²',
      shiftNote: 'Shift = Hodges–Lehmann difference in density (plaques per mm²), with its distribution-free interval. ',
      shift: v => (v == null || Number.isNaN(v) ? '—' : (v < 0 ? '−' : '') + densNum(Math.abs(v))), floor: 5000,
      y: top => ({ scale: 'symlog', linthresh: 100, min: -20, max: top,
                   ticks: [0, 100, 1000, 10000].concat(top > 50000 ? [100000] : []),
                   fmt: v => (v === 0 ? '0' : v >= 1000 ? (v / 1000) + 'k' : String(v)) }),
    },
  };
  const M = () => METRIC[st.metric];

  // ---------------------------------------------------------------- loading
  async function show() {
    if (!st.loadedOnce) await reload();
    else render();
  }

  const q = () => (st.source ? '&source=' + encodeURIComponent(st.source) : '');

  /** Load the cohort description, then the current option and its fields.
   *  Never rejects: failures are reported on screen, and `loadedOnce` stays
   *  false so the next visit to the page tries again. */
  async function reload() {
    const my = ++st.seqInfo;
    let info;
    try {
      info = await api('/api/cohort?' + q().slice(1));
    } catch (err) {
      if (my !== st.seqInfo) return;
      // The chosen source vanished (its folder was removed): fall back to the default.
      if (st.source) { st.source = null; return reload(); }
      App.toast('Cohort data unavailable: ' + err.message, 'err');
      return;
    }
    if (my !== st.seqInfo) return;   // a newer reload is under way
    st.info = info;
    renderJob(st.info.job);
    const has = st.info.available;
    $('co-empty').classList.toggle('hidden', has);
    $('co-content').classList.toggle('hidden', !has);
    $('co-export').disabled = !has;
    $('co-variant').disabled = !has;
    $('co-cut-brain').disabled = !has;
    $('co-cut-eye').disabled = !has;
    renderSources();
    showError(null);
    if (!has) { st.loadedOnce = true; return; }
    st.source = st.info.source.kind;

    const sel = $('co-variant');
    const ids = st.info.variants.map(v => v.id);
    if (!ids.includes(st.variant)) {
      const dv = st.info.default_variant;
      st.variant = ids.includes(dv) ? dv : ids.includes('current') ? 'current' : ids[0];
    }
    sel.innerHTML = '';
    st.info.variants.forEach(v => {
      const o = document.createElement('option');
      o.value = v.id;
      o.textContent = v.label;
      o.title = v.description;
      sel.appendChild(o);
    });
    sel.value = st.variant;
    renderMetricSeg();

    const cuts = st.info.cuts;
    const at = (v, fallback) => { const i = cuts.findIndex(c => near(c, v)); return i >= 0 ? i : fallback; };
    const valid = i => i != null && i >= 0 && i < cuts.length;
    // The server's default is the frozen detector's cut (config); there is no
    // second copy of it here to drift.
    const dflt = st.info.default_cuts;
    if (!valid(st.brainIdx)) st.brainIdx = at(dflt.Brain, 0);
    if (!valid(st.eyeIdx)) st.eyeIdx = at(dflt.Eye, 0);
    [['co-cut-brain', st.brainIdx], ['co-cut-eye', st.eyeIdx]].forEach(([id, i]) => {
      $(id).max = cuts.length - 1;
      $(id).value = i;
    });

    const s = st.info.source;
    const when = s.when;
    $('co-showing').textContent = s.kind === 'sweep'
      ? `Showing all analysed fields: ${s.n_fields} fields from ${s.n_mice} mice (sensitivity sweep script, run ${when}).`
      : `Showing the fields in this folder: ${s.n_fields} fields from ${s.n_mice} mice (recomputed in this app, ${when}).`;
    $('co-showing').title = s.dir;
    try {
      await loadVariant();
    } catch (err) {
      if (my !== st.seqInfo) return;
      // Do not leave the previous source's charts under this source's header.
      st.summary = null;
      st.fields = null;
      showError('The cohort results could not be loaded: ' + err.message +
                ' Switch page and back, or Recompute, to try again.');
      App.toast('Cohort results unavailable: ' + err.message, 'err');
      return;
    }
    if (my === st.seqInfo) st.loadedOnce = true;
  }

  /** A load failure stays on the page (not only in a toast); null clears it. */
  function showError(text) {
    const box = $('co-error');
    if (!box) return;
    box.textContent = text || '';
    box.classList.toggle('hidden', !text);
    if (text) $('co-content').classList.add('hidden');
  }

  async function loadVariant() {
    const my = ++st.seqVariant;
    const r = await api('/api/cohort/summary?variant=' + encodeURIComponent(st.variant) + q());
    if (my !== st.seqVariant) return;   // another option or source was chosen meanwhile
    st.summary = r.rows;
    st.tests = { burden: r.tests || [], density: r.tests_density || [] };
    showError(null);
    if (st.info && st.info.available) $('co-content').classList.remove('hidden');
    await loadFields();
  }

  async function loadFields() {
    const my = ++st.seqFields;
    const b = brainCut(), e = eyeCut();
    readouts();
    const r = await api(`/api/cohort/fields?variant=${encodeURIComponent(st.variant)}` +
                        `&brain_cut=${b}&eye_cut=${e}` + q());
    // Superseded by a newer cut, option or source (each starts a new request).
    if (my !== st.seqFields) return;
    st.fields = r.rows;
    render();
  }

  // ---------------------------------------------------------------- render
  function seriesFor(tissue, geno) {
    const rows = st.summary.filter(r => r.Tissue === tissue && r.Genotype === geno);
    const byCut = new Map(rows.map(r => [r.cut.toFixed(4), r]));
    return st.info.cuts.map(c => byCut.get(c.toFixed(4)) || null);
  }

  function readouts() {
    $('co-cut-brain-readout').textContent = sig(brainCut());
    $('co-cut-eye-readout').textContent = sig(eyeCut());
    $('co-table-cut').textContent = near(brainCut(), eyeCut())
      ? `cut ${sig(brainCut())}`
      : `brain cut ${sig(brainCut())}, eye cut ${sig(eyeCut())}`;
  }

  /** The exact test for one tissue at that tissue's current cut. */
  function testFor(tissue) {
    const c = cutFor(tissue);
    return ((st.tests && st.tests[st.metric]) || []).find(t => t.Tissue === tissue && near(t.cut, c)) || null;
  }

  /** Rows of the statistics table: the tissues the server returned tests for,
   *  in page order (the pooled eyes last), else the usual four. */
  function statsTissues() {
    const LABEL = { Retina: 'Both eyes' };
    const fallback = ['Brain', 'L-Eye', 'R-Eye', 'Retina'];
    const tests = (st.tests && st.tests[st.metric]) || [];
    const found = [...new Set(tests.map(t => t.Tissue).filter(Boolean))];
    const order = ((st.info && st.info.tissues) || []).concat(fallback);
    const rank = x => { const i = order.indexOf(x); return i < 0 ? order.length : i; };
    return (found.length ? found.sort((a, b) => rank(a) - rank(b)) : fallback)
      .map(x => [x, LABEL[x] || x]);
  }

  /** "With 3 wild-type mice the smallest possible p is …", from the group
   *  sizes the tests report (n_WT); left out when there are no tests. */
  function floorSentence(floors, nWT) {
    if (!floors.size) return '';
    const ns = [...nWT].sort((a, b) => a - b);
    const wt = !ns.length ? 'these group sizes'
      : ns.length === 1 ? `${ns[0]} wild-type ${ns[0] === 1 ? 'mouse' : 'mice'}`
      : `${ns[0]}–${ns[ns.length - 1]} wild-type mice`;
    return `With ${wt} the smallest possible p is ${[...floors].join(', ')}, so p stops improving early; `;
  }

  function renderStats() {
    const t = $('co-stats');
    t.innerHTML = '';
    const head = t.createTHead().insertRow();
    [['Tissue'], ['Cut', 'num'], ['Mice, 5xFAD vs WT', 'num'], ['p (exact)', 'num'],
     ["Cliff's δ", 'num'], [M().shiftHead, 'num'], ['Interval', 'num']].forEach(([name, cls]) => {
      const th = document.createElement('th');
      th.textContent = name;
      if (cls) th.className = cls;
      head.appendChild(th);
    });
    const body = t.createTBody();
    const floors = new Set();
    const nWT = new Set();
    statsTissues().forEach(([tissue, label]) => {
      const r = testFor(tissue);
      const tr = body.insertRow();
      const cells = r ? [
        [label], [sig(cutFor(tissue)), 'num'], [`${r.n_FAD} vs ${r.n_WT}`, 'num'],
        [pval(r.p_exact), 'num' + (r.p_exact <= 0.05 ? ' p-strong' : '')],
        [r.cliffs_delta.toFixed(2), 'num'], [M().shift(r.HL_shift), 'num'],
        [r.HL_lo == null ? '—' : `${M().shift(r.HL_lo)} to ${M().shift(r.HL_hi)} (${(r.HL_level * 100).toFixed(1)}%)`, 'num'],
      ] : [[label], ['—', 'num'], ['—', 'num'], ['—', 'num'], ['—', 'num'], ['—', 'num'], ['—', 'num']];
      cells.forEach(([text, cls]) => {
        const td = tr.insertCell();
        td.textContent = text;
        if (cls) td.className = cls;
      });
      if (r) {
        tr.title = `U = ${r.U}; 5xFAD mean ${M().one(r.FAD_mean)}, wild-type mean ${M().one(r.WT_mean)}`;
        floors.add(`${pval(r.p_floor)} with ${r.n_FAD} vs ${r.n_WT} mice`);
        if (r.n_WT != null) nWT.add(r.n_WT);
      }
    });
    $('co-stats-note').textContent =
      M().shiftNote +
      floorSentence(floors, nWT) +
      "Cliff's δ (−1 to 1) shows how completely the groups separate. Fix the cuts before reading p: " +
      'choosing them by their p-value makes the difference look stronger than it is.';
  }

  function render() {
    if (!st.info || !st.info.available || !st.summary) return;
    readouts();
    renderStats();
    const mt = M();
    $('co-title').textContent = mt.title;

    const nMice = geno => Math.max(0, ...st.summary.filter(r => r.Genotype === geno.id && r.Tissue !== 'Retina').map(r => r.n_mice));
    Charts.legend($('co-legend'), [
      ...GENO.map(g => ({ color: g.color, label: `${g.label} (${nMice(g)} mice)` })),
      { color: 'var(--text-3)', label: '± SEM', band: true },
    ]);

    const host = $('co-charts');
    host.innerHTML = '';
    const top = Math.max(mt.floor, ...st.summary.map(r => (r[mt.mean] || 0) + (r[mt.sem] || 0)));

    st.info.tissues.forEach(tissue => {
      const card = document.createElement('section');
      card.className = 'co-card';
      const head = document.createElement('div');
      head.className = 'co-card-head';
      const h = document.createElement('h3');
      h.textContent = tissue;
      head.appendChild(h);
      const read = document.createElement('div');
      read.className = 'co-read';
      head.appendChild(read);
      card.appendChild(head);

      const per = GENO.map(g => ({ g, rows: seriesFor(tissue, g.id) }));
      const ci = idxFor(tissue);
      const c = cutFor(tissue);
      per.forEach(({ g, rows }) => {
        const r = rows[ci];
        const line = document.createElement('div');
        line.className = 'co-read-row';
        const key = document.createElement('span');
        key.className = 'key';
        key.style.background = g.color;
        const val = document.createElement('b');
        val.textContent = r ? mt.pm(r[mt.mean], r[mt.sem]) : '—';
        const lab = document.createElement('span');
        lab.textContent = r ? `${g.label} · ${r.fields_detected}/${r.n_fields} fields detected` : g.label;
        line.append(key, val, lab);
        read.appendChild(line);
      });
      const test = testFor(tissue);
      const pline = document.createElement('div');
      pline.className = 'co-read-row';
      pline.textContent = test
        ? `Cut ${sig(c)} · p = ${pval(test.p_exact)} · δ = ${test.cliffs_delta.toFixed(2)}`
        : `Cut ${sig(c)}`;
      read.appendChild(pline);

      const burden = document.createElement('div');
      burden.className = 'co-chart';
      const det = document.createElement('div');
      det.className = 'co-chart small';
      const sub = document.createElement('div');
      sub.className = 'co-sub';
      sub.textContent = 'Fields with any detection';
      const sub0 = document.createElement('div');
      sub0.className = 'co-sub';
      sub0.textContent = mt.sub;
      card.append(sub0, burden, sub, det);
      host.appendChild(card);

      const xs = st.info.cuts;
      const xticks = xTicks(xs);
      const tipTitle = i => `Cut ${sig(xs[i])}`;
      const pick = x => setCut(EYES.has(tissue) ? 'eye' : 'brain', xs.findIndex(v => near(v, x)));
      Charts.line(burden, {
        xs, height: 190, marker: c, onPick: pick, title: tipTitle,
        label: `${tissue}: ${mt.sub} against the cut, 5xFAD and wild-type`,
        x: { ticks: xticks, fmt: v => `+${v}σ` },
        y: mt.y(top),
        series: per.map(({ g, rows }) => ({
          label: g.label, color: g.color,
          ys: rows.map(r => (r ? r[mt.mean] : null)),
          lo: rows.map(r => (r && r[mt.sem] != null ? Math.max(0, r[mt.mean] - r[mt.sem]) : null)),
          hi: rows.map(r => (r && r[mt.sem] != null ? r[mt.mean] + r[mt.sem] : null)),
        })),
        tooltip: i => per.map(({ g, rows }) => ({
          color: g.color,
          value: rows[i] ? mt.pm(rows[i][mt.mean], rows[i][mt.sem]) : '—',
          label: rows[i] ? `${g.label}, ${rows[i].n_mice} mice` : g.label,
        })),
      });
      Charts.line(det, {
        xs, height: 120, marker: c, onPick: pick, title: tipTitle,
        label: `${tissue}: percentage of fields with any detection against the cut`,
        x: { ticks: xticks, fmt: v => `+${v}σ`, title: 'Cut, +kσ (lower = more sensitive)' },
        y: { scale: 'linear', min: 0, max: 100, ticks: [0, 50, 100], fmt: v => v + '%' },
        series: per.map(({ g, rows }) => ({
          label: g.label, color: g.color, ys: rows.map(r => (r ? r.pct_fields_detected : null)),
        })),
        tooltip: i => per.map(({ g, rows }) => ({
          color: g.color,
          value: rows[i] ? `${Math.round(rows[i].pct_fields_detected)}%` : '—',
          label: rows[i] ? `${g.label}, ${rows[i].fields_detected} of ${rows[i].n_fields} fields` : g.label,
        })),
      });
    });

    renderTable();
  }

  /** X-axis ticks: the whole-σ cuts inside the sweep grid the server returned
   *  (2–8 of them), else its two ends; +1σ…+5σ when the grid is unknown. */
  function xTicks(cuts) {
    const fin = (cuts || []).filter(Number.isFinite);
    if (!fin.length) return [1, 2, 3, 4, 5];
    const lo = Math.min(...fin), hi = Math.max(...fin);
    const whole = [];
    for (let v = Math.ceil(lo); v <= Math.floor(hi); v++) whole.push(v);
    return whole.length >= 2 && whole.length <= 8 ? whole : lo === hi ? [lo] : [lo, hi];
  }

  /** Burden or density. Density needs a sweep that recorded it (22 Oct 2026 on). */
  function renderMetricSeg() {
    const ok = !!(st.info && st.info.has_density);
    if (!ok) st.metric = 'burden';
    document.querySelectorAll('#co-metric-seg .seg-btn').forEach(b => {
      const on = b.dataset.metric === st.metric;
      b.classList.toggle('active', on);
      b.setAttribute('aria-checked', String(on));
      if (b.dataset.metric === 'density') {
        b.disabled = !ok;
        b.title = ok ? 'Number of plaques per mm² of tissue'
          : 'These results have no plaque density yet: Recompute, or re-run the sensitivity sweep';
      }
    });
  }

  /** The source switch: only when both results exist, labelled with real counts and dates. */
  function renderSources() {
    const seg = $('co-source-seg');
    const sources = (st.info && st.info.sources) || [];
    seg.innerHTML = '';
    seg.classList.toggle('hidden', sources.length < 2);
    if (sources.length < 2) return;
    const active = st.info.source ? st.info.source.kind : st.info.default_source;
    sources.forEach(s => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'seg-btn' + (s.kind === active ? ' active' : '');
      b.setAttribute('role', 'radio');
      b.setAttribute('aria-checked', String(s.kind === active));
      b.textContent = s.label;
      b.title = s.dir;
      b.addEventListener('click', () => {
        if (s.kind === st.source) return;
        st.source = s.kind;
        reload();
      });
      seg.appendChild(b);
    });
  }

  function renderTable() {
    const t = $('co-table');
    t.innerHTML = '';
    if (!st.fields) return;
    const cols = [
      ['Mouse', r => r.MouseID], ['Genotype', r => (r.Genotype === 'FAD' ? '5xFAD' : 'Wild-type')],
      ['Tissue', r => r.Tissue], ['Slice', r => r.Slice], ['File', r => r.Filename],
      ['Plaques', r => r.Plaque_Count, 'num'], ['Plaques / mm²', r => densNum(r.Plaque_Density_per_mm2), 'num'],
      ['Burden', r => pct(r.Plaque_Burden_Pct), 'num'],
    ];
    const thead = t.createTHead().insertRow();
    cols.forEach(([name, , cls]) => {
      const th = document.createElement('th');
      th.textContent = name;
      if (cls) th.className = cls;
      thead.appendChild(th);
    });
    const body = t.createTBody();
    st.fields.forEach(r => {
      const tr = body.insertRow();
      cols.forEach(([, get, cls]) => {
        const td = tr.insertCell();
        td.textContent = get(r);
        if (cls) td.className = cls;
      });
      const fov = Sidebar.findByFilename(r.Filename);
      if (fov) {
        tr.className = 'link';
        tr.title = `Open ${r.Filename} in Review`;
        tr.tabIndex = 0;
        const open = () => App.openFov(fov);
        tr.addEventListener('click', open);
        tr.addEventListener('keydown', e => { if (e.key === 'Enter') open(); });
      }
    });
  }

  function setCut(which, i) {
    if (i < 0 || !st.info) return;
    if (which === 'brain') { st.brainIdx = i; $('co-cut-brain').value = i; }
    else { st.eyeIdx = i; $('co-cut-eye').value = i; }
    render();          // charts and statistics move at once; the table follows
    loadFields().catch(err => App.toast('Could not load fields: ' + err.message, 'err'));
  }

  // ---------------------------------------------------------------- actions
  async function exportCsv() {
    try {
      const r = await api('/api/cohort/export', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ variant: st.variant, brain_cut: brainCut(), eye_cut: eyeCut(), source: st.source }),
      });
      App.toast('Exported ' + r.fields.split(/[\\/]/).pop() + ' with its summary and statistics to ' +
                r.fields.replace(/[\\/][^\\/]+$/, ''), 'ok');
    } catch (err) {
      App.toast('Export failed: ' + err.message, 'err');
    }
  }

  async function recompute() {
    const ok = await Modal.confirm({
      title: 'Recompute the sweep?',
      body: 'Runs the detector on every field this app can see, for every option and every cut. ' +
            'It runs in the background (about a minute per 100 fields on a laptop); the current numbers stay until it finishes. ' +
            'Results go to output/cohort_view.',
      confirmLabel: 'Recompute',
    });
    if (!ok) return;
    try {
      const job = await api('/api/cohort/recompute', { method: 'POST' });
      renderJob(job);
      poll();
    } catch (err) {
      App.toast('Recompute not started: ' + err.message, 'err');
    }
  }

  function renderJob(job) {
    const running = !!job && (job.state === 'queued' || job.state === 'running');
    $('co-progress').classList.toggle('hidden', !running);
    $('co-recompute').disabled = running;
    if (running) {
      $('co-progress-text').textContent = `Recomputing… ${job.completed} of ${job.total} fields`;
      $('co-progress-fill').style.width = (job.total ? job.completed / job.total * 100 : 0) + '%';
      if (!st.polling) poll();
    }
  }

  // A failed status check is retried, more slowly each time, up to this many
  // in a row; then the page says so instead of polling forever.
  const POLL_MS = 1000;
  const POLL_MAX_ERRORS = 10;

  function poll(delay) {
    clearTimeout(st.polling);
    st.polling = setTimeout(async () => {
      st.polling = null;
      let job = null;
      try {
        job = await api('/api/cohort/recompute');
        st.pollErrors = 0;
      } catch (err) {
        if (++st.pollErrors <= POLL_MAX_ERRORS) {
          poll(Math.min(10000, POLL_MS * 2 ** st.pollErrors));   // 2 s, 4 s, 8 s, then every 10 s
          return;
        }
        st.pollErrors = 0;
        renderJob(null);
        App.toast('Lost contact with the recompute job (' + err.message +
                  '). It may still be running; reload the page to check.', 'err');
        return;
      }
      if (job && (job.state === 'queued' || job.state === 'running')) { renderJob(job); poll(); return; }
      renderJob(job);
      if (job && job.state === 'done') {
        // The operator asked for this result, so show it, and say how to go
        // back: the switch above keeps the full cohort one click away.
        st.source = 'app';
        await reload();
        const both = st.info && st.info.sources && st.info.sources.length > 1;
        App.toast(`Recomputed ${job.total} fields and showing them.` +
                  (both ? ' "All analysed fields" above switches back.' : ''), 'ok');
      } else if (job && job.state === 'error') {
        App.toast('Recompute failed: ' + job.error, 'err');
      }
    }, delay || POLL_MS);
  }

  function init() {
    $('co-variant').addEventListener('change', e => {
      st.variant = e.target.value;
      loadVariant().catch(err => App.toast('Could not load option: ' + err.message, 'err'));
    });
    $('co-cut-brain').addEventListener('input', e => setCut('brain', +e.target.value));
    $('co-cut-eye').addEventListener('input', e => setCut('eye', +e.target.value));
    document.querySelectorAll('#co-metric-seg .seg-btn').forEach(b => b.addEventListener('click', () => {
      if (b.disabled || b.dataset.metric === st.metric) return;
      st.metric = b.dataset.metric;
      renderMetricSeg();
      render();
    }));
    $('co-export').addEventListener('click', exportCsv);
    $('co-recompute').addEventListener('click', recompute);
    let rz = null;
    window.addEventListener('resize', () => {
      if (App.page !== 'cohort') return;
      clearTimeout(rz);
      rz = setTimeout(render, 120);
    });
  }

  return { init, show, reload };
})();
