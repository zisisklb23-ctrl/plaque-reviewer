/* Sidebar: Mouse -> Tissue -> FOV tree, status icons, search, progress. */
const Sidebar = (() => {
  let tree = null;
  let flat = [];      // flattened FOV list, for ←/→ navigation
  let terms = [];     // filter words; every one must match
  // Collapsed mice ("FAD3") and tissues ("FAD3/Brain"). Kept outside the DOM
  // because every status change re-renders the tree, which used to re-expand
  // everything the operator had folded away.
  const collapsed = new Set();

  const STATUS_TITLE = {
    unprocessed: 'Not reviewed yet',
    segmented: 'Not reviewed yet',
    reviewed: 'Corrections saved',
    flagged: 'Flagged for another look',
    corrupt: 'Saved corrections cannot be read — see the warning above the list',
  };

  /** Create an element with a class and (safe) text. Never innerHTML with data:
   *  file names come from disk and from uploads. */
  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  async function load() {
    const r = await fetch('/api/files/scan');
    if (!r.ok) {
      let detail = 'the field list could not be loaded (' + r.status + ')';
      try { detail = (await r.json()).detail || detail; } catch (_) { /* non-JSON */ }
      throw new Error(detail);
    }
    tree = await r.json();
    rebuildFlat();
    render();
    return tree;
  }

  function rebuildFlat() {
    flat = [];
    tree.mice.forEach(m => m.tissues.forEach(t => t.fovs.forEach(f =>
      flat.push(Object.assign({ mouse: m.id, tissue: t.name }, f)))));
  }

  /** Word-wise match, so "FAD3 brain s2" finds FAD3 / Brain / S2 even though
   *  those words are not adjacent anywhere. */
  function matches(f) {
    if (!terms.length) return true;
    const hay = `${f.mouse} ${f.tissue} ${f.tissue.replace('-', '')} ${f.filename} ${f.slice_id} ${f.fov}`.toLowerCase();
    return terms.every(t => hay.includes(t));
  }

  function setStatus(thsPath, status, corrected) {
    if (!tree) return;
    tree.mice.forEach(m => m.tissues.forEach(t => t.fovs.forEach(f => {
      if (f.ths_path !== thsPath) return;
      f.status = status;
      if (corrected !== undefined) f.corrected = corrected;
      else if (status === 'reviewed') f.corrected = true;
    })));
    rebuildFlat();
    render();
  }

  /** Current review status of a FOV, or null if it is not in the tree. */
  function statusOf(thsPath) {
    const f = flat.find(x => x.ths_path === thsPath);
    return f ? f.status : null;
  }

  function find(thsPath) { return flat.find(x => x.ths_path === thsPath) || null; }

  /** The FOV with this file name (the cohort table links to it), or null. */
  function findByFilename(name) {
    return flat.find(f => f.filename === name && f.kind === 'cohort') || null;
  }

  /** Progress over the ANALYSED cohort only: excluded fields, phantoms,
   *  uploads, extra read-only (staging) folders and fields without a 580
   *  file are not counted. */
  function progress() {
    const analysed = flat.filter(f => !f.excluded && f.has_af);
    const done = analysed.filter(f => f.corrected || f.status === 'reviewed').length;
    const pct = analysed.length ? done / analysed.length * 100 : 0;
    document.getElementById('progress-text').textContent =
      `${done} of ${analysed.length} analysed fields reviewed`;
    document.getElementById('progress-fill').style.width = pct + '%';
    const bar = document.querySelector('.progress-block .progress-bar');
    if (bar) bar.setAttribute('aria-valuenow', String(Math.round(pct)));

    const alert = document.getElementById('tree-alert');
    const bad = (tree && tree.corrupt_fovs) || [];
    alert.classList.toggle('hidden', !bad.length);
    alert.textContent = bad.length
      ? `${bad.length === 1 ? 'One field has' : bad.length + ' fields have'} saved corrections that cannot be read ` +
        `(${bad.join(', ')}). They were left untouched; open the field to see where the file is.`
      : '';
  }

  function folder(row, kids, key) {
    const apply = () => {
      const shut = collapsed.has(key) && !terms.length;   // a filter shows its hits
      kids.classList.toggle('hidden', shut);
      row.classList.toggle('collapsed', shut);
      row.setAttribute('aria-expanded', String(!shut));
    };
    row.addEventListener('click', () => {
      if (collapsed.has(key)) collapsed.delete(key); else collapsed.add(key);
      apply();
    });
    row.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); row.click(); }
    });
    apply();
  }

  function fovRow(f) {
    // Struck through only for cohort fields left out of the analysis; uploads
    // phantoms and staging fields are simply not cohort data, which their
    // group/tag says.
    const row = el('div', 'tree-row fov-row' + (f.excluded && f.kind === 'cohort' ? ' excluded' : ''));
    row.dataset.path = f.ths_path;
    row.setAttribute('role', 'treeitem');
    row.tabIndex = 0;
    const statusText = (STATUS_TITLE[f.status] || f.status) +
      (f.status === 'flagged' && f.corrected ? ' (corrections saved)' : '');
    row.setAttribute('aria-label', `${f.filename}, ${statusText}${f.excluded ? ', not analysed' : ''}`);
    row.title = f.excluded ? `${f.filename}\n${f.excluded}` : f.filename;

    const dot = el('span', `status-dot status-${f.status}`);
    dot.title = statusText;
    row.appendChild(dot);
    row.appendChild(el('span', 'label', f.kind === 'upload' ? f.slice_id : `${f.slice_id} ${f.fov}`.trim()));
    if (!f.has_af) {
      const tag = el('span', 'tag tag-warn', 'no 580');
      tag.title = 'The 580 nm file is missing, so this field cannot be analysed';
      row.appendChild(tag);
    } else if (f.excluded && f.kind === 'cohort') {
      const tag = el('span', 'tag', 'excluded');
      tag.title = f.excluded;
      row.appendChild(tag);
    } else if (f.kind === 'phantom') {
      const tag = el('span', 'tag', 'phantom');
      tag.title = f.excluded;
      row.appendChild(tag);
    } else if (f.kind === 'staging') {
      // Files from an extra read-only folder: reviewable and exportable, but
      // exported to the non-cohort table and not part of the analysis.
      const tag = el('span', 'tag', 'not in cohort');
      tag.title = f.excluded || 'From an extra read-only folder; exported to the non-cohort table';
      row.appendChild(tag);
    }
    row.addEventListener('click', () => App.openFov(f));
    row.addEventListener('keydown', e => {
      if (e.key === 'Enter') { e.preventDefault(); App.openFov(f); }
    });
    row.addEventListener('contextmenu', e => { e.preventDefault(); contextMenu(e, f); });
    return row;
  }

  function render() {
    const host = document.getElementById('file-tree');
    host.innerHTML = '';
    if (!tree) return;

    let shown = 0;
    tree.mice.forEach(mouse => {
      const visible = mouse.tissues
        .map(t => ({ t, fovs: t.fovs.filter(f => matches({ mouse: mouse.id, tissue: t.name, ...f })) }))
        .filter(x => x.fovs.length);
      if (!visible.length) return;

      const node = el('div', 'tree-node');
      const row = el('div', 'tree-row mouse-row');
      row.tabIndex = 0;
      row.appendChild(el('span', 'caret', '▾'));
      row.appendChild(el('span', 'label', mouse.id));
      row.appendChild(el('span', 'tag', mouse.id === 'Uploads' ? 'not in cohort' : `${mouse.genotype} · ${mouse.fixative}`));
      node.appendChild(row);

      const kids = el('div', 'tree-children');
      visible.forEach(({ t, fovs }) => {
        const tNode = el('div', 'tree-node');
        const tRow = el('div', 'tree-row');
        tRow.tabIndex = 0;
        tRow.appendChild(el('span', 'caret', '▾'));
        tRow.appendChild(el('span', 'label', t.name));
        tRow.appendChild(el('span', 'tag', String(fovs.length)));
        tNode.appendChild(tRow);

        const fHost = el('div', 'tree-children');
        // Carry mouse and tissue on the FOV handed to the app: the sensitivity
        // readout needs the tissue to show the per-tissue cut in force.
        fovs.map(f => Object.assign({ mouse: mouse.id, tissue: t.name }, f))
          .forEach(f => { fHost.appendChild(fovRow(f)); shown++; });

        tNode.appendChild(fHost);
        kids.appendChild(tNode);
        folder(tRow, fHost, `${mouse.id}/${t.name}`);
      });

      node.appendChild(kids);
      host.appendChild(node);
      folder(row, kids, mouse.id);
    });

    if (!shown) {
      host.appendChild(el('div', 'empty', terms.length
        ? 'No field matches the filter.'
        : 'No image pairs found. Put 520/580 TIFF pairs in the data folder (see the README), or use "Open .tif pair…" below.'));
    }
    markActive(App.state.fov && App.state.fov.ths_path);
    progress();
  }

  function markActive(path) {
    document.querySelectorAll('.fov-row').forEach(r => {
      const on = r.dataset.path === path;
      r.classList.toggle('active', on);
      r.setAttribute('aria-selected', String(on));
    });
  }

  /** Right-click menu: the flag, without having to open the FOV first. */
  function contextMenu(e, fov) {
    document.querySelectorAll('.ctx-menu').forEach(m => m.remove());
    const menu = el('div', 'ctx-menu');
    menu.setAttribute('role', 'menu');
    menu.style.left = e.clientX + 'px';
    menu.style.top = e.clientY + 'px';
    const flagged = statusOf(fov.ths_path) === 'flagged';
    const items = [
      [flagged ? 'Clear flag' : 'Flag for another look', () => App.flagFov(fov, !flagged)],
    ];
    items.forEach(([label, fn]) => {
      const it = el('div', 'ctx-item', label);
      it.setAttribute('role', 'menuitem');
      it.addEventListener('click', () => { menu.remove(); fn(); });
      menu.appendChild(it);
    });
    document.body.appendChild(menu);
    setTimeout(() => document.addEventListener('click', () => menu.remove(), { once: true }), 0);
  }

  function step(delta) {
    const list = flat.filter(matches);
    if (!list.length) return;
    const cur = App.state.fov ? list.findIndex(f => f.ths_path === App.state.fov.ths_path) : -1;
    const next = list[Math.max(0, Math.min(list.length - 1, cur + delta))];
    if (next && (!App.state.fov || next.ths_path !== App.state.fov.ths_path)) {
      App.openFov(next);
      const row = document.querySelector(`.fov-row[data-path="${CSS.escape(next.ths_path)}"]`);
      if (row) row.scrollIntoView({ block: 'nearest' });
    }
  }

  function init() {
    const s = document.getElementById('search');
    s.addEventListener('input', () => {
      terms = s.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
      render();
    });
  }

  return { init, load, render, setStatus, statusOf, find, findByFilename, markActive, step,
           get tree() { return tree; } };
})();
