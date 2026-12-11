/* Application controller: state, API calls, and wiring. */
const App = (() => {

  const state = {
    fov: null,
    mask: null,          // Uint8Array, current working mask
    baseMask: null,      // mask the session history starts from (undo root)
    width: 0, height: 0,
    scale: 0,
    serverMetrics: null,
    // Pending correction operations. DERIVED from the undo tree by syncOps();
    // never appended to directly. See undo.js for why the log cannot be a
    // second, independently-maintained structure.
    ops: [],
    health: null,
    version: null,       // saved correction version on screen (null = none)
    modelInfo: null,     // post-filter result for the FOV on screen
    modelFiltered: false,
    learn: null,         // /api/learning/status
    page: 'review',      // 'review' | 'cohort'
    channels: null,      // /api/process/channels for the FOV on screen
    profileHidden: false,
    // Sensitivity preview. While `preview` is set the mask on screen is a
    // proposal from /api/threshold/preview, NOT the base the op log replays
    // onto, so editing, undo and Save are locked until Apply or Cancel.
    // `prevMask` is what Cancel puts back; `seq` drops stale responses.
    preview: null,
    previewK: null,      // k of the preview currently drawn (null until it arrives)
    kInForce: null,      // default k, or the k applied in this session
    // Monotonic request generation. Every asynchronous load increments it and
    // captures the value; a response whose generation is stale is discarded.
    // Without this, clicking two FOVs quickly can leave FOV B selected in the
    // sidebar while FOV A's mask and metrics are displayed — and corrections
    // would then be saved against the wrong acquisition.
    gen: 0,
    // Tissue mask (Uint8Array) when tissue does not fill the frame, else null.
    // Edits are clipped to it, exactly as the server's replay clips them.
    tissue: null,
    // Why the open field is outside the analysed cohort (null if it is in it),
    // its kind, and which correction version its exported row holds.
    excluded: null,
    kind: 'cohort',
    exportedVersion: null,
    // True while a save request is in flight. Save, undo, redo and every edit
    // are locked meanwhile: the response resets the history to the mask on
    // screen, so anything changed in between would look saved but not be.
    saving: false,
    // True while a model is training (one at a time).
    training: false,
    // Smoothing check (toolbar toggle, off by default, view only): the result
    // for the field on screen and the gen|field|k|version it was requested for.
    smooth: null,
    smoothKey: null,
    // True once a sensitivity has been applied in this session, so the check
    // asks for that cut; otherwise the server uses the cut the mask was made at.
    kApplied: false,
  };

  /** True if `myGen` is still the newest load. */
  const isCurrent = (myGen) => myGen === state.gen;
  const $ = id => document.getElementById(id);

  // ---------------------------------------------------------------- helpers
  function toast(msg, kind) {
    const t = $('toast');
    t.textContent = msg;
    t.className = 'toast ' + (kind || '');
    clearTimeout(toast._t);
    toast._t = setTimeout(() => t.classList.add('hidden'), kind === 'err' ? 8000 : 3500);
  }

  function busy(on, label) {
    $('busy-label').textContent = label || 'Working…';
    $('canvas-busy').classList.toggle('hidden', !on);
  }

  async function api(url, opts) {
    let r;
    try {
      r = await fetch(url, opts);
    } catch (_) {
      // fetch only rejects when the server cannot be reached at all.
      const e = new Error('the reviewer is not responding. Is its window still open? ' +
                          'Nothing on screen was lost; try again once it is running.');
      e.code = 'offline';
      throw e;
    }
    if (!r.ok) {
      let detail = r.statusText, code = null;
      try { const j = await r.json(); detail = j.detail || detail; code = j.code || null; } catch (_) { /* non-JSON */ }
      const e = new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
      e.code = code; e.status = r.status;
      throw e;
    }
    return r.json();
  }

  const fmtInt = v => Math.round(v).toLocaleString('en-US');

  const post = (url, body) => api(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  /** base64 bit-packed mask -> Uint8Array of 0/1, one byte per pixel. */
  function unpackMask(b64, w, h) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const out = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      out[i] = (bytes[i >> 3] >> (7 - (i & 7))) & 1;
    }
    return out;
  }

  const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

  // ---------------------------------------------------------------- rendering
  // Redraw is coalesced to one paint per animation frame. Painting the mask is
  // a full-frame ImageData rebuild (~1M pixels), and it was previously run
  // synchronously on EVERY pointermove — at pen sampling rates that is tens of
  // redundant full-frame rebuilds per frame, which is what made drawing feel
  // sluggish on the tablet. Coalescing keeps the visible result identical.
  let rafPending = false;
  function redraw() {
    if (!state.mask || rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => {
      rafPending = false;
      if (state.mask) CanvasView.drawMask(state.mask, Tools.selection);
    });
  }

  /** Recompute the op log from the undo tree. Call after ANY tree movement. */
  function syncOps() {
    state.ops = UndoTree.opsToCurrent();
    syncActionState();
    renderSmoothing();
  }

  /** Record an edit: pixel diff for undo, plus the op the server will replay.
   *
   *  Single entry point for every tool, so no tool can record a mask change
   *  without also recording how to reproduce it. */
  function commitEdit(beforeMask, label, op) {
    UndoTree.push(beforeMask, state.mask, label, op);
    redraw();
    syncOps();
    refreshLiveMetrics();
  }

  function refreshLiveMetrics() {
    if (!state.mask || !state.serverMetrics) return;
    if (!state.ops.length) {
      Metrics.render(state.serverMetrics, false, state.serverMetrics.Metric_Provenance);
      syncActionState();
      return;
    }
    const m = Metrics.compute(state.mask, state.width, state.height,
      state.scale, state.serverMetrics.Total_Area_um2);
    Metrics.render(m, true, state.serverMetrics.Metric_Provenance);
    syncActionState();
  }

  /** One quiet line under the canvas: what is on screen and where it came from. */
  function renderBanner() {
    const b = $('fov-banner');
    b.innerHTML = '';
    if (!state.fov) { b.classList.add('hidden'); return; }
    const add = (text, cls) => {
      const s = document.createElement('span');
      if (cls) s.className = cls;
      s.textContent = text;
      b.appendChild(s);
    };
    add(state.fov.filename, 'name');
    add(`${state.scale.toFixed(4)} µm/px`);
    // The subtraction weight is deliberately NOT shown: the dual-evidence
    // detector does not subtract channels, so the value has no bearing on the
    // mask or the numbers.
    add(state.version != null ? `Saved v${state.version}` : 'Not saved yet');
    // Corrections saved before the 26 Oct 2026 freeze were made on the August
    // detector and are replayed on it, so the field is shown on that detector.
    const frozen = state.health && state.health.detector_preset;
    if (state.detector && frozen && state.detector !== frozen) {
      add('August detector (corrections saved before the freeze)', 'warn');
    }
    const KIND_LABEL = {
      cohort: 'Excluded from analysis',
      phantom: 'Validation phantom',
      upload: 'Upload (not in cohort)',
      staging: 'Extra read-only folder (not in cohort)',
    };
    if (state.excluded) add(KIND_LABEL[state.kind] || 'Not in cohort', 'warn');
    const mi = state.modelInfo;
    if (mi && mi.applied) {
      add(mi.removed
        ? `Model v${mi.model_version} hid ${plural(mi.removed, 'region')} (view only)`
        : `Model v${mi.model_version}: nothing hidden`, mi.removed ? 'warn' : '');
    } else if (mi && !mi.applied) {
      add(`No ${state.fov.tissue} model yet`);
    }
    b.classList.remove('hidden');
  }

  // ---------------------------------------------------------------- actions
  /** Clear every FOV-scoped piece of state. Used on load failure. */
  function clearFovState() {
    state.fov = null;
    state.mask = null;
    state.baseMask = null;
    state.serverMetrics = null;
    state.ops = [];
    state.version = null;
    state.modelInfo = null;
    state.modelFiltered = false;
    endPreview();
    state.channels = null;
    state.smooth = null;
    state.smoothKey = null;
    state.tissue = null;
    state.excluded = null;
    state.kind = 'cohort';
    state.exportedVersion = null;
    Tools.clearSelection();
    CanvasView.clear();
    renderSmoothing();
    Metrics.clear();
    renderBanner();
    renderChannelPanel();
    $('undo-tree').innerHTML = '';
    $('saved-versions').innerHTML = '';
    Sidebar.markActive(null);
    renderLearn();
    syncActionState();
  }

  /** Open (or reload) a FOV. Resolves false if the operator kept their edits. */
  async function openFov(fov) {
    showPage('review');
    if (state.ops.length) {
      const ok = await Modal.confirm({
        title: 'Discard unsaved changes?',
        body: `${plural(state.ops.length, 'unsaved change')} on ${state.fov ? state.fov.filename : 'this FOV'} will be lost.`,
        confirmLabel: 'Discard',
        danger: true,
      });
      if (!ok) return false;
    }

    const myGen = ++state.gen;

    // Selection/edit/preview state belongs to the outgoing FOV; drop it
    // immediately so a slow load cannot leave the previous FOV's edits
    // addressable, and cancel any debounced preview queued against it.
    state.ops = [];
    endPreview();
    state.channels = null;
    CanvasView.clearChannels();
    state.smooth = null;
    state.smoothKey = null;
    CanvasView.setSmoothing(null);
    Tools.clearSelection();
    // Attestation is a statement about ONE FOV. Carrying the tick over to the
    // next one made its save attested without the operator saying so.
    $('attest').checked = false;
    Sidebar.markActive(fov.ths_path);
    busy(true, 'Segmenting…');

    try {
      const useModel = $('use-model').checked;
      const p = await post(`/api/process/single?use_model=${useModel}`, { ths_path: fov.ths_path });

      // A newer load started while this one was in flight: discard silently.
      if (!isCurrent(myGen)) return true;

      state.fov = fov;
      // A channel request started from a view tab while this load was in
      // flight was made for the PREVIOUS field; never show its images here.
      state.channels = null;
      CanvasView.clearChannels();
      state.width = p.width; state.height = p.height; state.scale = p.scale_um_px;
      state.serverMetrics = p.metrics;
      state.mask = unpackMask(p.mask_packed_b64, p.width, p.height);
      state.baseMask = Uint8Array.from(state.mask);
      state.version = p.correction_version;
      state.modelInfo = p.model_info || null;
      state.modelFiltered = !!(p.model_info && p.model_info.applied && p.model_info.removed);
      state.tissue = p.tissue_packed_b64 ? unpackMask(p.tissue_packed_b64, p.width, p.height) : null;
      state.excluded = p.excluded || null;
      state.kind = p.kind || 'cohort';
      state.exportedVersion = p.exported_version;
      state.detector = p.detector || null;

      CanvasView.setSize(p.width, p.height);
      await CanvasView.loadImage(p.raw_png_b64);
      if (!isCurrent(myGen)) return true;   // images are async too

      redraw();
      // The loaded mask already includes any saved corrections, so the history
      // starts empty against it: replaying saved ops again would double-apply.
      UndoTree.reset(p.correction_version != null ? `Saved v${p.correction_version}` : 'Automated mask');
      Metrics.render(p.metrics, false, p.metrics.Metric_Provenance);
      renderBanner();
      resetKSlider();
      renderLearn();
      syncOps();
      renderChannelPanel();
      loadSmoothing();   // no-op unless the check is on; never blocks the field
      await loadHistory(myGen);
      if (CanvasView.isChannelView()) await loadChannels(myGen);
    } catch (err) {
      if (!isCurrent(myGen)) return true;
      // Do not retain a FOV that failed to load: a later Save would target it.
      clearFovState();
      toast((err.code === 'corrupt_record' ? '' : 'Could not open ' + (fov.filename || 'this field') + ': ') +
            err.message, 'err');
    } finally {
      if (isCurrent(myGen)) busy(false);
    }
    return true;
  }

  async function save() {
    if (state.saving) return;   // one save at a time; a second would duplicate the version
    if (!state.fov) { toast('Open a FOV first.'); return; }
    if (state.preview) { toast('Apply or cancel the sensitivity preview first.'); return; }
    if (!state.ops.length) { toast('No changes to save.'); return; }

    // The server replays the op log onto a FRESH segmentation, which does not
    // include the model post-filter. Saving edits made on top of a filtered
    // mask would therefore stack them on a different base than the operator
    // saw. Refuse rather than silently persist a mask nobody reviewed.
    if (state.modelFiltered) {
      toast('Switch the model off before saving: corrections are replayed on the unfiltered mask.', 'err');
      return;
    }

    const attested = $('attest').checked;
    const msg = await Modal.prompt({
      title: 'Save corrections',
      body: `${plural(state.ops.length, 'change')} on ${state.fov.filename}.` +
            (attested ? ' Attested: kept regions will be usable as training examples.' : ''),
      label: 'Description',
      value: 'Manual review',
      confirmLabel: 'Save',
    });
    if (msg === null) return;
    // The prompt is async: a second Save may have started while it was open.
    if (state.saving || !state.ops.length) return;

    const myGen = state.gen;
    const target = state.fov;
    let conflictAfterSave = false;
    state.saving = true;
    syncActionState();
    busy(true, 'Saving…');
    try {
      const r = await post('/api/corrections/save', {
        ths_path: target.ths_path,
        corrections: state.ops,
        version_message: msg,
        attested,
        // The version these edits were made on (null = the automated mask).
        // The server refuses the save with 409 "version_conflict" if another
        // window has saved or reverted this field since.
        base_version: state.version == null ? null : state.version,
      });
      Sidebar.setStatus(target.ths_path, r.status);
      target.status = r.status;
      if (!isCurrent(myGen)) {
        toast(`Saved v${r.version} for ${target.filename}.`, 'ok');
        return;
      }
      // The saved mask is the new baseline: the ops are now persisted server
      // side, so the pending log must start empty again. Resetting the tree is
      // what clears it — the log is derived from the tree, not stored twice.
      state.baseMask = Uint8Array.from(state.mask);
      state.version = r.version;
      UndoTree.reset(`Saved v${r.version}`);
      state.serverMetrics = r.metrics;
      Metrics.render(r.metrics, false, r.metrics.Metric_Provenance);
      $('attest').checked = false;
      renderBanner();
      syncOps();
      loadSmoothing();
      await loadHistory(myGen);
      toast(`Saved v${r.version}${attested ? ' (attested)' : ''}.` +
            (state.exportedVersion != null && !state.excluded ? ' Export again to update the results table.' : ''), 'ok');
    } catch (err) {
      if (err.code === 'version_conflict') {
        conflictAfterSave = isCurrent(myGen) && state.fov === target;
      } else {
        toast('Not saved — ' + err.message + (err.code === 'offline' ? '' : ' Your edits are still on screen.'), 'err');
      }
    } finally {
      state.saving = false;
      if (isCurrent(myGen)) busy(false);
      syncActionState();
    }
    if (conflictAfterSave) await onVersionConflict(target);
  }

  /** The field was saved or reverted in another window since it was opened
   *  here. Never retried: the edits stay on screen, and only an explicit
   *  choice (plus openFov's own discard confirm) reloads the field. */
  async function onVersionConflict(target) {
    const reload = await Modal.confirm({
      title: 'Changed in another window',
      body: `${target.filename} was saved or reverted in another window after it was opened here, ` +
            'so this save was refused to avoid overwriting that work. Your unsaved edits are still here. ' +
            'Reload the field to see the current version (your unsaved edits will be discarded), ' +
            'or stay and keep working.',
      confirmLabel: 'Reload field…',
      cancelLabel: 'Stay and keep working',
    });
    if (!reload || state.fov !== target) return;
    await openFov(target);   // asks again before discarding the unsaved edits
  }

  async function loadHistory(myGen) {
    if (!state.fov) return;
    const gen = myGen === undefined ? state.gen : myGen;
    try {
      // encodeURIComponent, not encodeURI: the path is one route segment, and
      // encodeURI leaves '#' and '?' raw. A '#' anywhere in the folder path
      // (legal on Windows) would truncate the request at the fragment marker.
      const h = await api('/api/corrections/history/' + encodeURIComponent(state.fov.ths_path));
      if (!isCurrent(gen)) return;   // FOV changed while history was loading
      state.exportedVersion = h.exported_version;
      renderHistory(h);
    } catch (_) { renderHistory({ versions: [] }); }
    renderExportState();
  }

  /** One line under Save: is the results table up to date with what is saved? */
  function renderExportState() {
    const line = $('export-state');
    if (!line) return;
    line.classList.remove('warn');
    if (!state.fov) { line.textContent = ''; return; }
    if (state.excluded) {
      line.textContent = state.kind === 'cohort'
        ? 'Excluded from the analysis, so it is not exported to the results table.'
        : 'Not part of the cohort: Export writes to non_cohort_reviewed.csv.';
      if (state.kind === 'cohort') return;
    }
    const exp = state.exportedVersion, cur = state.version;
    let text;
    if (exp == null) text = cur == null ? 'Not exported yet.' : 'Saved but not exported yet.';
    else if ((exp || null) === (cur == null ? null : cur)) text = exp ? `Exported v${exp}: the results table is up to date.` : 'Exported (automated mask): up to date.';
    else { text = `The results table holds ${exp ? 'v' + exp : 'the automated mask'}, not ${cur == null ? 'the automated mask' : 'v' + cur}. Export to update it.`; line.classList.add('warn'); }
    line.textContent = (state.excluded ? line.textContent + ' ' : '') + text;
  }

  /** Saved versions get their own list. They used to share one element with
   *  the session's undo tree, so the first edit wiped the saved history off
   *  the screen and a reload wiped the session edits. */
  function renderHistory(h) {
    const host = $('saved-versions');
    host.innerHTML = '';
    if (!h.versions || !h.versions.length) {
      host.innerHTML = '<div class="empty">None yet</div>';
      return;
    }
    const byV = Object.fromEntries(h.versions.map(x => [x.version, x]));
    const depth = v => {
      let d = 0, cur = v;
      while (cur && cur.parent_version != null) { d++; cur = byV[cur.parent_version]; }
      return d;
    };
    h.versions.forEach(v => {
      const row = document.createElement('div');
      row.className = 'undo-node' + (v.version === h.active_version ? ' active' : '');
      row.style.paddingLeft = (8 + depth(v) * 10) + 'px';
      const burden = v.metrics_after && v.metrics_after.Plaque_Burden_Pct;
      row.innerHTML = `<span class="v">v${v.version}</span><span class="msg"></span>
        ${v.attested ? '<span class="att" title="Attested">✓</span>' : ''}
        ${v.version === h.exported_version ? '<span class="exp" title="This version is in the exported results table">exported</span>' : ''}
        <span class="v">${burden != null ? burden.toFixed(3) + '%' : ''}</span>`;
      row.querySelector('.msg').textContent = v.message || '(no description)';
      row.tabIndex = 0;
      row.setAttribute('role', 'button');
      row.addEventListener('keydown', e => {
        if (e.key !== 'Enter' && e.key !== ' ') return;
        e.preventDefault();
        if (v.version !== h.active_version) revert(v.version);
      });
      row.title = `${v.timestamp} · ${plural(v.n_operations, 'operation')}` +
        (v.parent_version != null ? ` · from v${v.parent_version}` : '') +
        (v.version === h.active_version ? ' · active' : ' · click to make active');
      row.addEventListener('click', () => { if (v.version !== h.active_version) revert(v.version); });
      host.appendChild(row);
    });
  }

  async function revert(version) {
    if (!state.fov || state.preview || state.saving) return;
    if (state.ops.length) {
      const ok = await Modal.confirm({
        title: `Go back to v${version}?`,
        body: `${plural(state.ops.length, 'unsaved change')} will be discarded. Saved versions are kept; a new edit after this starts a branch.`,
        confirmLabel: 'Discard and go back',
        danger: true,
      });
      if (!ok) return;
    }
    const myGen = state.gen;
    busy(true, 'Reverting…');
    try {
      const r = await post('/api/corrections/revert', { ths_path: state.fov.ths_path, version });
      const useModel = $('use-model').checked;
      const p = await post(`/api/process/single?use_model=${useModel}`, { ths_path: state.fov.ths_path });
      if (!isCurrent(myGen)) return;
      state.ops = [];
      state.version = r.version;   // the base the next save is checked against
      state.modelInfo = p.model_info || null;
      state.modelFiltered = !!(p.model_info && p.model_info.applied && p.model_info.removed);
      state.serverMetrics = state.modelFiltered ? p.metrics : r.metrics;
      state.mask = unpackMask(p.mask_packed_b64, p.width, p.height);
      state.baseMask = Uint8Array.from(state.mask);
      Tools.clearSelection();
      redraw();
      UndoTree.reset(`Saved v${version}`);
      Metrics.render(state.serverMetrics, false, state.serverMetrics.Metric_Provenance);
      resetKSlider();
      renderBanner();
      syncOps();
      loadSmoothing();
      await loadHistory(myGen);
      toast(`Now on v${version}. A new edit will branch from here.` +
            (state.exportedVersion != null && state.exportedVersion !== version && !(state.excluded && state.kind === 'cohort')
              ? ' The results table still holds the previous export: Export to update it.' : ''), 'ok');
    } catch (err) {
      if (isCurrent(myGen)) toast('Revert failed: ' + err.message, 'err');
    } finally {
      if (isCurrent(myGen)) busy(false);
    }
  }

  async function exportFov() {
    if (!state.fov) return;
    const myGen = state.gen;
    busy(true, 'Exporting…');
    try {
      const r = await post('/api/export/fov', { ths_path: state.fov.ths_path });
      if (isCurrent(myGen)) { state.exportedVersion = r.correction_version == null ? 0 : r.correction_version; await loadHistory(myGen); }
      toast((r.cohort ? 'Exported to the results table: ' : 'Exported (not cohort data) to ') + r.master_csv, 'ok');
    } catch (err) {
      toast('Not exported — ' + err.message, 'err');
    } finally { if (isCurrent(myGen)) busy(false); }
  }

  /** Review status of the open FOV (uploads are not in the tree). */
  function currentStatus() {
    if (!state.fov) return null;
    return Sidebar.statusOf(state.fov.ths_path) || state.fov.status || null;
  }

  async function flagFov(fov, flagged) {
    try {
      const r = await post('/api/corrections/flag', { ths_path: fov.ths_path, flagged });
      Sidebar.setStatus(fov.ths_path, r.status);
      fov.status = r.status;
      if (state.fov && state.fov.ths_path === fov.ths_path) state.fov.status = r.status;
      syncActionState();
      toast(flagged ? 'Flagged for another look.' : 'Flag cleared.', 'ok');
    } catch (err) { toast('Flag failed: ' + err.message, 'err'); }
  }

  async function train() {
    if (!state.fov) { toast('Open a FOV first — training is per tissue.'); return; }
    if (state.training) return;
    const tissue = state.fov.tissue;
    const myGen = state.gen;
    state.training = true;
    syncActionState();
    busy(true, `Training the ${tissue} model…`);
    let trained = false;
    try {
      const r = await post('/api/learning/train', { tissue });
      toast(`${tissue} model v${r.version}: ${(r.accuracy * 100).toFixed(0)}% ± ` +
            `${(r.accuracy_std * 100).toFixed(0)}% accuracy on unseen mice, from ` +
            `${r.n_samples} regions across ${r.n_mice} mice.`, 'ok');
      trained = true;
      await learnStatus();
    } catch (err) {
      toast('Not trained: ' + err.message, 'err');
    } finally {
      state.training = false;
      // Only clear the spinner this call put up: a field opened meanwhile
      // owns the overlay now.
      if (isCurrent(myGen)) busy(false);
      syncActionState();
    }
    // A model that is switched on should show its effect straight away, but
    // only on the same field, and without pulling the operator off another page.
    if (trained && isCurrent(myGen) && state.page === 'review' && $('use-model').checked &&
        state.fov && !state.ops.length && !state.preview && !state.saving) openFov(state.fov);
  }

  async function learnStatus() {
    try { state.learn = await api('/api/learning/status'); } catch (_) { /* non-fatal */ }
    renderLearn();
    syncActionState();
  }

  function renderLearn() {
    const el = $('learn-status');
    const s = state.learn;
    if (!el || !s) return;
    const describe = (t, v) => v
      ? `${t} model v${v.version}: ${v.accuracy != null ? (v.accuracy * 100).toFixed(0) + '% accuracy on unseen mice' : 'trained'}${v.n_samples ? `, ${v.n_samples} regions` : ''}.` +
        (v.reliable === false ? ' That is no better than chance, so it is not offered.' : '')
      : `No ${t} model yet.`;
    el.textContent = state.fov
      ? describe(state.fov.tissue, s[state.fov.tissue])
      : Object.entries(s).map(([t, v]) => describe(t, v)).join(' ');
  }

  async function onUseModel(e) {
    if (!state.fov) return;
    const ok = await openFov(state.fov);
    if (!ok) e.target.checked = !e.target.checked;   // operator kept their edits
  }

  // ---------------------------------------------------------------- undo/redo
  // Each of these moves the undo tree's cursor, so each must re-derive the op
  // log. Undo used to rewind the mask only: the operation stayed in the log and
  // the server faithfully replayed the edit the operator had just taken back.
  function undo() {
    if (!state.mask || state.preview || state.saving) return;
    if (UndoTree.undo(state.mask)) { redraw(); syncOps(); refreshLiveMetrics(); }
  }
  function redo() {
    if (!state.mask || state.preview || state.saving) return;
    if (UndoTree.redo(state.mask)) { redraw(); syncOps(); refreshLiveMetrics(); }
  }
  function restoreUndoNode(id) {
    if (!state.baseMask || state.preview || state.saving) return;
    Tools.clearSelection();
    state.mask = UndoTree.restore(id, state.baseMask);
    redraw();
    syncOps();
    refreshLiveMetrics();
  }

  // ---------------------------------------------------------------- threshold
  let kTimer = null;
  const defaultK = () => (state.health && state.health.ratio_k ? state.health.ratio_k : 1.0);

  /** The cut actually applied to this tissue, after per-tissue scaling.
   *
   *  Brain runs at a fraction of the slider value while the eyes run at it
   *  directly, so the number on the slider is NOT the number the detector uses.
   *  Showing both keeps that from being a hidden factor during review. */
  function effectiveK(k) {
    const scale = state.health && state.health.tissue_sensitivity_scale;
    const tissue = state.fov && state.fov.tissue;
    if (!scale || !tissue || scale[tissue] === undefined) return null;
    return k * scale[tissue];
  }

  function renderEffectiveK(k) {
    const el = $('k-effective');
    const eff = effectiveK(k);
    el.textContent = (eff === null || Math.abs(eff - k) < 1e-9)
      ? ''
      : `${state.fov.tissue} runs at +${Number(eff.toFixed(2))}σ (scaled from the slider).`;
  }

  function setSliderTo(k) {
    $('k-slider').value = Math.round(k * 10);
    $('k-readout').textContent = `+${k.toFixed(1)}σ`;
    renderEffectiveK(k);
  }

  function idleKHint() {
    $('k-hint').textContent = state.modelFiltered
      ? 'Switch the model off to change sensitivity.'
      : `Default +${defaultK().toFixed(1)}σ. Moving the slider only previews.`;
  }

  /** Back to the default cut for a freshly opened FOV. */
  function resetKSlider() {
    state.kInForce = defaultK();
    state.kApplied = false;
    endPreview();
    setSliderTo(state.kInForce);
    idleKHint();
  }

  /** Leave preview mode without touching the mask (callers decide that). */
  function endPreview() {
    clearTimeout(kTimer);
    state.preview = null;
    state.previewK = null;
    $('k-actions').classList.add('hidden');
    $('k-commit').disabled = true;
  }

  function onKInput() {
    const k = $('k-slider').value / 10;
    $('k-readout').textContent = `+${k.toFixed(1)}σ`;
    renderEffectiveK(k);
    if (!state.fov || !state.mask || state.saving) return;
    if (!state.preview) {
      // Enter preview mode: remember exactly what Cancel must restore.
      state.preview = { prevMask: Uint8Array.from(state.mask), seq: 0 };
      Tools.clearSelection();
      Tools.cancelGesture();
      $('k-actions').classList.remove('hidden');
      $('k-hint').textContent = 'Previewing…';
      syncActionState();
    }
    clearTimeout(kTimer);
    // Capture the generation NOW, not when the debounce fires. Otherwise a
    // timer scheduled against FOV A runs after switching to FOV B, reads the
    // new generation, and paints A's preview onto B.
    const reqGen = state.gen;
    const seq = ++state.preview.seq;
    kTimer = setTimeout(() => previewK(k, reqGen, seq), 300);   // debounce
  }

  async function previewK(k, reqGen, seq) {
    const fresh = () => isCurrent(reqGen) && state.preview && state.preview.seq === seq;
    if (!fresh()) return;
    try {
      const r = await post('/api/threshold/preview', { ths_path: state.fov.ths_path, k });
      // Dropped if the FOV changed, the preview was cancelled or applied, or
      // a newer slider position superseded this one.
      if (!fresh()) return;
      state.mask = unpackMask(r.mask_packed_b64, state.width, state.height);
      state.previewK = k;
      redraw();
      Metrics.render(r.metrics, true, 'threshold_preview');
      $('k-commit').disabled = false;
      $('k-hint').textContent = `Previewing +${k.toFixed(1)}σ. Apply makes it the starting mask; Cancel goes back.`;
      loadSmoothing();
    } catch (err) {
      if (fresh()) toast('Preview failed: ' + err.message, 'err');
    }
  }

  function cancelPreview() {
    if (!state.preview) return;
    state.mask = state.preview.prevMask;
    endPreview();
    setSliderTo(state.kInForce);
    idleKHint();
    redraw();
    refreshLiveMetrics();
    syncActionState();
    loadSmoothing();
  }

  async function commitK() {
    if (state.previewK == null || !state.fov || state.saving) return;
    const k = state.previewK;
    // The threshold op becomes the new ROOT of the history, not another entry
    // in it. On replay the server re-segments from scratch at the new k and
    // stacks later edits on that result — so any edit recorded BEFORE a
    // threshold op is silently discarded when the log is replayed. Applying a
    // sensitivity change genuinely does rebase the mask, so say so up front.
    // (A saved log ending in threshold_adjust threw away a dozen manual
    // corrections exactly this way.)
    const edits = state.ops.filter(o => o.type !== 'threshold_adjust').length;
    const saved = state.version != null;
    if (edits || saved) {
      const gen = state.gen;
      const parts = [];
      if (edits) parts.push(`${plural(edits, 'unsaved edit')} will be cleared`);
      if (saved) parts.push(`the corrections saved in v${state.version} will not be part of the new mask ` +
                            '(they stay in History, and you can go back to them)');
      const ok = await Modal.confirm({
        title: `Apply sensitivity +${k.toFixed(1)}σ?`,
        body: `A new sensitivity re-detects this field from scratch, so ${parts.join(', and ')}.`,
        confirmLabel: 'Apply',
        danger: true,
      });
      if (!ok || !isCurrent(gen) || state.previewK !== k) return;
    }
    state.baseMask = Uint8Array.from(state.mask);
    UndoTree.reset(`Sensitivity +${k.toFixed(1)}σ`, { type: 'threshold_adjust', new_k: k });
    state.kInForce = k;
    state.kApplied = true;
    endPreview();
    Tools.clearSelection();
    $('k-hint').textContent = `Sensitivity +${k.toFixed(1)}σ applied. Save to keep it.`;
    syncOps();
    refreshLiveMetrics();
    loadSmoothing();
  }

  /** Enable, disable and label every control from the current state, so the
   *  screen never offers an action that cannot happen right now. */
  function syncActionState() {
    const hasFov = !!state.fov;
    const dirty = state.ops.length > 0;
    const previewing = !!state.preview;
    const viewOnly = !!state.modelFiltered;
    const saving = !!state.saving;
    const set = (id, disabled) => { const el = $(id); if (el) el.disabled = disabled; };

    set('save-btn', !hasFov || !dirty || previewing || viewOnly || saving);
    // Export writes the SAVED mask, so with unsaved edits it would export
    // something other than what is on screen.
    const exportBlocked = !!(state.excluded && state.kind === 'cohort');
    set('export-btn', !hasFov || dirty || previewing || exportBlocked);
    $('export-btn').title = exportBlocked ? state.excluded + ' — not exported to the results table.'
      : dirty ? 'Save first: Export writes the saved mask'
      : state.kind === 'cohort' ? "Write this field's mask, overlay and results row to output/reviewed"
      : "Write this field's mask, overlay and row to the non-cohort table (non_cohort_reviewed.csv)";
    set('flag-btn', !hasFov);
    $('flag-btn').textContent = currentStatus() === 'flagged' ? 'Unflag' : 'Flag';
    set('train-btn', !hasFov || !!state.training);
    $('train-btn').textContent = hasFov ? `Train ${state.fov.tissue} model` : 'Train model';
    const lm = hasFov && state.learn ? state.learn[state.fov.tissue] : null;
    const unreliable = !!(lm && lm.reliable === false);
    set('use-model', !hasFov || previewing || unreliable || !lm);
    set('attest', !hasFov);
    set('brush-size', !hasFov || previewing || viewOnly);
    set('mask-opacity', !hasFov);
    set('smoothing-check', !hasFov);
    set('k-slider', !hasFov || viewOnly || saving);
    document.querySelectorAll('.tool-btn').forEach(b => { b.disabled = !hasFov || previewing || viewOnly; });
    document.querySelectorAll('.tab').forEach(b => { b.disabled = !hasFov; });
    if (!hasFov) $('k-commit').disabled = true;

    // Opacity only means something in Overlay.
    $('opacity-ctl').classList.toggle('hidden', CanvasView.view !== 'overlay');

    // Undo/redo are the only way back on a tablet, where there is no Cmd+Z.
    set('undo-btn', !hasFov || previewing || saving || !UndoTree.canUndo());
    set('redo-btn', !hasFov || previewing || saving || !UndoTree.canRedo());
    set('delete-btn', !hasFov || previewing || saving || !Tools.selection.size);
    $('undo-tree').classList.toggle('locked', previewing || saving);
    $('saved-versions').classList.toggle('locked', previewing || saving);

    const badge = $('dirty-badge');
    badge.textContent = dirty ? `${state.ops.length} unsaved` : '';
    badge.classList.toggle('hidden', !dirty);
    document.title = (dirty ? '• ' : '') + (hasFov ? state.fov.filename + ' — ' : '') + 'Plaque Reviewer';
  }

  // ---------------------------------------------------------------- pages
  /** Switch between the field Review and the Cohort view. */
  function showPage(page) {
    if (page === state.page) return;
    state.page = page;
    document.querySelectorAll('.page').forEach(p => p.classList.toggle('hidden', p.dataset.page !== page));
    document.querySelectorAll('.page-btn').forEach(b => {
      const on = b.dataset.page === page;
      b.classList.toggle('active', on);
      if (on) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current');
    });
    if (page === 'review') {
      if (state.fov) { CanvasView.fit(); renderChannelPanel(); }
    } else {
      Tools.cancelGesture();
      Cohort.show();
    }
  }

  // ---------------------------------------------------------------- smoothing check
  // Off by default and view only. When on, the detector's objects that it
  // finds only because it smooths the image first are tinted and ringed, and a
  // short block under the metrics gives the four numbers. It describes the
  // UNEDITED detector mask at the sensitivity on screen: edits are never
  // classified, and nothing here feeds a save, an export or the model.
  const smoothingOn = () => $('smoothing-check').checked && !!state.fov;

  /** The slider value the mask on screen was detected at, or null when the
   *  server should use the field's own (its saved cut, else the default). */
  function smoothingK() {
    if (state.preview) return state.previewK;   // null until the first preview arrives
    return state.kApplied ? state.kInForce : null;
  }

  async function loadSmoothing() {
    if (!smoothingOn()) {
      if (state.smooth || state.smoothKey) {
        state.smooth = null;
        state.smoothKey = null;
        CanvasView.setSmoothing(null);
        redraw();
      }
      renderSmoothing();
      return;
    }
    const fov = state.fov, k = smoothingK();
    // The load generation is part of the key: a request made while another
    // field load was in flight is dropped by `still`, and the reload that
    // follows must not mistake it for one still on its way.
    const key = `${state.gen}|${fov.ths_path}|${k}|${state.version}`;
    if (state.smoothKey === key) { renderSmoothing(); return; }
    const myGen = state.gen;
    const still = () => isCurrent(myGen) && state.fov === fov && smoothingOn() && state.smoothKey === key;
    state.smoothKey = key;
    state.smooth = null;
    CanvasView.setSmoothing(null);
    redraw();
    renderSmoothing();
    try {
      const r = await post('/api/process/smoothing_check', { ths_path: fov.ths_path, k });
      if (!still()) return;
      r.dependentMask = unpackMask(r.dependent_packed_b64, r.width, r.height);
      state.smooth = r;
      CanvasView.setSmoothing(r);
      redraw();
      renderSmoothing();
    } catch (err) {
      if (!still()) return;
      state.smoothKey = null;
      renderSmoothing();
      toast('Smoothing check failed: ' + err.message, 'err');
    }
  }

  function renderSmoothing() {
    const block = $('smooth-block');
    const on = smoothingOn() && state.page === 'review';
    block.classList.toggle('hidden', !on);
    if (!on) return;
    const r = state.smooth;
    const set = (id, text) => { $(id).textContent = text; };
    if (!r) {
      ['s-robust', 's-dependent', 's-share', 's-burden0'].forEach(id => set(id, '—'));
      set('smooth-help', '');
      set('smooth-note', state.smoothKey ? 'Checking this field…' : '');
      return;
    }
    const d = r.display || {};
    set('smooth-label-robust', `${d.label_robust || 'Robust'}: red fill`);
    set('smooth-label-dependent', `${d.label_dependent || 'Smoothing-dependent'}: dashed ring, tinted`);
    $('smooth-swatch').style.background = d.colour || '';
    $('smooth-swatch').style.color = d.colour || '';
    set('s-robust', fmtInt(r.n_robust));
    set('s-dependent', fmtInt(r.n_dependent));
    set('s-share', r.dependent_area_pct.toFixed(1) + '%');
    set('s-burden0', `${r.comparison_burden_pct.toFixed(4)}% (vs ${r.burden_pct.toFixed(4)}%)`);
    set('smooth-help', d.help || '');
    const edited = state.version != null || state.ops.length > 0 || state.modelFiltered;
    // Name the detector when it is not the default one, so a field replayed on
    // the August detector is not read as the chosen detector's result.
    const preset = state.health && state.health.detector_preset;
    const which = (preset && r.detector && r.detector !== preset) ? 'August detector' : 'Detector';
    set('smooth-note',
      `${which} at +${r.k.toFixed(1)}σ, smoothing ${r.smooth_sigma_px} px compared with ${r.comparison_sigma_px} px. ` +
      (edited ? "This field has edits: the marks and numbers describe the detector's own objects, and edited regions are not classified."
              : 'Shown in Overlay and Mask.'));
  }

  // ---------------------------------------------------------------- channels
  /** Fetch the 580 image, ratio z-map and centre-to-edge profile once per FOV. */
  async function loadChannels(myGen) {
    if (!state.fov || !isCurrent(myGen)) return;
    if (state.channels) { renderChannelPanel(); return; }
    // The generation alone is not enough: a view tab clicked while a field is
    // still loading runs with the NEW generation but the OLD state.fov. Bind
    // the request to the field it was made for, and drop it if that changed.
    const fov = state.fov;
    const still = () => isCurrent(myGen) && state.fov === fov;
    // Show the spinner only if no other load owns the overlay.
    const ownBusy = $('canvas-busy').classList.contains('hidden');
    if (ownBusy) busy(true, 'Loading channels…');
    try {
      const c = await post('/api/process/channels', { ths_path: fov.ths_path });
      if (!still()) return;
      // `still` is re-checked after decoding, before the images are installed.
      const applied = await CanvasView.setChannelImages(c.c580_png_b64, c.ratio_png_b64, still);
      if (!applied || !still()) return;
      state.channels = c;
      renderChannelPanel();
    } catch (err) {
      if (still()) toast('Could not load the channels: ' + err.message, 'err');
    } finally {
      if (ownBusy && still()) busy(false);
    }
  }

  const PROFILE_SERIES = [
    { key: 'i520', label: '520', color: 'var(--s1)', unit: v => fmtInt(v) + ' counts' },
    { key: 'i580', label: '580', color: 'var(--s2)', unit: v => fmtInt(v) + ' counts' },
    { key: 'ratio', label: '520/580 ratio', color: 'var(--s3)', unit: v => v.toFixed(3) },
    { key: 'ratio_mad', label: 'Ratio spread (MAD)', color: 'var(--s4)', unit: v => v.toFixed(3) },
  ];

  function renderChannelPanel() {
    const panel = $('channel-panel');
    const on = !!state.fov && state.page === 'review' && CanvasView.isChannelView();
    panel.classList.toggle('hidden', !on);
    if (!on) return;
    const c = state.channels;
    const ratioView = CanvasView.view === 'ratio';
    $('ratio-legend').classList.toggle('hidden', !(ratioView && c));
    $('profile-box').classList.toggle('hidden', state.profileHidden || !c);
    $('profile-show').classList.toggle('hidden', !state.profileHidden || !c);
    if (!c) return;

    if (ratioView) {
      $('ratio-legend-title').textContent = `Ratio z: ${c.ratio_label}, ${c.normalisation_label}`;
      $('z-min').textContent = '−' + c.z_limit;
      $('z-max').textContent = '+' + c.z_limit;
      const pos = (c.ratio_cut / c.z_limit + 1) / 2 * 100;
      const cutEl = $('ramp-cut');
      cutEl.style.left = pos + '%';
      cutEl.textContent = `cut ${c.ratio_cut.toFixed(2)}`;
      $('ratio-note').textContent = 'Blue: below the field median; red: above. A pixel is called when it passes this cut and the local-contrast cut. Black: outside tissue.';
    }

    if (state.profileHidden) return;
    const p = c.profile;
    const xs = p.map(r => r.r_px * state.scale);
    const rel = s => p.map(r => (p[0][s.key] ? r[s.key] / p[0][s.key] : null));
    const all = PROFILE_SERIES.flatMap(s => rel(s)).filter(v => v != null && Number.isFinite(v));
    const lo = Math.min(0.8, Math.floor(Math.min(...all) * 10) / 10);
    const hi = Math.max(1.2, Math.ceil(Math.max(...all) * 10) / 10);
    const ticks = [...new Set([lo, 1, hi].map(v => +v.toFixed(1)))];
    Charts.line($('profile-chart'), {
      xs, height: 150, label: 'Centre-to-edge profile of 520, 580, ratio and ratio spread, relative to the centre ring',
      x: { ticks: [xs[0], xs[xs.length - 1]], fmt: v => Math.round(v) + ' µm', title: 'Distance from frame centre' },
      y: { scale: 'linear', min: lo, max: hi, ticks, fmt: v => v.toFixed(1) + '×' },
      series: PROFILE_SERIES.map(s => ({ label: s.label, color: s.color, ys: rel(s) })),
      title: i => `Ring ${i + 1} of ${p.length} · ${Math.round(xs[i])} µm from centre`,
      tooltip: i => PROFILE_SERIES.map(s => ({
        color: s.color,
        value: p[0][s.key] ? (p[i][s.key] / p[0][s.key]).toFixed(2) + '×' : '—',
        label: `${s.label} · ${s.unit(p[i][s.key])}`,
      })),
    });
    Charts.legend($('profile-legend'), PROFILE_SERIES.map(s => ({ color: s.color, label: s.label })));
  }

  // ---------------------------------------------------------------- upload
  /** Open a 520/580 pair from disk. Files are copied into output/uploads/. */
  async function upload(fileList) {
    const files = [...fileList];
    const st = $('upload-status');
    st.classList.remove('err');
    // Acquisitions are named …520S1.tif / …580S1.tif; older exports use _ThS /
    // _Autofluorescence. The 580 file is required: the detector needs both.
    const isAf = f => /580|autofluor/i.test(f.name);
    const ths = files.find(f => /520|_ths/i.test(f.name) && !isAf(f));
    const auto = files.find(f => f !== ths && isAf(f));
    if (files.length !== 2 || !ths || !auto) {
      st.textContent = 'Select exactly two files: the 520 image (name contains 520) and its 580 partner.';
      st.classList.add('err');
      return;
    }
    const limit = (state.health && state.health.max_upload_mb || 64) * 1024 * 1024;
    const big = files.find(f => f.size > limit);
    if (big) {
      st.textContent = `${big.name} is larger than ${Math.round(limit / 1048576)} MB.`;
      st.classList.add('err');
      return;
    }
    const fd = new FormData();
    fd.append('ths_file', ths);
    fd.append('auto_file', auto);
    st.textContent = `Uploading ${ths.name}…`;
    try {
      const r = await api('/api/files/upload', { method: 'POST', body: fd });
      st.textContent = `Opened ${ths.name}. It is listed under Uploads, apart from the cohort.`;
      try { await Sidebar.load(); } catch (_) { /* list refresh is best effort */ }
      const f = Sidebar.find(r.ths_path) ||
        { ths_path: r.ths_path, filename: ths.name, tissue: r.meta.Tissue, has_af: true, status: 'segmented', kind: 'upload' };
      await openFov(f);
    } catch (err) {
      st.textContent = 'Upload refused: ' + err.message;
      st.classList.add('err');
    }
  }

  // ---------------------------------------------------------------- help
  const HELP = [
    ['Review a field', [
      ['Click a field in the list', 'Open it (the detector runs, or your saved corrections load)'],
      ['← / →', 'Previous / next field'],
      ['Scroll · Space-drag', 'Zoom · pan'],
    ]],
    ['Correct the mask', [
      ['E · A · S · L', 'Erase · Add · Select · Lasso'],
      ['+ / −', 'Brush size'],
      ['Shift-click', 'Select several regions'],
      ['Delete', 'Remove the selected regions'],
      ['Esc', 'Clear the selection or abandon a lasso'],
      [`${navigator.platform.includes('Mac') ? '⌘' : 'Ctrl+'}Z · ${navigator.platform.includes('Mac') ? '⇧⌘Z' : 'Ctrl+Y'}`, 'Undo · redo'],
    ]],
    ['Keep the result', [
      [`${navigator.platform.includes('Mac') ? '⌘' : 'Ctrl+'}S`, 'Save the corrections as a new version (History keeps every version)'],
      ['Export', "Write the saved mask, an overlay and the field's row to the results table"],
      ['T', 'Jump to the sensitivity slider (moving it only previews; Apply re-detects)'],
      ['?', 'Show this help'],
    ]],
  ];

  function showHelp() {
    if (document.querySelector('.help-sheet')) return;
    const last = document.activeElement;
    const back = document.createElement('div');
    back.className = 'modal-backdrop help-backdrop';
    const sheet = document.createElement('div');
    sheet.className = 'help-sheet';
    sheet.setAttribute('role', 'dialog');
    sheet.setAttribute('aria-modal', 'true');
    sheet.setAttribute('aria-label', 'Help and keyboard shortcuts');
    const head = document.createElement('div');
    head.className = 'help-head';
    const h = document.createElement('h2');
    h.textContent = 'Plaque Reviewer';
    const ver = document.createElement('span');
    ver.className = 'quiet';
    ver.textContent = state.health && state.health.version ? 'version ' + state.health.version : '';
    const close = document.createElement('button');
    close.className = 'icon-btn';
    close.type = 'button';
    close.setAttribute('aria-label', 'Close help');
    close.textContent = '×';
    head.append(h, ver, close);
    sheet.appendChild(head);
    HELP.forEach(([title, rows]) => {
      const sec = document.createElement('section');
      const h3 = document.createElement('h3');
      h3.textContent = title;
      sec.appendChild(h3);
      const dl = document.createElement('dl');
      rows.forEach(([k, v]) => {
        const dt = document.createElement('dt'); dt.textContent = k;
        const dd = document.createElement('dd'); dd.textContent = v;
        dl.append(dt, dd);
      });
      sec.appendChild(dl);
      sheet.appendChild(sec);
    });
    const foot = document.createElement('p');
    foot.className = 'hint';
    // In network (token) mode /api/health leaves out output_dir: an absolute
    // path would name the user's home folder.
    foot.textContent = 'Saves and exports go to ' + ((state.health && state.health.output_dir) || 'the output folder') +
      '. Nothing in the raw image folders is ever changed.';
    sheet.appendChild(foot);
    back.appendChild(sheet);
    document.body.appendChild(back);
    const done = () => { back.remove(); document.removeEventListener('keydown', onKey, true); if (last && last.focus) last.focus(); };
    const onKey = e => { if (e.key === 'Escape' || e.key === '?' || (e.key === '/' && e.shiftKey)) { e.preventDefault(); e.stopPropagation(); done(); } };
    document.addEventListener('keydown', onKey, true);
    close.addEventListener('click', done);
    back.addEventListener('click', e => { if (e.target === back) done(); });
    close.focus();
  }

  // ---------------------------------------------------------------- init
  async function init() {
    // LAN mode: the server swaps a valid ?token= for an HttpOnly cookie on the
    // page request, and every later request (including this app's fetches)
    // carries the cookie. Keep the token out of the address bar and history.
    try {
      const u = new URL(window.location.href);
      if (u.searchParams.has('token')) {
        u.searchParams.delete('token');
        history.replaceState(history.state, '', u.pathname + u.search + u.hash);
      }
    } catch (_) { /* old browser: leave the URL as it is */ }

    Theme.init();
    CanvasView.init();
    Tools.init();
    Sidebar.init();
    Shortcuts.init();

    try {
      state.health = await api('/api/health');
      // init() already ran above (Tools needs the canvases); calling it again
      // added every listener a second time. Only the limits change here.
      CanvasView.setZoomBounds(state.health.zoom_bounds);
      const [kmin, kmax] = state.health.k_bounds;
      const s = $('k-slider');
      // The slider carries k*10 so it can step in tenths on integer values.
      s.min = Math.round(kmin * 10);
      s.max = Math.round(kmax * 10);
      s.step = Math.max(1, Math.round((state.health.k_step || 0.1) * 10));
      const [bmin, bmax] = state.health.brush_bounds;
      const b = $('brush-size');
      b.min = bmin; b.max = bmax;
      Tools.setBrush(Tools.brush);   // re-clamp the default to the server's limits
      resetKSlider();
    } catch (err) {
      toast('Backend unreachable: ' + err.message, 'err');
    }

    document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => {
      document.querySelectorAll('.tab').forEach(x => {
        x.classList.toggle('active', x === t);
        x.setAttribute('aria-selected', String(x === t));
      });
      CanvasView.setView(t.dataset.view);
      syncActionState();
      renderChannelPanel();
      if (state.fov && CanvasView.isChannelView()) loadChannels(state.gen);
    }));
    document.querySelectorAll('.page-btn').forEach(b =>
      b.addEventListener('click', () => showPage(b.dataset.page)));
    $('profile-hide').addEventListener('click', () => { state.profileHidden = true; renderChannelPanel(); });
    $('profile-show').addEventListener('click', () => { state.profileHidden = false; renderChannelPanel(); });

    $('k-slider').addEventListener('input', onKInput);
    $('k-commit').addEventListener('click', commitK);
    $('k-reset').addEventListener('click', cancelPreview);
    $('undo-btn').addEventListener('click', undo);
    $('redo-btn').addEventListener('click', redo);
    $('delete-btn').addEventListener('click', () => Tools.deleteSelection());
    $('save-btn').addEventListener('click', save);
    $('export-btn').addEventListener('click', exportFov);
    $('flag-btn').addEventListener('click', () => state.fov && flagFov(state.fov, currentStatus() !== 'flagged'));
    $('train-btn').addEventListener('click', train);
    $('use-model').addEventListener('change', onUseModel);
    $('smoothing-check').addEventListener('change', loadSmoothing);
    $('reset-view').addEventListener('click', () => CanvasView.fit());
    $('help-btn').addEventListener('click', showHelp);
    $('upload-input').addEventListener('change', e => {
      if (e.target.files.length) upload(e.target.files);
      e.target.value = '';   // choosing the same files again must fire 'change'
    });
    window.addEventListener('resize', () => {
      if (state.page !== 'review' || !state.fov) return;
      CanvasView.onResize();   // keeps the operator's zoom and pan where possible
      renderChannelPanel();
    });
    Cohort.init();
    window.addEventListener('beforeunload', e => {
      if (state.ops.length) { e.preventDefault(); e.returnValue = ''; }
    });

    syncActionState();

    try {
      await Sidebar.load();
      await learnStatus();
    } catch (err) {
      $('progress-text').textContent = 'Field list unavailable';
      toast('Could not load the field list: ' + err.message, 'err');
    }
    // A narrow window has no room for the profile beside the image.
    if (window.innerWidth < 1100) state.profileHidden = true;
  }

  return {
    init, openFov, save, undo, redo, redraw, refreshLiveMetrics,
    restoreUndoNode, flagFov, state, toast, syncActionState, clearFovState,
    commitEdit, syncOps, showPage, showHelp,
    get page() { return state.page; },
  };
})();

document.addEventListener('DOMContentLoaded', App.init);
