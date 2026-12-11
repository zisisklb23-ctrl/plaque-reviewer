/* Live client-side metrics.

   Drift control: the server is authoritative. These figures are an instant
   estimate so the numbers move while the operator paints; every save/revert
   replaces them with the server's own computation. A live value is marked with
   an outline so an estimate is never mistaken for a saved result.

   Burden matches the pipeline definition exactly:
       burden = plaque_px * scale^2 / tissue_area_um2 * 100
   Tissue area comes from the server (the client never sees structure_mask), so
   only the numerator is recomputed locally.
*/
const Metrics = (() => {

  /** Count connected components (8-connectivity) with an iterative flood fill.
   *  Iterative rather than recursive: a 512x512 plaque field would blow the
   *  JS call stack. */
  function countComponents(mask, w, h) {
    const seen = new Uint8Array(w * h);
    const stack = new Int32Array(w * h);
    let count = 0;

    for (let i = 0; i < w * h; i++) {
      if (!mask[i] || seen[i]) continue;
      count++;
      let sp = 0;
      stack[sp++] = i;
      seen[i] = 1;
      while (sp > 0) {
        const p = stack[--sp];
        const px = p % w, py = (p / w) | 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = px + dx, ny = py + dy;
            if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
            const np = ny * w + nx;
            if (mask[np] && !seen[np]) { seen[np] = 1; stack[sp++] = np; }
          }
        }
      }
    }
    return count;
  }

  function countPixels(mask) {
    let n = 0;
    for (let i = 0; i < mask.length; i++) if (mask[i]) n++;
    return n;
  }

  /** Recompute from the current mask. `totalAreaUm2` is the server's tissue area. */
  function compute(mask, w, h, scale, totalAreaUm2) {
    const px = countPixels(mask);
    const area = px * scale * scale;
    const count = countComponents(mask, w, h);
    return {
      Plaque_Burden_Pct: totalAreaUm2 > 0 ? (area / totalAreaUm2) * 100 : 0,
      Plaque_Area_um2: area,
      Total_Area_um2: totalAreaUm2,
      Plaque_Count: count,
      // Plaques per mm² of tissue, as ratio_segmentation.plaque_density_per_mm2.
      Plaque_Density_per_mm2: totalAreaUm2 > 0 ? count / totalAreaUm2 * 1e6 : 0,
    };
  }

  // One number format everywhere (cards, History, Cohort, CSV): "17.6020",
  // "1,760". Following the browser locale showed "17,6020" and "1.760" in a
  // Greek browser, next to "17.602" a few centimetres away.
  const fmt = (n, d) => Number(n).toLocaleString('en-US', {
    minimumFractionDigits: d, maximumFractionDigits: d,
  });

  // Plain words for the provenance codes. Exports keep the codes themselves.
  const SOURCE = {
    pipeline_only: 'Automated',
    reviewer_corrected: 'Corrected',
    model_filtered: 'Model-filtered',
    threshold_preview: 'Sensitivity preview',
  };

  /** Paint metrics into the cards. `live=true` marks them as unsaved estimates. */
  function render(m, live, provenance) {
    if (!m) return;
    document.getElementById('m-burden').textContent = fmt(m.Plaque_Burden_Pct, 4) + '%';
    document.getElementById('m-count').textContent  = m.Plaque_Count;
    document.getElementById('m-density').textContent = m.Plaque_Density_per_mm2 == null
      ? '—' : fmt(m.Plaque_Density_per_mm2, 0);
    document.getElementById('m-area').textContent   = fmt(m.Plaque_Area_um2, 0);
    document.getElementById('m-total').textContent  = fmt(m.Total_Area_um2, 0);

    let label = SOURCE[provenance] || provenance || '—';
    if (live && provenance !== 'threshold_preview') label = 'Unsaved estimate';
    const prov = document.getElementById('m-prov');
    prov.textContent = label;
    prov.title = provenance || '';

    document.querySelectorAll('.metric-card').forEach(c => c.classList.toggle('live', !!live));
  }

  /** Blank the metric cards (no FOV loaded, or a load failed). */
  function clear() {
    ['m-burden', 'm-count', 'm-density', 'm-area', 'm-total'].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.textContent = '—';
    });
    const prov = document.getElementById('m-prov');
    if (prov) prov.textContent = '—';
    document.querySelectorAll('.metric-card').forEach(c => c.classList.remove('live'));
  }

  return { compute, render, clear, countComponents, countPixels };
})();
