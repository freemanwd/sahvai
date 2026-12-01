// Paint / annotate mode: a human-editable ventricle label, drawn in orange on the viewer.
// The edited label is what the research export ships as `label.nii.gz` for model training.
//
// R.masks.label  Uint8 [z][y][x], same grid as the CT
// R.labelInfo    { source: 'csf' | 'ai' | 'empty', edited: Set of slice indices }

const MAX_UNDO = 60;

export function initPaint({ cv, $, getR, draw, onChange }) {
  const st = { on: false, tool: 'brush', undo: [], stroke: null, last: null };
  const R = () => getR();
  const sizeMm = () => +$('pSize').value;
  const smart = () => $('pSmart').checked;

  function ensureLabel(src) {
    const r = R(); if (!r) return;
    const n = r.V.nx * r.V.ny * r.V.nz;
    const from = src === 'ai' ? r.masks.ai : src === 'csf' ? r.masks.csf : null;
    r.masks.label = from ? from.slice() : new Uint8Array(n);
    r.labelInfo = { source: from ? src : 'empty', edited: new Set() };
    st.undo = [];
    onChange(); draw();
  }

  function setOn(on) {
    const r = R(); if (!r) return;
    st.on = on;
    if (on && !r.masks.label) ensureLabel($('pFrom').value);
    if (on) { $('oCsf').checked = false; $('oLabel').checked = true; }   // orange now means the editable label
    $('paintTools').hidden = !on;
    $('pEdit').textContent = on ? 'Done editing' : (r.masks.label ? 'Edit label (paint)' : 'Edit label (paint)');
    $('pEdit').classList.toggle('active', on);
    cv.classList.toggle('painting', on);
    $('oLabelRow').style.display = r.masks.label ? '' : 'none';
    draw(); onChange();
  }

  function voxel(e) {
    const r = R(), rect = cv.getBoundingClientRect();
    return [(e.clientX - rect.left) * r.V.nx / rect.width, (e.clientY - rect.top) * r.V.ny / rect.height];
  }

  function dab(x, y) {
    const r = R(), { V } = r, z = +$('z').value, plane = V.nx * V.ny, o = z * plane, m = r.masks.label;
    const rx = sizeMm() / V.spacing[0], ry = sizeMm() / V.spacing[1], val = st.tool === 'brush' ? 1 : 0, sm = smart() && val;
    const x0 = Math.max(0, Math.floor(x - rx)), x1 = Math.min(V.nx - 1, Math.ceil(x + rx)), y0 = Math.max(0, Math.floor(y - ry)), y1 = Math.min(V.ny - 1, Math.ceil(y + ry));
    for (let yy = y0; yy <= y1; yy++) for (let xx = x0; xx <= x1; xx++) {
      const dx = (xx + 0.5 - x) / rx, dy = (yy + 0.5 - y) / ry; if (dx * dx + dy * dy > 1) continue;
      const i = o + yy * V.nx + xx;
      if (sm) { const hu = V.data[i]; if (hu < -10 || hu > 25) continue; }   // smart brush: CSF density only
      m[i] = val;
    }
  }

  function line(a, b) {
    const r = R(), step = Math.max(0.5, Math.min(sizeMm() / r.V.spacing[0], sizeMm() / r.V.spacing[1]) / 2);
    const n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / step));
    for (let k = 1; k <= n; k++) dab(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n);
  }

  function pushUndo(z) {
    const r = R(), plane = r.V.nx * r.V.ny;
    st.undo.push({ z, data: r.masks.label.slice(z * plane, (z + 1) * plane) });
    if (st.undo.length > MAX_UNDO) st.undo.shift();
  }

  cv.addEventListener('pointerdown', e => {
    if (!st.on || !R() || e.button > 0) return;
    e.preventDefault(); cv.setPointerCapture(e.pointerId);
    const z = +$('z').value; pushUndo(z); R().labelInfo.edited.add(z);
    st.last = voxel(e); dab(...st.last); draw();
  });
  cv.addEventListener('pointermove', e => {
    if (st.on && R()) { const [x, y] = voxel(e), rr = R(); cursor(x, y, rr); }
    if (!st.on || !st.last) return;
    const p = voxel(e); line(st.last, p); st.last = p; draw();
  });
  const end = () => { if (st.last) { st.last = null; onChange(); } };
  cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
  cv.addEventListener('pointerleave', () => { $('pCursor').style.display = 'none'; });

  function cursor(x, y, r) {
    const c = $('pCursor'), rect = cv.getBoundingClientRect(), wrap = cv.parentElement.getBoundingClientRect();
    const sx = rect.width / r.V.nx, sy = rect.height / r.V.ny;
    const w = 2 * sizeMm() / r.V.spacing[0] * sx, h = 2 * sizeMm() / r.V.spacing[1] * sy;
    Object.assign(c.style, { display: 'block', width: `${w}px`, height: `${h}px`, left: `${rect.left - wrap.left + x * sx - w / 2}px`, top: `${rect.top - wrap.top + y * sy - h / 2}px` });
    c.classList.toggle('erase', st.tool !== 'brush');
  }

  function undo() {
    const r = R(), u = st.undo.pop(); if (!r || !u) return;
    const plane = r.V.nx * r.V.ny; r.masks.label.set(u.data, u.z * plane);
    $('z').value = u.z; draw(); onChange();
  }
  function copyPrev(dir) {
    const r = R(); if (!r) return;
    const z = +$('z').value, s = z - dir; if (s < 0 || s >= r.V.nz) return;
    const plane = r.V.nx * r.V.ny; pushUndo(z);
    r.masks.label.copyWithin(z * plane, s * plane, (s + 1) * plane); r.labelInfo.edited.add(z); draw(); onChange();
  }
  function clearSlice() {
    const r = R(); if (!r) return;
    const z = +$('z').value, plane = r.V.nx * r.V.ny; pushUndo(z);
    r.masks.label.fill(0, z * plane, (z + 1) * plane); r.labelInfo.edited.add(z); draw(); onChange();
  }
  function setTool(t) { st.tool = t; $('pBrush').classList.toggle('on', t === 'brush'); $('pErase').classList.toggle('on', t === 'erase'); }

  $('pEdit').onclick = () => setOn(!st.on);
  $('pBrush').onclick = () => setTool('brush');
  $('pErase').onclick = () => setTool('erase');
  $('pUndo').onclick = undo;
  $('pPrev').onclick = () => copyPrev(1);
  $('pNext').onclick = () => copyPrev(-1);
  $('pClear').onclick = clearSlice;
  $('pReset').onclick = () => { if (confirmReset()) ensureLabel($('pFrom').value); };
  $('pSize').oninput = () => { $('pSizeV').textContent = `${sizeMm()} mm`; };
  let armed = 0;
  function confirmReset() {   // two presses, no browser dialog
    if (Date.now() - armed < 4000) { armed = 0; $('pReset').textContent = 'Start again from'; return true; }
    armed = Date.now(); $('pReset').textContent = 'Press again to discard edits'; setTimeout(() => { if (armed && Date.now() - armed >= 3900) { armed = 0; $('pReset').textContent = 'Start again from'; } }, 4000); return false;
  }
  window.addEventListener('keydown', e => {
    if (!st.on || /INPUT|SELECT|TEXTAREA/.test(document.activeElement?.tagName) && document.activeElement.type !== 'range') return;
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); }
    else if (e.key === 'b') setTool('brush');
    else if (e.key === 'e') setTool('erase');
    else if (e.key === '[' || e.key === ']') { const s = $('pSize'); s.value = Math.max(+s.min, Math.min(+s.max, sizeMm() + (e.key === ']' ? 1 : -1))); s.oninput(); }
  });

  return {
    reset() { st.on = false; st.undo = []; $('paintTools').hidden = true; $('pEdit').textContent = 'Edit label (paint)'; $('pEdit').classList.remove('active'); cv.classList.remove('painting'); $('oLabelRow').style.display = 'none'; },
    get on() { return st.on; },
  };
}
