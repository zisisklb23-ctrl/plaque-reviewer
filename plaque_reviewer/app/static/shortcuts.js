/* Keyboard shortcuts. */
const Shortcuts = (() => {

  const TEXT_TYPES = new Set(['text', 'search', 'number', 'email', 'password', 'url', 'tel']);

  /** True only where keys are text: a text field, a textarea, editable content.
   *
   *  Sliders and checkboxes are deliberately NOT text. Treating every <input>
   *  as typing meant that after the operator touched the brush or opacity
   *  slider (or ticked Attest), focus stayed there and E/A/S/L, Delete and the
   *  arrow keys silently stopped working until they clicked somewhere else. */
  function isTextEntry(t) {
    if (!t) return false;
    if (t.isContentEditable || t.tagName === 'TEXTAREA') return true;
    return t.tagName === 'INPUT' && TEXT_TYPES.has((t.type || 'text').toLowerCase());
  }

  // index.html is written for iPads and Macs (⌘, touch). On a Windows or
  // Linux PC the same shortcuts are Ctrl, so relabel the hints to match the
  // keyboard actually in use.
  function localiseLabels() {
    const isApple = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
    if (isApple) return;
    document.querySelectorAll('[title*="⌘"]').forEach(el => {
      el.title = el.title.replace('⇧⌘Z', 'Ctrl+Shift+Z or Ctrl+Y').replace('⇧⌘', 'Ctrl+Shift+').replace('⌘', 'Ctrl+');
    });
    document.querySelectorAll('kbd').forEach(el => {
      el.textContent = el.textContent.replace('⌘', 'Ctrl+');
    });
  }

  function init() {
    localiseLabels();

    // A slider keeps keyboard focus after a mouse drag, which would leave the
    // arrow keys adjusting it instead of moving between FOVs. Release focus
    // when the pointer lets go; keyboard users who Tab or press T to reach a
    // slider keep it.
    document.querySelectorAll('input[type="range"]').forEach(r =>
      r.addEventListener('pointerup', () => r.blur()));

    window.addEventListener('keydown', e => {
      // A modal owns the keyboard while open.
      if (typeof Modal !== 'undefined' && Modal.isOpen) return;
      if (document.querySelector('.help-sheet')) return;   // the help sheet handles its own keys
      // Help is available on both pages.
      if ((e.key === '?' || (e.key === '/' && e.shiftKey)) && !isTextEntry(e.target)) { e.preventDefault(); App.showHelp(); return; }
      // Everything else is a Review shortcut; the Cohort page has none.
      if (App.page !== 'review') return;

      const mod = e.metaKey || e.ctrlKey;
      const typing = isTextEntry(e.target);

      // Escape clears a selection and abandons an in-progress lasso; in a
      // text field it just leaves the field.
      if (e.key === 'Escape') {
        if (typing) { e.target.blur(); return; }
        Tools.cancelGesture();
        Tools.clearSelection();
        App.redraw();
        App.syncActionState();
        return;
      }

      // Ctrl/Cmd+S must be intercepted even from a field, or the browser
      // "save page" dialog steals it.
      if (mod && e.key.toLowerCase() === 's') { e.preventDefault(); App.save(); return; }
      if (typing) return;

      if (mod && e.key.toLowerCase() === 'z' && !e.shiftKey) { e.preventDefault(); App.undo(); return; }
      if (mod && (e.key.toLowerCase() === 'y' || (e.key.toLowerCase() === 'z' && e.shiftKey))) {
        e.preventDefault(); App.redo(); return;
      }
      if (mod || e.altKey) return;

      // A focused slider keeps its own arrow keys (keyboard adjustment).
      const onSlider = e.target && e.target.type === 'range';

      switch (e.key) {
        case 'e': case 'E': Tools.setTool('eraser'); break;
        case 'a': case 'A': Tools.setTool('add'); break;
        case 's': case 'S': Tools.setTool('select'); break;
        case 'l': case 'L': Tools.setTool('lasso'); break;
        case 't': case 'T': {
          const k = document.getElementById('k-slider');
          if (!k.disabled) { k.focus(); e.preventDefault(); }
          break;
        }
        case '+': case '=': Tools.bumpBrush(1); break;
        case '-': case '_': Tools.bumpBrush(-1); break;
        case 'Delete': case 'Backspace': e.preventDefault(); Tools.deleteSelection(); break;
        case 'ArrowRight': if (!onSlider) { e.preventDefault(); Sidebar.step(1); } break;
        case 'ArrowLeft':  if (!onSlider) { e.preventDefault(); Sidebar.step(-1); } break;
        default: break;
      }
    });
  }

  return { init, isTextEntry };
})();
