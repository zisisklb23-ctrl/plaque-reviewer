/* In-app modal dialogs.

   Replaces window.confirm/prompt. The native dialogs block the JS event loop,
   cannot be styled, ignore the app theme, and — for the lasso tool — appeared
   mid-gesture, which made a scientific review tool feel like a prototype.

   All methods return a Promise so callers read like the native API they
   replace. Focus is trapped while open and restored on close, Escape cancels,
   and Enter confirms.
*/
const Modal = (() => {
  let host = null;
  let lastFocus = null;

  function ensureHost() {
    if (host) return host;
    host = document.createElement('div');
    host.id = 'modal-host';
    host.className = 'modal-host hidden';
    host.setAttribute('role', 'dialog');
    host.setAttribute('aria-modal', 'true');
    host.setAttribute('aria-labelledby', 'modal-title');
    host.setAttribute('aria-describedby', 'modal-body');
    document.body.appendChild(host);
    return host;
  }

  function close(resolve, value) {
    host.classList.add('hidden');
    host.innerHTML = '';
    document.removeEventListener('keydown', host._key, true);
    if (lastFocus && lastFocus.focus) lastFocus.focus();
    resolve(value);
  }

  /** `altLabel` adds a third, middle button. With it, the dialog resolves to
   *  'confirm' | 'alt' | 'cancel', so dismissing it (Escape, backdrop) can never
   *  be mistaken for choosing one of the two real outcomes. */
  function open({ title, body, label, value, confirmLabel, cancelLabel, altLabel, danger, withInput }) {
    ensureHost();
    lastFocus = document.activeElement;

    return new Promise(resolve => {
      host.innerHTML = `
        <div class="modal-backdrop"></div>
        <div class="modal-card">
          <h2 class="modal-title" id="modal-title"></h2>
          <p class="modal-body" id="modal-body"></p>
          ${withInput ? '<label class="modal-label"></label><input class="modal-input" type="text">' : ''}
          <div class="modal-actions${altLabel ? ' split' : ''}">
            <button class="btn btn-secondary modal-cancel" type="button"></button>
            ${altLabel ? '<button class="btn btn-secondary modal-alt" type="button"></button>' : ''}
            <button class="btn btn-primary modal-confirm" type="button"></button>
          </div>
        </div>`;

      // textContent, not innerHTML: titles and bodies interpolate filenames.
      host.querySelector('.modal-title').textContent = title || '';
      host.querySelector('.modal-body').textContent = body || '';
      host.querySelector('.modal-cancel').textContent = cancelLabel || 'Cancel';
      const confirmBtn = host.querySelector('.modal-confirm');
      confirmBtn.textContent = confirmLabel || 'OK';
      confirmBtn.classList.toggle('danger', !!danger);
      const altBtn = host.querySelector('.modal-alt');
      if (altBtn) altBtn.textContent = altLabel;

      const input = host.querySelector('.modal-input');
      if (input) {
        host.querySelector('.modal-label').textContent = label || '';
        input.value = value == null ? '' : value;
      }

      host.classList.remove('hidden');
      (input || confirmBtn).focus();
      if (input) input.select();

      const done = outcome => {
        if (altLabel) return close(resolve, outcome);
        const ok = outcome === 'confirm';
        close(resolve, ok ? (input ? input.value : true) : (input ? null : false));
      };

      confirmBtn.addEventListener('click', () => done('confirm'));
      if (altBtn) altBtn.addEventListener('click', () => done('alt'));
      host.querySelector('.modal-cancel').addEventListener('click', () => done('cancel'));
      host.querySelector('.modal-backdrop').addEventListener('click', () => done('cancel'));

      // Capture phase so the app's global shortcut handler never sees these.
      host._key = e => {
        if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); done('cancel'); }
        else if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault(); e.stopPropagation();
          // Enter activates the focused button; in the text field it confirms.
          const f = document.activeElement;
          if (f === altBtn) done('alt');
          else if (f && f.classList && f.classList.contains('modal-cancel')) done('cancel');
          else done('confirm');
        }
        else if (e.key === 'Tab') {
          const f = [...host.querySelectorAll('button, input')];
          const i = f.indexOf(document.activeElement);
          e.preventDefault();
          f[(i + (e.shiftKey ? -1 : 1) + f.length) % f.length].focus();
        } else {
          e.stopPropagation();   // keep typing out of the canvas shortcuts
        }
      };
      document.addEventListener('keydown', host._key, true);
    });
  }

  return {
    confirm: opts => open({ ...opts, withInput: false }),
    prompt: opts => open({ ...opts, withInput: true }),
    /** Choice between two labelled outcomes plus Cancel.
     *  Resolves true (confirmLabel), false (altLabel) or null (cancelled). */
    choose: ({ title, body, confirmLabel, altLabel, cancelLabel }) =>
      open({ title, body, confirmLabel, altLabel, cancelLabel, withInput: false })
        .then(r => (r === 'confirm' ? true : r === 'alt' ? false : null)),
    get isOpen() { return !!host && !host.classList.contains('hidden'); },
  };
})();
