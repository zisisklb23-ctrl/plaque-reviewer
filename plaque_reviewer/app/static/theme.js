/* Appearance: light by default, following the operating system's light/dark
   setting until the user picks one with the toggle; that choice is remembered
   per browser.

   The key is new in v2. v1 wrote 'dark' to its key on every start-up, so every
   existing install has 'dark' stored without anyone having chosen it; reading
   that key would pin those installs to dark and hide the OS-following default. */
const Theme = (() => {
  const KEY = 'plaque-reviewer.appearance';
  const mq = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;

  function saved() {
    try {
      const s = localStorage.getItem(KEY);
      return s === 'light' || s === 'dark' ? s : null;
    } catch (_) { return null; }   // private mode / blocked storage
  }

  function system() { return mq && mq.matches ? 'dark' : 'light'; }

  function current() {
    return document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
  }

  function apply(name) {
    document.documentElement.setAttribute('data-theme', name);
    const btn = document.getElementById('theme-toggle');
    if (btn) {
      const label = name === 'dark' ? 'Switch to light appearance' : 'Switch to dark appearance';
      btn.title = label;
      btn.setAttribute('aria-label', label);
    }
  }

  function toggle() {
    const next = current() === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem(KEY, next); } catch (_) { /* not remembered, still applied */ }
    apply(next);
  }

  function init() {
    apply(saved() || system());
    if (mq) {
      const follow = e => { if (!saved()) apply(e.matches ? 'dark' : 'light'); };
      if (mq.addEventListener) mq.addEventListener('change', follow);
      else if (mq.addListener) mq.addListener(follow);
    }
    const btn = document.getElementById('theme-toggle');
    if (btn) btn.addEventListener('click', toggle);
  }

  return { init, apply, current, toggle };
})();
