/* Set the appearance before first paint so the page never flashes the wrong
   theme. Same rule as theme.js: a saved choice wins, otherwise the operating
   system's light/dark setting. Loaded synchronously from <head>; kept out of
   the HTML so the Content-Security-Policy can forbid inline scripts. */
(function () {
  var t = null;
  try { t = localStorage.getItem('plaque-reviewer.appearance'); } catch (e) {}
  if (t !== 'light' && t !== 'dark') {
    t = window.matchMedia && matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }
  document.documentElement.setAttribute('data-theme', t);
})();
