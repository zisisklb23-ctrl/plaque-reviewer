"""Plaque Reviewer — FastAPI entry point.

Interactive review and correction of plaque_reviewer amyloid-β plaque
segmentation. Wraps (never replaces) the V2 pipeline: all segmentation
mathematics lives in ``plaque_reviewer/src/core/`` and all parameters in
``plaque_reviewer/config.py``.

Run:
    python -m plaque_reviewer.app          # 127.0.0.1:8000, opens the browser

Single-user, localhost only. ``tools/serve_lan.py`` is the one supported way to
reach it from another device, and it requires an access token.
"""

from __future__ import annotations

import contextlib
import hmac
import ipaddress
import logging
import os
import re
import sys
from typing import AsyncIterator
from urllib.parse import urlsplit

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from plaque_reviewer.app import settings
from plaque_reviewer.app.routers import cohort, corrections, export, files, learning, process, threshold
from plaque_reviewer.app.services import cohort_service, storage
from plaque_reviewer.app.services.correction_service import CorruptRecordError, VersionConflict
from plaque_reviewer.app.services.export_service import ExportRefused

logger = logging.getLogger("PlaqueReviewer")


def _configure_logging() -> None:
    """Log to stderr and to ``output/reviewer.log``, so every decision is on record."""
    settings.ensure_output_dirs()
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)-7s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    stream = logging.StreamHandler()
    stream.setLevel(logging.INFO)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    fileh = logging.FileHandler(settings.assert_write_allowed(settings.LOG_PATH), mode="a", encoding="utf-8")
    fileh.setLevel(logging.DEBUG)
    fileh.setFormatter(fmt)
    logger.addHandler(fileh)


def _startup() -> None:
    _configure_logging()
    settings.ensure_output_dirs()
    logger.info("%s %s ready. Data dirs (read-only): %s", settings.APP_NAME,
                settings.APP_VERSION, settings.DATA_DIRS)


def _shutdown() -> None:
    # Recompute runs in a pool of worker processes. Without this they outlived
    # the server and kept running until their idle timeout.
    cohort_service.shutdown_workers()


@contextlib.asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    _startup()
    try:
        yield
    finally:
        _shutdown()


app = FastAPI(
    title="Plaque Reviewer",
    version=settings.APP_VERSION,
    description="Interactive review and correction of plaque_reviewer plaque segmentation.",
    lifespan=_lifespan,
)

app.include_router(files.router)
app.include_router(process.router)
app.include_router(threshold.router)
app.include_router(corrections.router)
app.include_router(export.router)
app.include_router(learning.router)
app.include_router(cohort.router)


@app.get("/api/health")
def health() -> dict:
    """Liveness plus the parameter provenance the UI displays.

    In network mode (an access token is set) this route answers without the
    token, so it leaves out ``output_dir``: an absolute path names the user.
    """
    from plaque_reviewer.config import (
        COHORT_40X_SCALE_UM_PX, DEFAULT_DETECTOR_PRESET, DETECTOR_PRESETS, RATIO_SEG, REVIEWER,
    )

    # Only parameters the LIVE detector actually uses are published here.
    # Surfacing a parameter is a claim that it matters.
    info = {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "detector": "dual_evidence_ratio",
        "ratio_k": RATIO_SEG["RATIO_K"],
        "contrast_per_ratio": RATIO_SEG["CONTRAST_PER_RATIO"],
        "min_object_um2": RATIO_SEG["MIN_OBJECT_UM2"],
        "scale_um_px": COHORT_40X_SCALE_UM_PX,
        "k_bounds": [REVIEWER["K_MIN"], REVIEWER["K_MAX"]],
        "k_step": REVIEWER["K_STEP"],
        # The detector the Review page runs (config.DEFAULT_DETECTOR_PRESET) and its
        # per-tissue scale on the slider (1.0 everywhere since the freeze). The
        # UI shows an effective cut only where a scale differs from 1.
        "detector_preset": DEFAULT_DETECTOR_PRESET,
        "ratio_form": RATIO_SEG["RATIO_FORM"],
        "field_normalisation": RATIO_SEG["FIELD_NORMALISATION"],
        "tissue_sensitivity_scale": DETECTOR_PRESETS[DEFAULT_DETECTOR_PRESET]["TISSUE_SENSITIVITY_SCALE"],
        "brush_bounds": [REVIEWER["BRUSH_MIN_PX"], REVIEWER["BRUSH_MAX_PX"]],
        "zoom_bounds": [REVIEWER["ZOOM_MIN"], REVIEWER["ZOOM_MAX"]],
        "max_upload_mb": settings.MAX_UPLOAD_BYTES // (1024 * 1024),
    }
    if not _access_token():
        info["output_dir"] = settings.OUTPUT_DIR
    return info


# --------------------------------------------------------------------------- #
# Errors: always a JSON body with a message the operator can act on
# --------------------------------------------------------------------------- #
@app.exception_handler(CorruptRecordError)
async def _corrupt(_request: Request, exc: CorruptRecordError):
    logger.error("corrupt correction record: %s", exc)
    return JSONResponse({"detail": str(exc), "code": "corrupt_record"}, status_code=409)


@app.exception_handler(storage.LockTimeout)
async def _busy(_request: Request, exc: storage.LockTimeout):
    return JSONResponse({"detail": str(exc), "code": "busy"}, status_code=503)


@app.exception_handler(VersionConflict)
async def _conflict(_request: Request, exc: VersionConflict):
    return JSONResponse({"detail": str(exc), "code": "version_conflict"}, status_code=409)


@app.exception_handler(ExportRefused)
async def _refused(_request: Request, exc: ExportRefused):
    return JSONResponse({"detail": str(exc), "code": "export_refused"}, status_code=409)


@app.exception_handler(PermissionError)
async def _denied(_request: Request, exc: PermissionError):
    logger.error("write refused: %s", exc)
    return JSONResponse({"detail": "That location cannot be written to.", "code": "write_refused"},
                        status_code=403)


@app.exception_handler(RequestValidationError)
async def _invalid(_request: Request, exc: RequestValidationError):
    problems = []
    for err in exc.errors()[:5]:
        where = ".".join(str(p) for p in err.get("loc", []) if p != "body")
        problems.append(f"{where}: {err.get('msg')}" if where else str(err.get("msg")))
    return JSONResponse({"detail": "Invalid request — " + "; ".join(problems), "code": "invalid"},
                        status_code=422)


@app.exception_handler(Exception)
async def _unexpected(_request: Request, exc: Exception):
    logger.exception("unexpected error")
    return JSONResponse(
        {"detail": f"Unexpected error ({type(exc).__name__}). Details are in reviewer.log.",
         "code": "internal"}, status_code=500)


# --------------------------------------------------------------------------- #
# Request guard: local only, same-origin writes, bounded bodies
# --------------------------------------------------------------------------- #
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}
_TOKEN_COOKIE = "pr_access"
_UPLOAD_PATH = "/api/files/upload"

_CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data: blob:; connect-src 'self'; font-src 'self' data:; "
        "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")


def _env_set(name: str) -> set:
    return {h.strip().lower() for h in os.environ.get(name, "").split(",") if h.strip()}


def _allowed_hosts() -> set:
    """Host names the reviewer answers to: the local names plus PLAQUE_REVIEWER_ALLOWED_HOSTS."""
    return _LOCAL_HOSTS | _env_set("PLAQUE_REVIEWER_ALLOWED_HOSTS")


def _access_token() -> str:
    """The network-mode access token (set by ``tools/serve_lan.py``), or ''."""
    return os.environ.get("PLAQUE_REVIEWER_ACCESS_TOKEN", "")


def _client_is_local(request: Request) -> bool:
    """True when the connection comes from this computer.

    Checked on the socket address, which a client cannot choose, unlike the
    Host header. PLAQUE_REVIEWER_ALLOWED_CLIENTS (comma-separated) names further
    client addresses to accept; the test suite sets it for Starlette's
    TestClient, whose address is the name "testclient".
    """
    address = request.client.host if request.client else ""
    if address.lower() in _env_set("PLAQUE_REVIEWER_ALLOWED_CLIENTS"):
        return True
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return ip.is_loopback or bool(mapped and mapped.is_loopback)


def _body_limit(path: str) -> int:
    """Largest request body accepted on ``path``, in bytes."""
    if path == _UPLOAD_PATH:
        return 2 * settings.MAX_UPLOAD_BYTES + 1024 * 1024   # two files plus multipart overhead
    return settings.MAX_JSON_BYTES


def _too_large(limit: int) -> str:
    return f"Request too large (limit {limit // (1024 * 1024)} MB)."


class _BodyLimit:
    """Count the bytes of every write request as they arrive.

    The Content-Length check in :func:`_guard` refuses a declared oversize body
    before it is read; this catches a body that declares no length (chunked
    transfer) by stopping the read as soon as it passes the limit. Whatever the
    app then answers (FastAPI reports an interrupted body as a parse error) is
    replaced by a 413.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("method") not in _UNSAFE:
            await self.app(scope, receive, send)
            return
        limit = _body_limit(scope.get("path", ""))
        received = 0
        exceeded = False
        started = False

        async def limited_receive():
            nonlocal received, exceeded
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    exceeded = True
                    raise _BodyTooLarge()
            return message

        async def guarded_send(message) -> None:
            nonlocal started
            if exceeded and not started:
                return                      # dropped: the 413 below answers instead
            if message.get("type") == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            if not exceeded:
                raise
        if exceeded and not started:
            await _forbidden(_too_large(limit), 413)(scope, receive, send)


class _BodyTooLarge(Exception):
    """Raised inside a request's body read once it passes the size limit."""


def _hostname(netloc: str) -> str:
    netloc = netloc.strip().lower()
    if netloc.startswith("["):
        return netloc[1:netloc.find("]")] if "]" in netloc else netloc
    return netloc.rsplit(":", 1)[0] if netloc.count(":") == 1 else netloc


def _forbidden(message: str, status: int = 403) -> JSONResponse:
    return JSONResponse({"detail": message, "code": "forbidden"}, status_code=status)


@app.middleware("http")
async def _guard(request: Request, call_next):
    """Refuse anything that is not a same-origin request to a local host name.

    * Host check: a DNS-rebinding page reaches 127.0.0.1 under its OWN host
      name; refusing unknown Host headers stops it reading images or writing
      corrections.
    * Client check: without an access token only connections from this
      computer are served, even if the server was bound to every interface
      (``--host 0.0.0.0``). A client on the network can send any Host header,
      so the Host check alone does not keep it out.
    * Origin check: a page on another site can still send a "simple" POST
      (e.g. a multipart upload) to localhost. Writes must come from this app.
    * Size check: a body that declares more than the limit is refused before
      it is read; :class:`_BodyLimit` stops one that does not declare it.
    * Optional access token (``PLAQUE_REVIEWER_ACCESS_TOKEN``), set by
      ``tools/serve_lan.py`` when the reviewer is exposed on the network.
    """
    host = request.headers.get("host", "")
    if _hostname(host) not in _allowed_hosts():
        return _forbidden("Unknown host name. Open the reviewer at http://127.0.0.1.", 400)

    token = _access_token()
    if not token and not _client_is_local(request):
        return _forbidden("The reviewer only serves this computer. Use tools/serve_lan.py "
                          "to open it to the network.")

    if request.method in _UNSAFE:
        origin = request.headers.get("origin")
        site = request.headers.get("sec-fetch-site", "")
        if origin is not None:
            if origin == "null" or urlsplit(origin).netloc.lower() != host.lower():
                return _forbidden("Cross-site request refused.")
        elif site in ("cross-site", "same-site"):
            return _forbidden("Cross-site request refused.")

        limit = _body_limit(request.url.path)
        length = request.headers.get("content-length")
        if length is not None and length.isdigit() and int(length) > limit:
            return _forbidden(_too_large(limit), 413)

    set_cookie = False
    if token and request.url.path != "/api/health":
        # Compared as bytes: compare_digest refuses str with non-ASCII characters.
        expected = token.encode("utf-8")
        given = (request.cookies.get(_TOKEN_COOKIE) or "").encode("utf-8")
        query = request.query_params.get("token", "").encode("utf-8")
        if query and hmac.compare_digest(query, expected):
            set_cookie = True
        elif not hmac.compare_digest(given, expected):
            return _forbidden("Access token required. Open the link printed by serve_lan.py.", 401)

    response = await call_next(request)

    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
    if request.url.path.startswith("/static") or request.url.path == "/":
        # Single-user localhost deployment: a cached app.js means an updated
        # reviewer silently keeps running the previous build.
        response.headers["Cache-Control"] = "no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    if request.url.path == "/":
        response.headers["Content-Security-Policy"] = _CSP
    if set_cookie:
        response.set_cookie(_TOKEN_COOKIE, token, httponly=True, samesite="strict")
    return response


app.add_middleware(_BodyLimit)


app.mount("/static", StaticFiles(directory=settings.STATIC_DIR), name="static")


_ASSET_RE = re.compile(r'(src|href)="(/static/[^"?]+)"')


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> RedirectResponse:
    return RedirectResponse("/static/icon.svg")


@app.get("/")
def index() -> HTMLResponse:
    """Serve the single-page application with cache-busted asset URLs.

    Each ``/static/*.js|css`` reference is rewritten to carry the file's
    modification time as a query parameter, so the browser can never keep
    running a stale script after an update.
    """
    index_path = os.path.join(settings.STATIC_DIR, "index.html")
    with open(index_path, "r", encoding="utf-8") as fp:
        html = fp.read()

    def stamp(match: "re.Match[str]") -> str:
        attr, url = match.group(1), match.group(2)
        asset = os.path.join(settings.STATIC_DIR, os.path.basename(url))
        try:
            version = int(os.path.getmtime(asset))
        except OSError:
            return match.group(0)
        return f'{attr}="{url}?v={version}"'

    html = _ASSET_RE.sub(stamp, html).replace("{{APP_VERSION}}", settings.APP_VERSION)
    return HTMLResponse(html, headers={"Cache-Control": "no-store, must-revalidate"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
