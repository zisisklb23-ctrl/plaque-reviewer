"""Start the Plaque Reviewer on this computer: ``python -m plaque_reviewer.app``.

Binds 127.0.0.1 only, so nothing outside this computer can reach it (for
another device, use ``tools/serve_lan.py``, which requires an access token).

* ``--port N``      port to listen on (default 8000).
* ``--no-browser``  do not open the browser once the server answers.

Only one copy runs per output folder (plaque_reviewer/output, or the folder named
by PLAQUE_REVIEWER_OUTPUT_DIR). The first copy holds an OS file lock on
``.reviewer.lock`` in that folder for as long as it runs; the OS drops it when
the process ends, however it ends. A second copy finds the lock taken, opens
the browser at the running server instead, and exits. This is the same lock the
packaged launcher takes.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.request
import webbrowser
from typing import IO, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from plaque_reviewer.app import settings  # noqa: E402
from plaque_reviewer.app.services import storage  # noqa: E402

HOST = "127.0.0.1"
DEFAULT_PORT = 8000
LOCK_NAME = ".reviewer.lock"
INFO_NAME = ".reviewer_running.json"
# The first start can be slow (scientific libraries load, antivirus scans them).
HEALTH_TIMEOUT_S = 90


def lock_path() -> str:
    return os.path.join(settings.OUTPUT_DIR, LOCK_NAME)


def info_path() -> str:
    return os.path.join(settings.OUTPUT_DIR, INFO_NAME)


def try_lock(path: str) -> Optional[IO[str]]:
    """Take the single-instance lock. Returns the open file, or None if another copy holds it."""
    fp = open(settings.assert_write_allowed(path), "a+")
    try:
        if os.name == "nt":  # pragma: no cover - exercised on Windows only
            import msvcrt

            fp.seek(0)
            msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fp.close()
        return None
    return fp


def _healthy(port: int, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/api/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _running_port() -> Optional[int]:
    import json

    try:
        with open(info_path(), "r", encoding="utf-8") as fp:
            return int(json.load(fp)["port"])
    except Exception:
        return None


def _when_ready(port: int, open_browser: bool) -> None:
    deadline = time.time() + HEALTH_TIMEOUT_S
    while time.time() < deadline:
        if _healthy(port):
            storage.atomic_write_json(settings.assert_write_allowed(info_path()),
                                      {"port": port, "pid": os.getpid()})
            url = f"http://{HOST}:{port}"
            print(f"\n  Plaque Reviewer is running: {url}  (Ctrl-C stops it)\n")
            if open_browser:
                webbrowser.open(url)
            return
        time.sleep(0.5)
    print(f"\n  The reviewer did not answer within {HEALTH_TIMEOUT_S} s; see reviewer.log.\n")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m plaque_reviewer.app",
                                     description="Start the Plaque Reviewer on 127.0.0.1.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port to listen on (default 8000)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    settings.ensure_output_dirs()
    lock = try_lock(lock_path())
    if lock is None:
        port = _running_port()
        if port is None or not _healthy(port):
            print("\n  Another Plaque Reviewer is starting or running on this output folder:\n"
                  f"  {settings.OUTPUT_DIR}\n  Close it, or wait a moment and try again.\n")
            return 1
        url = f"http://{HOST}:{port}"
        print(f"\n  The Plaque Reviewer is already running: {url}\n")
        if not args.no_browser:
            webbrowser.open(url)
        return 0

    try:
        import uvicorn
        from plaque_reviewer.app.main import app

        threading.Thread(target=_when_ready, args=(args.port, not args.no_browser), daemon=True).start()
        try:
            uvicorn.run(app, host=HOST, port=args.port)
        except KeyboardInterrupt:
            pass
    finally:
        try:
            os.remove(info_path())
        except OSError:
            pass
        lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
