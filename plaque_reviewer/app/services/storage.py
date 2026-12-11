"""Crash-safe, concurrency-safe file writes for everything the reviewer stores.

Every correction record, results table, exported mask and overlay, Cohort
export or recompute table and trained model goes through this module. (Uploaded images are
streamed straight into their own new folder, which is removed again if the
upload fails; the log is appended by the logging module.) Two reasons:

**Atomicity.** A file is written to a uniquely named temporary file in the same
folder, flushed to disk, and only then renamed over the target. A crash, a
power cut or a killed server therefore leaves either the old file or the new
one, never a truncated one. Before this module, ``master_reviewed_burden.csv``
was rewritten in place, and a reader could catch it at 0 bytes.

**Mutual exclusion.** A correction record or the master CSV is updated by
read-modify-write. Two requests doing that at once (two browser tabs, or two
servers started from the same folder) used to interleave, so one save was
silently lost while the client was told it had succeeded. :func:`locked`
serialises those updates, both between threads of one server and between
processes, using an OS file lock kept in ``output/.locks``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Iterator, Optional

# On Windows, antivirus or the search indexer can hold a freshly written file
# open for a moment, which makes ``os.replace`` raise PermissionError. A short
# retry rides that out instead of failing the operator's save.
_REPLACE_ATTEMPTS = 10
_REPLACE_RETRY_S = 0.1

# How long a writer waits for another writer of the same file before giving up
# with a clear error. Saves and exports take well under a second each.
LOCK_TIMEOUT_S = 30.0

# Lock files are kept together in one folder (set by settings.configure to
# output/.locks) instead of beside every record. None = beside the target.
LOCK_DIR: Optional[str] = None

_thread_locks: Dict[str, threading.Lock] = {}
_thread_locks_guard = threading.Lock()


class LockTimeout(RuntimeError):
    """Another writer held the file for longer than :data:`LOCK_TIMEOUT_S`."""


def _thread_lock(key: str) -> threading.Lock:
    with _thread_locks_guard:
        lock = _thread_locks.get(key)
        if lock is None:
            lock = _thread_locks[key] = threading.Lock()
        return lock


def _os_lock(fd: int) -> None:
    if os.name == "nt":  # pragma: no cover - exercised on Windows only
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _os_unlock(fd: int) -> None:
    if os.name == "nt":  # pragma: no cover - exercised on Windows only
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def locked(path: str, timeout: float = LOCK_TIMEOUT_S) -> Iterator[None]:
    """Hold an exclusive lock on ``path`` for the duration of the block.

    The lock is an OS lock on a small file in :data:`LOCK_DIR`, so it also
    excludes a second server process working on the same output folder.
    """
    key = os.path.realpath(path)
    tlock = _thread_lock(key)
    deadline = time.monotonic() + timeout
    if not tlock.acquire(timeout=timeout):
        raise LockTimeout(f"{os.path.basename(path)} is busy; try again in a moment")
    try:
        folder, name = os.path.split(key)
        if LOCK_DIR:
            folder = LOCK_DIR
            name = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16] + "_" + name[-40:]
        os.makedirs(folder, exist_ok=True)
        lock_path = os.path.join(folder, f".{name}.lock" if not LOCK_DIR else f"{name}.lock")
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            while True:
                try:
                    _os_lock(fd)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise LockTimeout(
                            f"{os.path.basename(path)} is being written by another "
                            "Plaque Reviewer window; try again in a moment"
                        ) from None
                    time.sleep(0.05)
            try:
                yield
            finally:
                _os_unlock(fd)
        finally:
            os.close(fd)
    finally:
        tlock.release()


def _replace(src: str, dst: str) -> None:
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(_REPLACE_RETRY_S)


def atomic_write(path: str, writer: Callable[[str], None]) -> None:
    """Have ``writer(tmp_path)`` produce the file, then move it into place.

    ``writer`` receives a path with the same extension as ``path`` (so image
    libraries pick the right format) inside the target folder (so the final
    rename never crosses a filesystem).
    """
    folder = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(folder, exist_ok=True)
    base, ext = os.path.splitext(os.path.basename(path))
    fd, tmp = tempfile.mkstemp(prefix=f".{base}.", suffix=f".tmp{ext}", dir=folder)
    os.close(fd)
    try:
        writer(tmp)
        with open(tmp, "rb") as fp:
            os.fsync(fp.fileno())
        _replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


def atomic_write_text(path: str, text: str) -> None:
    def _w(tmp: str) -> None:
        with open(tmp, "w", encoding="utf-8", newline="") as fp:
            fp.write(text)

    atomic_write(path, _w)


def atomic_write_json(path: str, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2))


def atomic_write_csv(path: str, frame: Any) -> None:
    """Write a pandas DataFrame atomically, without the index column."""
    atomic_write(path, lambda tmp: frame.to_csv(tmp, index=False))
