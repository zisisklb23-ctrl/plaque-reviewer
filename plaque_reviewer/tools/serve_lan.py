#!/usr/bin/env python3
"""Serve the Plaque Reviewer to other devices on the same network (e.g. an iPad).

By default the reviewer binds to 127.0.0.1, which only this Mac can reach. This
binds to all interfaces and prints the URL to open on the tablet.

    python -m plaque_reviewer.tools.serve_lan

ACCESS: every run creates a fresh random access token. Only the link printed
here (which carries the token) opens the reviewer; the browser then keeps the
token in a cookie. Anyone on the network without the link gets "access token
required". Use it on a lab or home network you trust: the connection itself is
plain HTTP, not encrypted.
"""

from __future__ import annotations

import logging
import os
import secrets
import socket
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

PORT = 8000
_REDACTED = "<token>"


class RedactToken(logging.Filter):
    """Replace the access token in a log line, so the console never shows it.

    uvicorn's access log prints every request path WITH its query string, which
    for the first request is ``/?token=...``.
    """

    def __init__(self, token: str) -> None:
        super().__init__()
        self.token = token

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if self.token and self.token in message:
            record.msg = message.replace(self.token, _REDACTED)
            record.args = ()
        return True


def build_server(token: str, port: int = PORT):
    """The uvicorn server for network mode, with the token kept out of its logs."""
    import uvicorn
    from plaque_reviewer.app.main import app

    config = uvicorn.Config(app, host="0.0.0.0", port=port)   # configures uvicorn's loggers
    redact = RedactToken(token)
    for name in ("uvicorn.access", "uvicorn.error"):
        logging.getLogger(name).addFilter(redact)
    return uvicorn.Server(config)


def lan_ip() -> str:
    """This machine's address on the local network.

    Opens a UDP socket toward a public address to discover which interface the
    OS would route through; no packet is actually sent.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main() -> None:
    ip = lan_ip()
    token = secrets.token_urlsafe(16)
    # Read by the app's request guard (plaque_reviewer/app/main.py): requests
    # must carry this token, and the LAN address is accepted as a host name.
    os.environ["PLAQUE_REVIEWER_ACCESS_TOKEN"] = token
    os.environ["PLAQUE_REVIEWER_ALLOWED_HOSTS"] = ",".join(filter(None, [
        os.environ.get("PLAQUE_REVIEWER_ALLOWED_HOSTS", ""), ip, socket.gethostname().lower()]))

    server = build_server(token)

    print()
    print("=" * 66)
    print("  Plaque Reviewer — available on this network")
    print("=" * 66)
    print(f"  On this Mac : http://localhost:{PORT}/?token={token}")
    print(f"  On your iPad: http://{ip}:{PORT}/?token={token}")
    print()
    print("  The iPad must be on the SAME Wi-Fi network. Only these links work;")
    print("  a new token is made every time you start this. Stop with Ctrl-C.")
    print("=" * 66)
    print()

    server.run()


if __name__ == "__main__":
    main()
