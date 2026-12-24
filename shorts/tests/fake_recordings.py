"""A local stand-in for the read-only recordings share on the recording PC.

It speaks the two things `recordings.py` uses, the way rclone's WebDAV server answers them (the PROPFIND
answer's shape is a real capture, tests/fixtures/rclone-webdav-propfind.xml): `PROPFIND` with `Depth: 1` for the
listing and `GET` with a `Range` header (206 + Content-Range) for the bytes. It is started on a random free port
on 127.0.0.1 and stopped by the test that started it (only this process's own server is ever stopped).

Knobs a test can turn: `drop_after` (the next GET closes its connection after that many body bytes, once),
`ignore_ranges` (the next N ranged GETs are answered 200 from byte 0), `on_chunk(name, offset, sent)` (called after each piece of a
GET body, so a test can grow another file mid-copy), `stop()`/`start(port)` (the PC going to sleep and waking up).
Every request is logged in `requests` as (method, path, range header).
"""

from __future__ import annotations

import re
import socket
import threading
from datetime import datetime, timezone
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote, unquote

PIECE = 16 * 1024


class FakeRecordings:
    def __init__(self) -> None:
        self.files: dict[str, dict] = {}
        self.requests: list[tuple[str, str, str]] = []
        self.drop_after: int | None = None
        self.ignore_ranges = 0
        self.on_chunk = None
        self.status_for: dict[str, int] = {}
        self.lock = threading.Lock()
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.port = 0

    # -- the PC's folder ------------------------------------------------------
    def put(self, name: str, data: bytes, mtime: datetime) -> None:
        with self.lock:
            self.files[name] = {"data": bytes(data), "mtime": mtime.astimezone(timezone.utc)}

    def grow(self, name: str, more: bytes, mtime: datetime) -> None:
        with self.lock:
            self.files[name]["data"] += more
            self.files[name]["mtime"] = mtime.astimezone(timezone.utc)

    def remove(self, name: str) -> None:
        with self.lock:
            self.files.pop(name, None)

    def gets(self) -> list[tuple[str, str, str]]:
        return [r for r in self.requests if r[0] == "GET"]

    # -- the server ------------------------------------------------------
    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def start(self, port: int = 0) -> "FakeRecordings":
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:  # noqa: A002 - keep test output quiet
                return

            def _name(self) -> str:
                return unquote(self.path.split("?", 1)[0]).lstrip("/")

            def do_PROPFIND(self) -> None:  # noqa: N802 (http.server's naming)
                outer.requests.append(("PROPFIND", self.path, self.headers.get("Depth", "")))
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if outer.status_for.get("PROPFIND"):
                    return self._plain(outer.status_for["PROPFIND"])
                body = outer.listing_xml().encode("utf-8")
                self.send_response(207)
                self.send_header("Content-Type", 'text/xml; charset="utf-8"')
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                header = self.headers.get("Range", "")
                outer.requests.append(("GET", self._name(), header))
                if outer.status_for.get("GET"):
                    return self._plain(outer.status_for["GET"])
                with outer.lock:
                    item = outer.files.get(self._name())
                    data = bytes(item["data"]) if item else None
                if data is None:
                    return self._plain(404)
                total, start, end, status = len(data), 0, len(data) - 1, 200
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", header)
                if match and not outer.ignore_ranges:
                    start = int(match.group(1))
                    end = min(int(match.group(2)) if match.group(2) else total - 1, total - 1)
                    if start >= total:
                        return self._plain(416)
                    status = 206
                elif match:
                    outer.ignore_ranges -= 1
                body = data[start:end + 1]
                self.send_response(status)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(body)))
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Connection", "close")
                self.end_headers()
                sent, limit = 0, outer.drop_after
                try:
                    while sent < len(body):
                        piece = body[sent:sent + PIECE]
                        if limit is not None and sent + len(piece) > limit:
                            piece = piece[:max(0, limit - sent)]
                            self.wfile.write(piece)
                            self.wfile.flush()
                            outer.drop_after = None  # once
                            self.close_connection = True
                            self.connection.shutdown(socket.SHUT_RDWR)
                            return
                        self.wfile.write(piece)
                        sent += len(piece)
                        if outer.on_chunk:
                            outer.on_chunk(self._name(), start, sent)
                except OSError:  # the client hung up (it stopped copying on purpose): nothing to report
                    self.close_connection = True

            def _plain(self, status: int) -> None:
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()

            def _refuse(self) -> None:  # read-only, as the real share is (rclone --read-only)
                outer.requests.append((self.command, self.path, ""))
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self._plain(405)

            do_PUT = do_DELETE = do_MKCOL = do_MOVE = do_COPY = do_PROPPATCH = do_POST = _refuse  # noqa: N815

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)  # the default 0.5 s made every stop() wait up to half a second
        self.thread.start()
        return self

    def stop(self) -> None:
        """The PC going to sleep: the port stops answering (connection refused)."""
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        if self.thread is not None:
            self.thread.join(timeout=5)
            self.thread = None

    def listing_xml(self) -> str:
        with self.lock:
            rows = []
            for name, item in sorted(self.files.items()):
                rows.append(
                    f"<D:response><D:href>/{quote(name)}</D:href><D:propstat><D:prop>"
                    f"<D:getcontentlength>{len(item['data'])}</D:getcontentlength>"
                    f"<D:getlastmodified>{format_datetime(item['mtime'], usegmt=True)}</D:getlastmodified>"
                    "<D:resourcetype></D:resourcetype></D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>")
        root = ("<D:response><D:href>/</D:href><D:propstat><D:prop><D:getlastmodified>Sat, 12 Dec 2026 15:54:14 GMT</D:getlastmodified>"
                '<D:resourcetype><D:collection xmlns:D="DAV:"/></D:resourcetype></D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat>'
                "<D:propstat><D:prop><D:getcontentlength></D:getcontentlength></D:prop><D:status>HTTP/1.1 404 Not Found</D:status></D:propstat></D:response>")
        return '<?xml version="1.0" encoding="UTF-8"?><D:multistatus xmlns:D="DAV:">' + root + "".join(rows) + "</D:multistatus>"
