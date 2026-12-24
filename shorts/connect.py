#!/usr/bin/env python3
"""One-time Zernio setup for the Stream Shorts publisher.

Gets the creator's Zernio API key onto this machine without it passing through chat, saves it as
ZERNIO_API_KEY in the env file (.env next to config.json, mode 0600), then writes the connected
accounts to accounts-status.json (target + handle only).

  connect.py           Zernio's browser sign-in, the device flow of Zernio's own CLI: this prints a
                       link and a code; the creator approves in any browser signed in to Zernio, and
                       Zernio hands a newly created key straight to this script. When the env file
                       already holds a working key it only refreshes the accounts list. A key that is
                       only in this shell's environment does not count: the cron job reads the file.
  connect.py --paste   Fallback: a one-page form on 127.0.0.1 (this machine only) for pasting a key
                       created in Zernio's dashboard under API keys.

The engine's loopback callback is not a key flow: it reports a platform-account connection and
needs a key first ($SHORTS_ENGINE_DIR/src/main/zernio/service.ts), so it is not reused here.
"""

from __future__ import annotations

import argparse
import html
import secrets
import sys
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_store  # noqa: E402
import publish  # noqa: E402
import zernio  # noqa: E402

DEVICE_NAME = "Stream Shorts publisher"  # the key's label in Zernio's API keys list
SIGN_IN_WAIT_S = 15 * 60
PASTE_WAIT_S = 15 * 60
DEFAULT_POLL_S = 5  # the CLI's default when Zernio names no interval
MAX_POLL_S = 30
MAX_FORM_BYTES = 4096
PAGE_HEADERS = {
    "Content-Type": "text/html; charset=utf-8",
    "Cache-Control": "no-store",
    "Content-Security-Policy": ("default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
                                "base-uri 'none'; frame-ancestors 'none'"),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


def write_env_key(path: Path, key: str) -> None:
    """Set ZERNIO_API_KEY in the env file and keep every other line; atomic, mode 0600."""
    if not zernio.valid_key(key):  # no line breaks or quotes can reach the env file
        raise ValueError("refusing to store a malformed key")
    env_store.write_env_values(path, {zernio.KEY_NAME: key})


def sign_in() -> str | None:
    """Zernio's browser sign-in (POST /api/auth/cli/initiate, then poll until approved)."""
    try:
        start = zernio.login_start(DEVICE_NAME)
    except zernio.ZernioError as err:
        print(f"Zernio's browser sign-in didn't start ({err.message}). "
              "Run connect.py --paste to paste a key instead.")
        return None
    device_code, user_code, url = start.get("deviceCode"), start.get("userCode"), start.get("browserUrl")
    if not (isinstance(device_code, str) and device_code and isinstance(user_code, str)
            and user_code.isprintable() and 0 < len(user_code) <= 40 and isinstance(url, str)
            and url.isprintable() and url.startswith(("https://", "http://"))):
        print("Zernio's browser sign-in answered in an unexpected way. "
              "Run connect.py --paste to paste a key instead.")
        return None
    interval = start.get("interval")
    interval = min(interval, MAX_POLL_S) if isinstance(interval, (int, float)) and interval >= 1 else DEFAULT_POLL_S
    expires = publish.parse_time(start.get("expiresAt"))
    remaining = (expires - publish.utcnow()).total_seconds() if expires else SIGN_IN_WAIT_S
    deadline = time.monotonic() + (min(remaining, SIGN_IN_WAIT_S) if remaining > 0 else SIGN_IN_WAIT_S)
    print(f"Open {url} in a browser where you're signed in to Zernio (any device works), "
          f"check that it shows the code {user_code}, and approve.")
    print("Waiting for the approval...", flush=True)
    while time.monotonic() < deadline:
        time.sleep(interval)
        status, body = zernio.login_poll(device_code)
        state = body.get("status")
        if status == 410:
            print("The sign-in expired before it was approved. Run connect.py again.")
            return None
        if status == 200 and state == "authorized":
            key = body.get("apiKey")
            if zernio.valid_key(key):
                return key
            print("Zernio approved the sign-in but sent a key this script can't store safely. "
                  "Run connect.py --paste instead.")
            return None
        if status == 200 and state == "denied":
            print("The sign-in was denied in Zernio. Run connect.py again to retry.")
            return None
    print("The sign-in wasn't approved in time. Run connect.py again.")
    return None


def page(title: str, message: str, form: bool = False) -> bytes:
    field = ('<form method="post" autocomplete="off"><label>Zernio API key<br>'
             '<input type="password" name="key" required autofocus size="40"></label> '
             '<button type="submit">Save</button></form>') if form else ""
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Zernio key</title>'
            '<style>body{font-family:system-ui,sans-serif;max-width:32rem;margin:4rem auto;padding:0 1rem}'
            'input,button{font-size:1rem;padding:.4rem}</style></head><body>'
            f'<h1>{html.escape(title)}</h1><p>{html.escape(message)}</p>{field}</body></html>').encode("utf-8")


def paste_key() -> str | None:
    """Serve one page on 127.0.0.1 until a key Zernio accepts is pasted; it is never echoed or logged."""
    nonce = secrets.token_urlsafe(24)
    found: dict[str, str] = {}
    hosts: set[str] = set()
    ask = ("Paste a Zernio API key with read-write permission (Zernio dashboard, API keys). "
           "It is saved only on this machine.")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002 - no request log at all
            return

        def send(self, status: int, body: bytes) -> None:
            self.send_response(status)
            for name, value in PAGE_HEADERS.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def allowed(self) -> bool:
            if (self.headers.get("Host") or "").lower() not in hosts:  # DNS rebinding
                self.send(400, page("Wrong address", "Open the exact address the setup step printed."))
                return False
            if self.path != f"/{nonce}":
                self.send(404, page("Not found", "Open the exact address the setup step printed."))
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            if self.allowed():
                self.send(200, page("Connect Zernio", ask, form=True))

        def do_POST(self) -> None:  # noqa: N802 - http.server naming
            if not self.allowed():
                return
            origin = self.headers.get("Origin")
            if origin is not None and origin.lower() not in {f"http://{h}" for h in hosts}:
                self.send(403, page("Refused", "Only this page can send the key."))
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if not 0 < length <= MAX_FORM_BYTES:
                self.send(400, page("Connect Zernio", ask, form=True))
                return
            fields = urllib.parse.parse_qs(self.rfile.read(length).decode("utf-8", "replace"))
            candidate = (fields.get("key") or [""])[0].strip()
            if not zernio.valid_key(candidate):
                self.send(400, page("That isn't a Zernio API key", ask, form=True))
                return
            try:
                zernio.Client(candidate).connected()
            except zernio.ZernioError as err:
                why = ("Zernio rejected that key. Copy it again from Zernio's API keys page."
                       if err.status == 401 else f"Couldn't check the key with Zernio ({err.message}). Try again.")
                self.send(400, page("Not saved", why, form=True))
                return
            found["key"] = candidate
            self.send(200, page("Key accepted", "Zernio accepted the key. The setup step saves it on this "
                                                "machine now; you can close this tab."))

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    hosts.update({f"127.0.0.1:{port}", f"localhost:{port}"})
    server.timeout = 1
    print(f"On this machine, open http://127.0.0.1:{port}/{nonce} in a browser and paste a Zernio API key "
          "there (Zernio dashboard, API keys: one with read-write permission; Zernio shows a new key only once).",
          flush=True)
    deadline = time.monotonic() + PASTE_WAIT_S
    try:
        while "key" not in found and time.monotonic() < deadline:
            server.handle_request()
    finally:
        server.server_close()
    if "key" not in found:
        print("No key was pasted within 15 minutes. Run connect.py --paste again.")
        return None
    return found["key"]


def show_accounts(key: str) -> int:
    accounts = zernio.Client(key).connected()
    publish.save_accounts(accounts)
    connected = [f"{zernio.TARGET_NAMES[t]} (@{accounts[t]['handle']})" if accounts[t]["handle"]
                 else zernio.TARGET_NAMES[t] for t in publish.TARGETS if t in accounts]
    missing = [zernio.TARGET_NAMES[t] for t in publish.TARGETS if t not in accounts]
    print("Zernio is connected. Connected accounts: " + (", ".join(connected) or "none yet") + ".")
    if missing:
        print("Not connected yet: " + ", ".join(missing) + ". Connect them in Zernio; "
              "the publisher picks them up on its next run.")
    return 0


def check(key: str) -> int:
    try:
        return show_accounts(key)
    except zernio.ZernioError as err:
        print(f"Couldn't list the Zernio accounts ({err.message}). Run connect.py again in a minute.")
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Connect the Stream Shorts publisher to Zernio.")
    parser.add_argument("--paste", action="store_true",
                        help="paste a key into a page on this machine instead of Zernio's browser sign-in")
    args = parser.parse_args(argv)
    publish.DATA_DIR.mkdir(parents=True, exist_ok=True)
    key = zernio.read_env_file_key()
    if key and not args.paste:
        try:
            return show_accounts(key)
        except zernio.ZernioError as err:
            if err.status != 401:
                print(f"Couldn't check Zernio ({err.message}). Run connect.py again in a minute.")
                return 1
            print("Zernio rejected the saved key, so a new one is needed.")
    key = paste_key() if args.paste else sign_in()
    if key is None:
        return 1
    write_env_key(zernio.ENV_FILE, key)
    print(f"Saved the Zernio key in {zernio.ENV_FILE} (readable only by this user).")
    return check(key)


if __name__ == "__main__":
    sys.exit(main())
