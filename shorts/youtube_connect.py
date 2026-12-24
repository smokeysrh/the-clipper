#!/usr/bin/env python3
"""One-time Google sign-in for the replay clean-up.

Run it on this machine with the creator, on the Google account that owns the YouTube channel:

  youtube_connect.py --client-json ~/Downloads/client_secret_….json    first time (the file Google's console
                                                                        offers when the Desktop client is made)
  youtube_connect.py                                                    again later (uses the saved client)
  youtube_connect.py --manual                                           the browser is on another computer

It prints one link. The creator opens it, signs in and clicks Allow; Google then sends the browser back to a
one-shot page on 127.0.0.1 (this machine only), which hands the one-time code to this script. With --manual
(the browser is on another computer, so 127.0.0.1 is the wrong machine) the browser ends on a page that can't be
reached; the address in its address bar carries the code, and whoever runs the script pastes it in. The code is
single-use and tied to a secret that only this script's memory holds (PKCE). The script
trades the code for a refresh token (PKCE, so the code is useless to anyone else) and saves YOUTUBE_CLIENT_ID,
YOUTUBE_CLIENT_SECRET (when the client has one) and YOUTUBE_REFRESH_TOKEN in the env file (`.env` next to config.json, mode 0600).
Nothing secret is printed, logged or written anywhere else. It ends by naming the channel it can see, so a wrong
Google account is noticed at once.

Needs the OAuth consent screen set to "In production": in Testing mode Google expires the token after 7 days.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import secrets
import sys
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_store  # noqa: E402
import youtube_api as yt  # noqa: E402

CONSENT_WAIT_S = 15 * 60
MANUAL_REDIRECT_PORT = 48721  # --manual: nothing listens here, so the browser ends on a "can't be reached" page that holds the answer
SERVER_POLL_S = 1
MAX_CLIENT_FILE_BYTES = 64 * 1024
PAGE_HEADERS = {
    "Content-Type": "text/html; charset=utf-8",
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


class ConnectError(Exception):
    """Plain-English reason the sign-in did not complete."""


def read_client_file(path: Path) -> tuple[str, str | None]:
    """(client id, secret or None) from Google's downloaded client file ({"installed": {...}})."""
    try:
        if path.stat().st_size > MAX_CLIENT_FILE_BYTES:
            raise ConnectError(f"{path.name} is too big to be Google's client file")
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ConnectError(f"couldn't read {path} as Google's client file (the JSON download from the Desktop client)") from None
    block = data.get("installed") if isinstance(data, dict) else None
    if not isinstance(block, dict):
        raise ConnectError(f"{path.name} isn't a Desktop-app client file: it has no \"installed\" section. "
                           "Create the client with application type Desktop app")
    client_id, secret = block.get("client_id"), block.get("client_secret")
    if not isinstance(client_id, str) or not env_store.SAFE_VALUE.fullmatch(client_id):
        raise ConnectError(f"{path.name} has no usable client_id")
    if secret is not None and not (isinstance(secret, str) and env_store.SAFE_VALUE.fullmatch(secret)):
        raise ConnectError(f"{path.name} has an unusable client_secret")
    return client_id, secret


def pkce_pair() -> tuple[str, str]:
    """(code_verifier, S256 code_challenge) per RFC 7636."""
    verifier = secrets.token_urlsafe(64)  # 86 characters, inside the 43-128 the spec allows
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return verifier, base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def authorization_url(client_id: str, redirect_uri: str, state_token: str, challenge: str) -> str:
    query = {"client_id": client_id, "redirect_uri": redirect_uri, "response_type": "code", "scope": " ".join(yt.SCOPES),
             "state": state_token, "code_challenge": challenge, "code_challenge_method": "S256",
             "access_type": "offline", "prompt": "consent"}  # offline + consent: Google always returns a refresh token
    return f"{yt.AUTH_URL}?{urllib.parse.urlencode(query)}"


def page(title: str, message: str) -> bytes:
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>YouTube sign-in</title>'
            '<style>body{font-family:system-ui,sans-serif;max-width:32rem;margin:4rem auto;padding:0 1rem}</style></head>'
            f'<body><h1>{html.escape(title)}</h1><p>{html.escape(message)}</p></body></html>').encode("utf-8")


def wait_for_redirect(server: HTTPServer, state_token: str) -> dict[str, str]:
    """Serve 127.0.0.1 until Google's redirect arrives. Only the redirect with our `state` counts; the page never echoes the code."""
    got: dict[str, str] = {}
    port = server.server_address[1]
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002 - no request log: the URL carries the code
            return

        def send(self, status: int, body: bytes) -> None:
            self.send_response(status)
            for name, value in PAGE_HEADERS.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            parts = urllib.parse.urlsplit(self.path)
            query = {k: v[0] for k, v in urllib.parse.parse_qs(parts.query).items()}
            if (self.headers.get("Host") or "").lower() not in hosts or parts.path != "/":
                self.send(404, page("Not found", "This page only receives Google's sign-in answer."))
            elif query.get("state") != state_token or ("code" not in query and "error" not in query):
                self.send(400, page("Not the sign-in answer", "Start again from the link the setup step printed."))
            else:
                got.update(query)
                if "code" in query:
                    self.send(200, page("YouTube connected", "You can close this tab and go back to the operator."))
                else:
                    self.send(200, page("Sign-in stopped", "Google reported that access wasn't given. You can close this tab."))

    server.RequestHandlerClass = Handler
    server.timeout = SERVER_POLL_S
    deadline = time.monotonic() + CONSENT_WAIT_S
    while not got and time.monotonic() < deadline:
        server.handle_request()
    return got


def exchange_code(client_id: str, secret: str | None, code: str, verifier: str, redirect_uri: str) -> dict:
    form = {"client_id": client_id, "code": code, "code_verifier": verifier, "grant_type": "authorization_code",
            "redirect_uri": redirect_uri}
    if secret:
        form["client_secret"] = secret
    status, body = yt.post_form(form)
    if status != 200:
        reason = body.get("error") if isinstance(body.get("error"), str) else f"HTTP {status}"
        raise ConnectError(f"Google refused the sign-in code ({yt.sanitize(reason, limit=60)}). Run this script again")
    return body


def parse_pasted(text: str, state_token: str) -> dict[str, str]:
    """The answer from the address a person pasted (manual mode); only an address carrying our `state` counts."""
    query = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlsplit(text.strip()).query).items()}
    if query.get("state") != state_token or ("code" not in query and "error" not in query):
        raise ConnectError("that isn't the address Google sent the browser to after Allow (it must contain code= and state=). "
                           "Run this script again")
    return query


def connect(client_json: Path | None, env_file: Path, manual: bool = False, say=print, read_line=input) -> int:
    secret: str | None
    if client_json:
        client_id, secret = read_client_file(client_json)
    else:
        client_id = env_store.read_env_value(yt.CLIENT_ID_NAME, env_file) or ""
        secret = env_store.read_env_value(yt.CLIENT_SECRET_NAME, env_file)
        if not client_id:
            raise ConnectError("no Google client is saved yet. Run again with --client-json <the file downloaded when the "
                               "Desktop client was created>")
    verifier, challenge = pkce_pair()
    state_token = secrets.token_urlsafe(24)
    server = None if manual else HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    redirect_uri = f"http://127.0.0.1:{MANUAL_REDIRECT_PORT if server is None else server.server_address[1]}"
    say("Open this link in a browser signed in to the Google account that owns the YouTube channel:")
    say(authorization_url(client_id, redirect_uri, state_token, challenge))
    say("Google will warn that the app isn't verified (it is our own app): click Advanced, then \"Go to … (unsafe)\", "
        "then Continue and Allow.")
    sys.stdout.flush()
    if server is None:
        say("After Allow, the browser shows a page that can't be reached (this machine isn't the browser's). That is expected: "
            "copy that page's full address from the address bar and paste it here, then press Enter.")
        sys.stdout.flush()
        answer = parse_pasted(read_line(), state_token)
    else:
        say("Waiting up to 15 minutes...")
        sys.stdout.flush()
        try:
            answer = wait_for_redirect(server, state_token)
        finally:
            server.server_close()
    if not answer:
        raise ConnectError("no answer from Google within 15 minutes. Run this script again")
    if "code" not in answer:
        raise ConnectError("Google reported that access wasn't given (the Allow step was cancelled or refused). Run this script again")
    tokens = exchange_code(client_id, secret, answer["code"], verifier, redirect_uri)
    refresh = tokens.get("refresh_token")
    if not (isinstance(refresh, str) and env_store.SAFE_VALUE.fullmatch(refresh)):
        raise ConnectError("Google gave no long-lived sign-in (refresh token). Remove this app's access at "
                           "myaccount.google.com/connections, then run this script again")
    granted = str(tokens.get("scope", "")).split()
    if yt.SCOPE not in granted:
        raise ConnectError("YouTube access wasn't ticked on Google's permission screen. Run this script again and tick it")
    if yt.ANALYTICS_SCOPE not in granted:  # the first-week numbers need it; Google lets a person untick each box
        raise ConnectError("YouTube analytics access wasn't ticked on Google's permission screen. Run this script again "
                           "and tick every box")
    values = {yt.CLIENT_ID_NAME: client_id, yt.REFRESH_TOKEN_NAME: refresh}
    if secret:
        values[yt.CLIENT_SECRET_NAME] = secret
    env_store.write_env_values(env_file, values)
    say(f"Saved the YouTube sign-in in {env_file} (readable only by this user).")
    channel = yt.Client(yt.Credentials(client_id, secret, refresh)).channel_title()
    say(f"Connected to the YouTube channel \"{channel}\". If that is the wrong channel, run this script again with the right account.")
    say("Custom thumbnails need a phone-verified channel (youtube.com/verify); Google's API can't tell us, so the first "
        "replay clean-up shows it if the channel isn't.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Connect the replay clean-up to the creator's YouTube channel (one-time Google sign-in).")
    parser.add_argument("--client-json", type=Path, help="Google's downloaded Desktop-client file (first time only)")
    parser.add_argument("--manual", action="store_true",
                        help="the browser is on another computer: paste the address it ends on instead of catching the redirect here")
    args = parser.parse_args(argv)
    try:
        return connect(args.client_json, env_store.ENV_FILE, args.manual)
    except EOFError:
        print("YouTube sign-in didn't finish: nothing was pasted. Run this script again.")
        return 1
    except (ConnectError, yt.YouTubeError) as problem:
        print(f"YouTube sign-in didn't finish: {(problem.message if isinstance(problem, yt.YouTubeError) else str(problem)).rstrip('.')}.")
        return 1
    except (OSError, ValueError) as problem:
        print(f"YouTube sign-in didn't finish: {type(problem).__name__} while saving or reading a file.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
