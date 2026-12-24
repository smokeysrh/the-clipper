#!/usr/bin/env python3
"""youtube_connect.py end to end against FakeGoogle, and the shared env-file store.

The script runs as a real subprocess; the test plays the creator's browser by opening the printed link's
redirect address with the code. Dummy credentials go into a throwaway env file, never the real the real env file.

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        /usr/bin/python3 -B -m unittest discover -s shorts/tests -p 'test_youtube_connect.py' -v
"""

from __future__ import annotations

import http.client
import json
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path

from fake_youtube import ANALYTICS_SCOPE, CLIENT_ID, CLIENT_SECRET, REFRESH_TOKEN, SCOPE, SECRETS, FakeGoogle
from stream_fixtures import SHORTS

import env_store
import youtube_api as yt

CONNECT = SHORTS / "youtube_connect.py"
ENV_LINES = "# other settings\nOPENAI_BASE_URL=http://example.invalid\n\nexport OTHER_TOKEN=keep-me\n"
LINK_START = "https://accounts.google.com/o/oauth2/v2/auth?"
CODE = "4/0AfakeAuthorizationCode-123"
RUN_TIMEOUT_S = 60


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


class ConnectTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="yt-connect-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.google = FakeGoogle()
        self.addCleanup(self.google.close)
        self.google.refresh_tokens.clear()  # nothing is signed in yet
        self.env_file = self.tmp / "settings.env"
        self.env_file.write_text(ENV_LINES, encoding="utf-8")
        self.env_file.chmod(0o600)
        self.client_file = self.tmp / "client_secret_test.json"
        self.client_file.write_text(json.dumps({"installed": {
            "client_id": CLIENT_ID, "project_id": "p", "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token", "client_secret": CLIENT_SECRET,
            "redirect_uris": ["http://localhost"]}}), encoding="utf-8")

    def child_env(self) -> dict:
        return {"HOME": str(self.tmp), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "TMPDIR": str(self.tmp),
                "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "SHORTS_ENV_FILE": str(self.env_file),
                "SHORTS_YT_API_ORIGIN": self.google.url, "SHORTS_YT_TOKEN_ORIGIN": self.google.url}

    def start(self, *args: str) -> subprocess.Popen:
        proc = subprocess.Popen([sys.executable, "-B", "-u", str(CONNECT), *args], env=self.child_env(), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        return proc

    def read_link(self, proc: subprocess.Popen) -> tuple[dict, list[str]]:
        """The query of the printed Google link, and every line printed up to it."""
        seen: list[str] = []
        while True:
            line = proc.stdout.readline()  # type: ignore[union-attr]
            if not line:
                self.fail("no link printed:\n" + "\n".join(seen) + (proc.stderr.read() if proc.stderr else ""))  # type: ignore[union-attr]
            seen.append(line.rstrip("\n"))
            if line.startswith(LINK_START):
                query = {k: v[0] for k, v in urllib.parse.parse_qs(line.strip()[len(LINK_START):]).items()}
                return query, seen

    def finish(self, proc: subprocess.Popen, seen: list[str]) -> tuple[int, str, str]:
        """Close stdin, read what is left of the output through the same buffered readers, and wait for the exit."""
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        out = proc.stdout.read()  # type: ignore[union-attr]
        err = proc.stderr.read()  # type: ignore[union-attr]
        proc.wait(timeout=RUN_TIMEOUT_S)
        proc.stdout.close()  # type: ignore[union-attr]
        proc.stderr.close()  # type: ignore[union-attr]
        return proc.returncode, "\n".join(seen) + "\n" + out, err

    def register_code(self, query: dict, code: str) -> None:
        """Google remembers which challenge and redirect address an authorization code was issued for."""
        self.google.codes[code] = {"challenge": query["code_challenge"], "redirect_uri": query["redirect_uri"]}

    def browser(self, query: dict, *, code: str | None = CODE, error: str | None = None, state: str | None = None,
                host: str | None = None, path: str = "/") -> int:
        """What the creator's browser does after Google: open the redirect address with the code (or an error)."""
        redirect = urllib.parse.urlsplit(query["redirect_uri"])
        params = {"state": state if state is not None else query["state"]}
        if error:
            params["error"] = error
        elif code:
            params["code"] = code
            self.register_code(query, code)
        conn = http.client.HTTPConnection(redirect.hostname, redirect.port, timeout=10)
        conn.putrequest("GET", f"{path}?{urllib.parse.urlencode(params)}", skip_host=True)
        conn.putheader("Host", host or f"{redirect.hostname}:{redirect.port}")
        conn.endheaders()
        status = conn.getresponse().status
        conn.close()
        return status

    def assert_env_untouched(self) -> None:
        self.assertEqual(self.env_file.read_text(encoding="utf-8"), ENV_LINES)

    def run_to_end(self, *args: str, **browser_options) -> tuple[int, str, str, dict]:
        proc = self.start(*args)
        query, seen = self.read_link(proc)
        self.browser(query, **browser_options)
        code, out, err = self.finish(proc, seen)
        return code, out, err, query


class SignInTest(ConnectTestBase):
    def test_sign_in_saves_the_token_and_names_the_channel(self) -> None:
        code, out, err, query = self.run_to_end("--client-json", str(self.client_file))
        self.assertEqual(code, 0, out + err)
        self.assertEqual((query["scope"], query["response_type"], query["access_type"], query["code_challenge_method"]),
                         (f"{SCOPE} {ANALYTICS_SCOPE}", "code", "offline", "S256"))
        self.assertEqual(query["client_id"], CLIENT_ID)
        self.assertTrue(query["redirect_uri"].startswith("http://127.0.0.1:"), "the loopback address, this machine only")
        self.assertIn("isn't verified", out)
        self.assertIn("Advanced", out)
        self.assertIn("Connected to the YouTube channel \"the creator's Build Log\"", out)
        self.assertIn("youtube.com/verify", out)
        saved = self.env_file.read_text(encoding="utf-8")
        self.assertTrue(saved.startswith(ENV_LINES), "every other line is kept")
        creds = yt.read_credentials(self.env_file)
        self.assertIsNotNone(creds)
        assert creds is not None
        self.assertEqual((creds.client_id, creds.client_secret), (CLIENT_ID, CLIENT_SECRET))
        self.assertIn(creds.refresh_token, self.google.refresh_tokens)
        self.assertEqual(mode(self.env_file), 0o600)
        for secret in (*SECRETS, creds.refresh_token, CODE):
            self.assertNotIn(secret, out + err, "nothing secret is printed")

    def test_the_saved_token_works_after_a_restart_and_a_second_sign_in_replaces_it_in_place(self) -> None:
        self.run_to_end("--client-json", str(self.client_file))
        first = yt.read_credentials(self.env_file)
        assert first is not None
        # A later process starts from the file alone: it refreshes by itself, with no browser.
        env = self.child_env()
        done = subprocess.run([sys.executable, "-B", "-c",
                               "import sys; sys.path.insert(0, %r); import youtube_api as yt; "
                               "c = yt.read_credentials(); print(yt.Client(c).channel_title())" % str(SHORTS)],
                              env=env, capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "the creator's Build Log"), done.stderr)
        code, out, err, _ = self.run_to_end(code="4/0AfakeSecondAuthorizationCode")  # no --client-json: the saved client is reused
        self.assertEqual(code, 0, out + err)
        second = yt.read_credentials(self.env_file)
        assert second is not None
        self.assertNotEqual(first.refresh_token, second.refresh_token)
        saved = self.env_file.read_text(encoding="utf-8")
        self.assertEqual(saved.count(yt.REFRESH_TOKEN_NAME + "="), 1, "replaced, not appended")

    def test_only_the_real_redirect_counts(self) -> None:
        proc = self.start("--client-json", str(self.client_file))
        query, seen = self.read_link(proc)
        self.assertEqual(self.browser(query, state="not-our-state"), 400, "a redirect with another state is refused")
        self.assertEqual(self.browser(query, host="evil.example"), 404, "a rebinding Host is refused")
        self.assertEqual(self.browser(query, path="/other"), 404)
        self.assertIsNone(proc.poll(), "the script keeps waiting for the real answer")
        self.assertEqual(self.browser(query), 200)
        code, out, err = self.finish(proc, seen)
        self.assertEqual(code, 0, out + err)


class ManualSignInTest(ConnectTestBase):
    """--manual: the browser is on another computer, so the redirect can't reach this machine; the address it ends on is pasted."""

    def paste(self, proc: subprocess.Popen, text: str) -> None:
        assert proc.stdin is not None
        proc.stdin.write(text + "\n")
        proc.stdin.close()

    def test_the_pasted_address_completes_the_sign_in(self) -> None:
        proc = self.start("--client-json", str(self.client_file), "--manual")
        query, seen = self.read_link(proc)
        self.assertEqual(urllib.parse.urlsplit(query["redirect_uri"]).port, 48721, "no local server: nothing listens there")
        self.register_code(query, CODE)
        self.paste(proc, f"{query['redirect_uri']}/?state={query['state']}&code={urllib.parse.quote(CODE)}&scope=ignored")
        code, out, err = self.finish(proc, seen)
        self.assertEqual(code, 0, out + err)
        self.assertIn("Connected to the YouTube channel", out)
        creds = yt.read_credentials(self.env_file)
        assert creds is not None
        self.assertIn(creds.refresh_token, self.google.refresh_tokens)
        for secret in (*SECRETS, creds.refresh_token, CODE):
            self.assertNotIn(secret, out + err)

    def test_an_address_with_another_state_or_no_code_is_refused_and_saves_nothing(self) -> None:
        cases = {"other state": lambda q: "http://127.0.0.1:48721/?state=nope&code=abc",
                 "no code": lambda q: f"http://127.0.0.1:48721/?state={q['state']}",
                 "not an address": lambda q: "hello"}
        for name, address in cases.items():
            with self.subTest(name):
                proc = self.start("--client-json", str(self.client_file), "--manual")
                query, seen = self.read_link(proc)
                self.paste(proc, address(query))
                code, out, err = self.finish(proc, seen)
                self.assertEqual(code, 1)
                self.assertIn("isn't the address Google sent the browser to", out)
                self.assertNotIn("Traceback", err)
                self.assert_env_untouched()

    def test_nothing_pasted_is_a_plain_message(self) -> None:
        proc = self.start("--client-json", str(self.client_file), "--manual")
        query, seen = self.read_link(proc)
        assert proc.stdin is not None
        proc.stdin.close()
        code, out, err = self.finish(proc, seen)
        self.assertEqual(code, 1)
        self.assertIn("nothing was pasted", out)
        self.assert_env_untouched()


class SignInFailureTest(ConnectTestBase):
    def test_a_refused_allow_step_is_a_plain_message_and_saves_nothing(self) -> None:
        code, out, err, _ = self.run_to_end("--client-json", str(self.client_file), code=None, error="access_denied")
        self.assertEqual(code, 1)
        self.assertIn("access wasn't given", out)
        self.assertNotIn("Traceback", err)
        self.assert_env_untouched()

    def test_google_sending_no_refresh_token_is_explained_and_saves_nothing(self) -> None:
        self.google.omit_refresh_token = True
        code, out, err, _ = self.run_to_end("--client-json", str(self.client_file))
        self.assertEqual(code, 1)
        self.assertIn("no long-lived sign-in", out)
        self.assertIn("myaccount.google.com/connections", out)
        self.assert_env_untouched()

    def test_a_missing_youtube_permission_is_explained_and_saves_nothing(self) -> None:
        self.google.granted_scope = "openid"
        code, out, err, _ = self.run_to_end("--client-json", str(self.client_file))
        self.assertEqual(code, 1)
        self.assertIn("YouTube access wasn't ticked", out)
        self.assert_env_untouched()

    def test_a_missing_analytics_permission_is_explained_and_saves_nothing(self) -> None:
        """Google lets a person untick a box; without analytics the first-week numbers could never be read."""
        self.google.granted_scope = SCOPE
        code, out, err, _ = self.run_to_end("--client-json", str(self.client_file))
        self.assertEqual(code, 1)
        self.assertIn("analytics access wasn't ticked", out)
        self.assert_env_untouched()

    def test_a_code_google_refuses_is_a_plain_message(self) -> None:
        proc = self.start("--client-json", str(self.client_file))
        query, seen = self.read_link(proc)
        self.google.fail_next("POST", "/token", (400, {"error": "invalid_grant"}))
        self.browser(query)
        code, out, _ = self.finish(proc, seen)
        self.assertEqual(code, 1)
        self.assertIn("Google refused the sign-in code (invalid_grant)", out)
        self.assert_env_untouched()

    def test_the_wrong_kind_of_client_file_is_refused_before_any_link(self) -> None:
        cases = {"web client": {"web": {"client_id": CLIENT_ID}}, "no id": {"installed": {}}, "not an object": []}
        for name, body in cases.items():
            with self.subTest(name):
                self.client_file.write_text(json.dumps(body), encoding="utf-8")
                done = subprocess.run([sys.executable, "-B", str(CONNECT), "--client-json", str(self.client_file)], env=self.child_env(),
                                      capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
                self.assertEqual(done.returncode, 1)
                self.assertIn("YouTube sign-in didn't finish", done.stdout)
                self.assertNotIn(LINK_START, done.stdout)
                self.assertNotIn("Traceback", done.stderr)
        self.assert_env_untouched()

    def test_no_saved_client_and_no_file_says_what_to_do(self) -> None:
        done = subprocess.run([sys.executable, "-B", str(CONNECT)], env=self.child_env(), capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
        self.assertEqual(done.returncode, 1)
        self.assertIn("--client-json", done.stdout)


class EnvStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="env-store-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.path = self.tmp / ".env"

    def test_names_are_replaced_in_place_deduplicated_or_appended_and_other_lines_kept(self) -> None:
        self.path.write_text("# c\nA_ONE=old-value-1\nB=keep-this-1\nexport A_ONE=old-value-2\n", encoding="utf-8")
        env_store.write_env_values(self.path, {"A_ONE": "new-value-1", "C_TWO": "added-value-1"})
        self.assertEqual(self.path.read_text(encoding="utf-8"), "# c\nA_ONE=new-value-1\nB=keep-this-1\nC_TWO=added-value-1\n")
        self.assertEqual(mode(self.path), 0o600)
        self.assertEqual(env_store.read_env_value("A_ONE", self.path), "new-value-1")

    def test_unsafe_values_are_refused_and_the_file_is_untouched(self) -> None:
        self.path.write_text("KEEP=me-me-me-me\n", encoding="utf-8")
        for bad in ("short", "has space in it", "line\nbreak-value", 'quote"value-1', "x" * 600, ""):
            with self.subTest(bad=bad[:12]), self.assertRaises(ValueError):
                env_store.write_env_values(self.path, {"GOOD_NAME": bad})
        with self.assertRaises(ValueError):
            env_store.write_env_values(self.path, {"bad name": "fine-value-1"})
        self.assertEqual(self.path.read_text(encoding="utf-8"), "KEEP=me-me-me-me\n")

    def test_reads_follow_dotenv_quoting_and_a_missing_file_is_none(self) -> None:
        self.assertIsNone(env_store.read_env_value("X", self.path))
        self.path.write_text("X='quoted-value'\nY=plain-value # comment\nZ=\nX2=1\n", encoding="utf-8")
        self.assertEqual(env_store.read_env_value("X", self.path), "quoted-value")
        self.assertEqual(env_store.read_env_value("Y", self.path), "plain-value")
        self.assertIsNone(env_store.read_env_value("Z", self.path))

    def test_a_symlinked_env_file_is_written_through_the_link(self) -> None:
        real = self.tmp / "real.env"
        real.write_text("A=1\n", encoding="utf-8")
        link = self.tmp / "link.env"
        link.symlink_to(real)
        env_store.write_env_values(link, {"B_NAME": "value-value"})
        self.assertTrue(link.is_symlink())
        self.assertIn("B_NAME=value-value", real.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
