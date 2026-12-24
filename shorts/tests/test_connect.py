#!/usr/bin/env python3
"""connect.py end to end against FakeZernio: Zernio's browser sign-in (the CLI device flow) and the
loopback paste page. A dummy key goes into a throwaway env file, never the real the real env file.

Run (bytecode-prefix safe):
  env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    python3 -B -m unittest discover -s shorts/tests -p 'test_connect*.py'
"""

from __future__ import annotations

import http.client
import json
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path

TESTS = Path(__file__).resolve().parent
CONNECT = TESTS.parent / "connect.py"
sys.path.insert(0, str(TESTS.parent))
sys.path.insert(0, str(TESTS))
import connect  # noqa: E402
from test_zernio import KEY, FakeZernio  # noqa: E402

ENV_LINES = "# other settings\nOPENAI_BASE_URL=http://example.invalid\n\nexport OTHER_TOKEN=keep-me\n"
ACCOUNTS_LINE = ("Zernio is connected. Connected accounts: YouTube (@examplechannel), TikTok (@exampletok), "
                 "Instagram (@example.reels), X (@examplex).")


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


class ConnectTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="connect-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.data = self.tmp / "data" / "shorts"
        self.env_file = self.tmp / "settings.env"
        self.env_file.write_text(ENV_LINES)
        self.env_file.chmod(0o600)
        self.zernio = self.use_zernio()

    def use_zernio(self, **options) -> FakeZernio:
        fake = FakeZernio(**options)
        self.addCleanup(fake.close)
        self.zernio = fake
        return fake

    def env(self) -> dict:
        return {"HOME": str(self.tmp), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "TMPDIR": str(self.tmp),
                "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "SHORTS_DATA_DIR": str(self.data),
                "SHORTS_ENV_FILE": str(self.env_file), "SHORTS_ZERNIO_ORIGIN": self.zernio.url}

    def run_connect(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-B", str(CONNECT), *args], env=self.env(), capture_output=True,
                              text=True, timeout=120)

    def status(self) -> dict:
        return json.loads((self.data / "accounts-status.json").read_text())


class BrowserSignIn(ConnectTest):
    def test_sign_in_saves_the_key_and_lists_accounts(self) -> None:
        result = self.run_connect()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f"Open {self.zernio.url}/cli/authorize?code=WXYZ-2345 in a browser", result.stdout)
        self.assertIn("shows the code WXYZ-2345", result.stdout)
        self.assertIn(ACCOUNTS_LINE, result.stdout)
        for secret in (KEY, self.zernio.device_code):
            self.assertNotIn(secret, result.stdout + result.stderr)
        self.assertEqual(self.env_file.read_text(), ENV_LINES + f"ZERNIO_API_KEY={KEY}\n")
        self.assertEqual(mode(self.env_file), 0o600)
        status = self.status()
        self.assertEqual((status["zernioConnected"], status["lastError"]), (True, None))
        self.assertEqual([a["target"] for a in status["accounts"]], ["youtube", "tiktok", "instagram", "x"])
        self.assertTrue(all(set(a) == {"target", "handle"} for a in status["accounts"]))
        status_text = (self.data / "accounts-status.json").read_text()
        self.assertNotIn(KEY, status_text)
        self.assertNotIn("66b2e19d8c3f5a7e9d0b1c0", status_text)  # no account ids
        [start] = self.zernio.calls("POST", "/api/auth/cli/initiate")
        self.assertEqual((start["body"], start["auth"]), ({"deviceName": "Stream Shorts publisher"}, "missing"))
        polls = self.zernio.calls("GET", "/api/auth/cli/poll")
        self.assertEqual([p["auth"] for p in polls], ["device", "device"])  # pending, then authorized

    def test_saved_working_key_only_refreshes_the_accounts(self) -> None:
        self.env_file.write_text(ENV_LINES + f"ZERNIO_API_KEY={KEY}\n")
        before = self.env_file.read_bytes()
        result = self.run_connect()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn(ACCOUNTS_LINE, result.stdout)
        self.assertEqual(self.zernio.calls("POST", "/api/auth/cli"), [])
        self.assertEqual(self.env_file.read_bytes(), before)
        self.assertTrue(self.status()["zernioConnected"])

    def test_key_only_in_this_shell_is_still_saved_for_cron(self) -> None:
        env = {**self.env(), "ZERNIO_API_KEY": KEY}  # only in this shell, not in the file the cron job reads
        result = subprocess.run([sys.executable, "-B", str(CONNECT)], env=env, capture_output=True,
                                text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(self.zernio.calls("POST", "/api/auth/cli/initiate")), 1)
        self.assertEqual(self.env_file.read_text(), ENV_LINES + f"ZERNIO_API_KEY={KEY}\n")

    def test_rejected_saved_key_gets_a_new_sign_in(self) -> None:
        self.env_file.write_text(ENV_LINES + "export ZERNIO_API_KEY=sk_revoked_000000000000\n")
        result = self.run_connect()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Zernio rejected the saved key", result.stdout)
        self.assertEqual(self.env_file.read_text(), ENV_LINES + f"ZERNIO_API_KEY={KEY}\n")

    def test_denied_or_expired_sign_in_changes_nothing(self) -> None:
        for polls, said in (([(200, {"status": "denied"})], "denied"),
                            ([(410, {"error": "Authorization session expired"})], "expired")):
            with self.subTest(said):
                fake = self.use_zernio()
                fake.login_polls = polls
                result = self.run_connect()
                self.assertEqual(result.returncode, 1)
                self.assertIn(said, result.stdout)
                self.assertEqual(self.env_file.read_text(), ENV_LINES)
                self.assertFalse((self.data / "accounts-status.json").exists())


class PastePage(ConnectTest):
    def test_paste_page_end_to_end(self) -> None:
        proc = subprocess.Popen([sys.executable, "-B", str(CONNECT), "--paste"], env=self.env(),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        assert proc.stdout is not None
        address = re.search(r"http://127\.0\.0\.1:(\d+)(/\S+)", proc.stdout.readline())
        self.assertIsNotNone(address)
        port, path = int(address.group(1)), address.group(2)
        origin = f"http://127.0.0.1:{port}"

        def call(method: str, where: str, form: dict | None = None, origin_header: str | None = origin,
                 host: str | None = None) -> tuple[int, str, dict]:
            headers = {}
            if form is not None:
                headers["Content-Type"] = "application/x-www-form-urlencoded"
            if origin_header and method == "POST":
                headers["Origin"] = origin_header
            if host:
                headers["Host"] = host
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            conn.request(method, where, body=None if form is None else urllib.parse.urlencode(form), headers=headers)
            resp = conn.getresponse()
            answer = (resp.status, resp.read().decode("utf-8"), {k.lower(): v for k, v in resp.getheaders()})
            conn.close()
            return answer

        status, body, headers = call("GET", path)
        self.assertEqual(status, 200)
        self.assertIn('<form method="post"', body)
        self.assertIn('type="password"', body)
        self.assertEqual(headers["cache-control"], "no-store")
        self.assertIn("default-src 'none'", headers["content-security-policy"])
        self.assertEqual(headers["x-frame-options"], "DENY")
        self.assertEqual(call("GET", path, host=f"rebind.example:{port}")[0], 400)  # DNS rebinding
        self.assertEqual(call("GET", "/not-the-printed-address")[0], 404)
        self.assertEqual(call("POST", path, {"key": KEY}, origin_header="https://evil.example")[0], 403)
        status, body, _ = call("POST", path, {"key": "sk_bad key\nEVIL=1"})
        self.assertEqual(status, 400)
        status, body, _ = call("POST", path, {"key": "sk_" + "ab" * 32})
        self.assertEqual(status, 400)
        self.assertIn("Zernio rejected that key", body)
        self.assertEqual(self.env_file.read_text(), ENV_LINES)  # nothing saved yet
        status, body, _ = call("POST", path, {"key": KEY})
        self.assertEqual(status, 200)
        self.assertIn("Zernio accepted the key", body)
        self.assertNotIn(KEY, body)
        out, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 0, out + err)
        self.assertIn(ACCOUNTS_LINE, out)
        self.assertNotIn(KEY, out + err)
        self.assertEqual(self.env_file.read_text(), ENV_LINES + f"ZERNIO_API_KEY={KEY}\n")
        self.assertEqual(mode(self.env_file), 0o600)
        self.assertTrue(self.status()["zernioConnected"])


class EnvFileWriter(ConnectTest):
    def test_refuses_a_key_that_could_break_the_file(self) -> None:
        target = self.tmp / "writer.env"
        target.write_text("A=1\n")
        for bad in ("sk_abc\nEVIL=1", 'sk_abc" X=1', "short"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                connect.write_env_key(target, bad)
        self.assertEqual(target.read_text(), "A=1\n")

    def test_replaces_one_line_keeps_the_rest_and_follows_a_symlink(self) -> None:
        real = self.tmp / "real.env"
        real.write_text("A=1\nZERNIO_API_KEY=old\nB=2\nexport ZERNIO_API_KEY=older\n")
        real.chmod(0o640)
        link = self.tmp / "link.env"
        link.symlink_to(real)
        connect.write_env_key(link, KEY)
        self.assertTrue(link.is_symlink())
        self.assertEqual(real.read_text(), f"A=1\nZERNIO_API_KEY={KEY}\nB=2\n")
        self.assertEqual(mode(real), 0o600)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir() if p.name.startswith(".env.")), [])


if __name__ == "__main__":
    unittest.main()
