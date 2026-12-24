"""The real share, not the fake: the rclone server the Windows installer sets up, started here with the
same flags, on 127.0.0.1 and a free port. Proves what the fake only imitates: the listing's shape, that growth shows
up, ranged reads, case-insensitive filters, that nothing can be written, changed, deleted or escaped, and that the
puller works against it end to end.

Needs the pinned rclone for this machine (official release v1.76.1, linux-amd64 zip, SHA-256
76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31 from downloads.rclone.org/v1.76.1/SHA256SUMS). Set
SHORTS_RCLONE to its path; without it the real-share tests are skipped (the installer checks still run).
"""

from __future__ import annotations

import http.client
import os
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
from datetime import timedelta
from pathlib import Path

from recording_fixtures import KEY, NAME, T0, video_bytes
from stream_fixtures import make_config, state

import recordings

RCLONE = os.environ.get("SHORTS_RCLONE", "")
INSTALLER = Path(recordings.__file__).resolve().parent / "windows" / "install-recording-share.ps1"
# The flags after `serve webdav <folder> --addr <ip>:<port>` that the installer's launcher passes (paths differ per OS).
SHARED_FLAGS = ["--read-only", "--dir-cache-time 5s", "--ignore-case", '--include "/*.mp4"', '--include "/*.mkv"',
                "--server-read-timeout 12h", "--server-write-timeout 12h"]
PROPFIND = b'<?xml version="1.0"?><d:propfind xmlns:d="DAV:"><d:prop><d:getcontentlength/></d:prop></d:propfind>'


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class InstallerTest(unittest.TestCase):
    """No rclone needed: the installer must pass the flags these tests run the real server with."""

    def test_the_installer_launcher_uses_the_flags_the_real_share_tests_run_with(self):
        text = INSTALLER.read_text(encoding="utf-8")
        for flag in SHARED_FLAGS:
            self.assertIn(flag, text)
        self.assertIn("serve webdav", text)

    def test_the_installer_pins_the_release_and_checks_the_checksum_before_installing(self):
        text = INSTALLER.read_text(encoding="utf-8")
        self.assertIn("v1.76.1", text)
        self.assertIn("dd427474e0cdb8bf1461c742340c893f153ec7bede92e5c1c80659248ec1dfa8", text)
        self.assertLess(text.index("Get-FileHash"), text.index("Copy-Item -LiteralPath $exe.FullName"), "checked before anything is installed")
        self.assertIn("if ($actual -ne $RcloneSha256) { throw", text)
        self.assertIn("does not match its published checksum", text)

    def test_the_installer_shares_only_videos_streams_resolved_in_his_own_session(self):
        text = INSTALLER.read_text(encoding="utf-8")
        self.assertIn("[Environment]::GetFolderPath('MyVideos')", text)
        self.assertIn("Join-Path $VideosFolder 'Streams'", text, "the dedicated subfolder, never all of Videos")
        self.assertNotIn("PASTE-", text, "nothing for the user to edit")
        self.assertIn("icacls $Folder /grant", text)
        self.assertNotIn("icacls $VideosFolder", text)

    def test_a_named_folder_moves_the_share_and_the_old_folder_stops_being_shared_before_anything_new_is_set_up(self):
        """-RecordingsFolder names the folder; a reinstall on another folder retires the old one first."""
        text = INSTALLER.read_text(encoding="utf-8")
        self.assertIn("[string]$RecordingsFolder", text)
        self.assertIn("Join-Path $VideosFolder 'Streams'", text, "no folder named: the Videos\\Streams default stays")
        retire = text[text.index("# ---- 2b."):text.index("# ---- 3.")]
        for needle in ("folder.txt", "-ne $Folder", "Unregister-ScheduledTask", "Remove-NetFirewallRule", "serve-recordings.ps1",
                       "icacls $OldFolder /remove $SidLocalService", "$LASTEXITCODE -ne 0", "STILL TO DO BY HAND"):
            self.assertIn(needle, retire + text[text.index("# ---- 9."):])
        self.assertLess(text.index("# ---- 2b."), text.index("Invoke-WebRequest"), "retired before any download can fail")
        self.assertLess(text.index("# ---- 2b."), text.index("Set-Content -LiteralPath (Join-Path $InstallDir 'folder.txt')"),
                        "the old folder is read from folder.txt before the new one is written over it")

    def test_a_folder_path_with_spaces_and_an_ampersand_travels_through_the_launcher_and_icacls_unbroken(self):
        text = INSTALLER.read_text(encoding="utf-8")
        launcher = text[text.index("$launcher = @'"):text.index("\n'@")]
        self.assertIn("'serve webdav \"' + $folder + '\" --addr '", launcher, "the folder is one quoted rclone argument")
        self.assertIn("$folder = '__FOLDER__'", launcher, "single-quoted: & and $ stay literal")
        self.assertIn('.Replace(\'__FOLDER__\', $Folder.Replace("\'", "\'\'"))', text)
        self.assertGreater(text.index(".Replace('__FOLDER__'"), text.index(".Replace('__DIR__'"), "the folder is substituted last")
        self.assertIn("icacls $Folder /grant", text)
        self.assertNotIn("Invoke-Expression", text)
        self.assertNotIn("cmd /c", text)

    def test_the_paste_line_in_the_setup_steps_names_the_real_folder_in_quotes(self):
        steps = (INSTALLER.parent / "SETUP-STEPS.md").read_text(encoding="utf-8")
        line = ('powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\\Downloads\\install-recording-share.ps1" '
                '-RecordingsFolder "D:\\Recordings\\Streams" -PcAddress 100.64.0.5 -AllowedAddress 100.64.0.9')
        self.assertIn(line, steps)
        self.assertIn('-File "$env:USERPROFILE\\Downloads\\uninstall-recording-share.ps1"', steps)

    def test_the_installer_limits_who_can_reach_what(self):
        text = INSTALLER.read_text(encoding="utf-8")
        self.assertIn("[string]$AllowedAddress", text, "the clip machine's address is asked for, never built in")
        self.assertIn("-RemoteAddress $AllowedAddress", text)
        self.assertIn("-LocalAddress $PcAddress", text)
        self.assertEqual(text.count(r"^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])(\.\d{1,3}){2}$"), 2, "both addresses must be Tailscale ones")
        self.assertIn("NT AUTHORITY\\LOCAL SERVICE", text)
        self.assertIn("-RunLevel Limited", text)
        self.assertIn("--addr ' + $ip + ':' + $port", text, "bound to the Tailscale address, not every address")
        for forbidden in ("--user", "--pass", "htpasswd", "--rc", "0.0.0.0", "serve sftp", "serve ftp", "RunLevel Highest", "-RunLevel Highest"):
            self.assertNotIn(forbidden, text)
        self.assertNotIn("Set-NetFirewallProfile", text, "the firewall is not switched off or loosened")

    def test_the_installer_refuses_a_firewall_that_is_off_or_lets_inbound_in_before_it_changes_anything(self):
        text = INSTALLER.read_text(encoding="utf-8")
        for needle in ("Get-NetFirewallProfile", "$fwProfile.Enabled", "$fwProfile.DefaultInboundAction", "-eq 'Allow'", "Nothing was installed"):
            self.assertIn(needle, text)
        self.assertLess(text.index("Get-NetFirewallProfile"), text.index("Invoke-WebRequest"), "checked before anything is downloaded or changed")

    def test_the_installer_can_be_pasted_again_and_the_launcher_survives_a_failed_start(self):
        text = INSTALLER.read_text(encoding="utf-8")
        copy = text.index("Copy-Item -LiteralPath $exe.FullName")
        step4 = text[text.index("# ---- 4."):copy]   # the move block (2b) only runs when the folder changes, so step 4 must stop it itself
        for needle in ("Stop-ScheduledTask -TaskName $TaskName", "serve-recordings.ps1*", "Stop-Process"):
            self.assertIn(needle, step4, f"{needle} must run before the running rclone.exe is overwritten")
        launcher = text[text.index("$launcher = @'"):text.index("\n'@")]
        self.assertIn("$p = $null", launcher, "a failed start must not reuse the last process")
        self.assertLess(launcher.index("$p = $null"), launcher.index("Start-Process"))
        self.assertIn("-ErrorAction Stop", launcher)
        self.assertIn("if ($p) {", launcher, "no endless wait on a process that never started")

    def test_the_installer_checks_the_port_listens_only_on_the_tailscale_address_and_points_to_the_uninstaller(self):
        text = INSTALLER.read_text(encoding="utf-8")
        listen = text[text.index("# ---- 9."):]
        self.assertNotIn("-LocalAddress", listen, "the check must see every address the port listens on")
        self.assertIn("$addresses[0] -ne $PcAddress", listen)
        self.assertIn("uninstall-recording-share.ps1", listen)

    def test_the_uninstaller_stops_a_stray_launcher_and_checks_the_permission_removal(self):
        text = (INSTALLER.parent / "uninstall-recording-share.ps1").read_text(encoding="utf-8")
        self.assertIn("serve-recordings.ps1*", text, "a launcher left running would start the share again")
        self.assertLess(text.index("serve-recordings.ps1*"), text.index("Stop-Process -Force"), "the launcher goes before the share it would restart")
        removal = text[text.index("icacls $folder /remove"):]
        self.assertIn("$LASTEXITCODE -eq 0", removal, "icacls's own exit code decides what is reported")
        self.assertLess(removal.index("$LASTEXITCODE -eq 0"), removal.index("Read access removed"), "only reported removed when icacls says so")
        self.assertIn("NOT FULLY REMOVED", text)


@unittest.skipUnless(RCLONE and Path(RCLONE).is_file(), "SHORTS_RCLONE (the pinned rclone) is not set")
class RealShareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-rclone-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.folder = self.tmp / "obs"
        self.folder.mkdir()
        self.data = video_bytes()
        (self.folder / NAME).write_bytes(self.data)
        (self.folder / "notes.txt").write_text("private notes", encoding="utf-8")
        (self.folder / "UPPER.MP4").write_bytes(b"u" * 3000)
        (self.folder / "sub").mkdir()
        (self.folder / "sub" / "nested.mp4").write_bytes(b"n" * 3000)
        self.port = free_port()
        args = [RCLONE, "serve", "webdav", str(self.folder), "--addr", f"127.0.0.1:{self.port}", *" ".join(SHARED_FLAGS).replace('"', "").split(),
                "--config", str(self.tmp / "rclone.conf"), "--cache-dir", str(self.tmp / "cache"), "--log-level", "NOTICE"]
        self.proc = subprocess.Popen(args, env={"HOME": str(self.tmp), "PATH": "/usr/bin:/bin"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(self.stop)  # only the process this test started
        for _ in range(100):
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                    break
            time.sleep(0.1)
        self.cfg, self.config_path = make_config(self.tmp, recordings={
            "baseUrl": f"http://127.0.0.1:{self.port}/", "notBefore": "2020-01-01T00:00:00Z", "minBytes": 1000})
        self.s = recordings.settings(self.cfg)

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)

    def request(self, method: str, path: str, body: bytes | None = None, headers: dict | None = None) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def test_the_listing_shows_only_the_recordings_with_their_real_sizes(self):
        names = {r.name: r.size for r in recordings.list_remote(self.s)}
        self.assertEqual(names, {NAME: len(self.data), "UPPER.MP4": 3000}, "notes.txt is not even listed; the capital .MP4 is")
        self.assertEqual(self.request("GET", "/notes.txt")[0], 404, "nor readable by name")

    def test_a_recording_in_a_subfolder_is_not_served_only_the_top_level_is(self):
        self.assertEqual(self.request("GET", "/sub/nested.mp4")[0], 404, "the filter is anchored: --include /*.mp4 matches the top level only")
        self.assertEqual(self.request("GET", "/" + NAME.replace(" ", "%20"), headers={"Range": "bytes=0-9"})[0], 206)

    def test_a_growing_file_shows_its_new_size_within_the_cache_time(self):
        with open(self.folder / NAME, "ab") as handle:
            handle.write(b"x" * 5000)
        time.sleep(6)  # --dir-cache-time 5s
        self.assertEqual({r.name: r.size for r in recordings.list_remote(self.s)}[NAME], len(self.data) + 5000)

    def test_nothing_can_be_written_changed_deleted_or_escaped(self):
        before = (self.folder / NAME).read_bytes()
        for method, path in (("PUT", "/evil.mp4"), ("DELETE", f"/{NAME.replace(' ', '%20')}"), ("MKCOL", "/new"),
                             ("MOVE", f"/{NAME.replace(' ', '%20')}"), ("PROPPATCH", "/UPPER.MP4"), ("POST", "/x")):
            status, _ = self.request(method, path, b"data", {"Destination": "http://x/other.mp4"})
            self.assertGreaterEqual(status, 400, f"{method} was accepted")
        self.assertEqual((self.folder / NAME).read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), sorted([NAME, "notes.txt", "UPPER.MP4", "sub"]))
        status, _ = self.request("GET", "/../../etc/passwd")
        self.assertGreaterEqual(status, 400)

    def test_ranged_reads_give_exactly_the_asked_bytes(self):
        status, body = self.request("GET", "/" + NAME.replace(" ", "%20"), headers={"Range": "bytes=100-199"})
        self.assertEqual((status, body), (206, self.data[100:200]))

    def test_the_puller_copies_and_verifies_a_recording_from_the_real_share(self):
        self.observe_ready()
        self.assertEqual(recordings.pull(self.cfg, KEY, at=T0 + timedelta(hours=1)), recordings.OUTCOME_PULLED)
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), self.data)
        self.assertEqual(self.entry()["sha256"], recordings.sha256_file(self.s.local_dir / NAME))

    def observe_ready(self):
        for at in (T0, T0 + timedelta(minutes=16)):
            with recordings.update(self.cfg) as ledger:
                recordings.observe(ledger, recordings.select(recordings.list_remote(self.s), self.s), at)

    def entry(self) -> dict:
        return recordings.read_ledger(self.cfg)["files"][KEY]


if __name__ == "__main__":
    unittest.main()
