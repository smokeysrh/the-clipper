"""Tests for scripts/export_public_draft.py (the reviewed-manifest export and its leak-gate step).

Private terms here are made up and reach the gate through the loader, as in a release run.
Run: python3 -m unittest discover -s scripts -p "test_*.py"
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import shutil
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import Dict, Optional
from unittest import mock

import export_public_draft as export
import leak_gate

TERMS = "# made-up private terms\n\\bzorblax\\b\nacme[- ]?corp\n"
HOME = "/ho" + "me/"


def png_with_text(key: bytes, value: bytes) -> bytes:
    """A 1x1 PNG whose tEXt chunk holds `value`: text the gate cannot see inside a binary file."""
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"tEXt", key + b"\0" + value)
            + chunk(b"IDAT", zlib.compress(b"\0\0\0\0\0")) + chunk(b"IEND", b""))


class ExportTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="export-test-")
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.source = self.base / "source"
        self.draft = self.base / "draft"
        self.terms = self.base / "terms.txt"
        self.terms.write_text(TERMS, encoding="utf-8")
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(leak_gate.PRIVATE_TERMS_ENV, None)

    def make_source(self, files: Dict[str, str], manifest: Optional[list] = None,
                    binaries: Optional[Dict[str, bytes]] = None, listed_binaries: Optional[str] = None) -> None:
        for directory in export.SCANNED_DIRS:
            (self.source / directory).mkdir(parents=True, exist_ok=True)
        for relative, content in files.items():
            target = self.source / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        for relative, data in (binaries or {}).items():
            target = self.source / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if listed_binaries is None:
            listed_binaries = "".join(f"{hashlib.sha256(data).hexdigest()}  {relative}\n"
                                      for relative, data in sorted((binaries or {}).items()))
        (self.source / export.BINARIES).write_text("# reviewed binaries\n\n" + listed_binaries, encoding="utf-8")
        default = [*sorted(files), *sorted(binaries or {}), export.BINARIES, export.MANIFEST]
        listed = default if manifest is None else manifest
        (self.source / export.MANIFEST).write_text("# reviewed\n\n" + "\n".join(listed) + "\n", encoding="utf-8")

    def run_cli(self, *args: str, terms: bool = True):
        out, err = io.StringIO(), io.StringIO()
        extra = ["--private-terms", str(self.terms)] if terms else []
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = export.main(["--source", str(self.source), *extra, *args])
        except Exception as crash:  # a crash must read as a failed assertion, not an error
            return 99, out.getvalue(), f"crash: {crash!r}"
        return code, out.getvalue(), err.getvalue()

    GOOD = {"README.md": "# Tool\n", "src/a.ts": "export const a = 1\n", ".env.example": "KEY=\n"}

    def good_source(self) -> None:
        self.make_source(dict(self.GOOD))

    def exported(self) -> list:
        return sorted(p.relative_to(self.draft).as_posix() for p in self.draft.rglob("*") if p.is_file())

    def test_a_clean_manifest_exports_exactly_the_listed_files(self) -> None:
        self.good_source()
        code, out, err = self.run_cli(str(self.draft))
        self.assertEqual(code, 0, out + err)
        self.assertEqual(self.exported(), sorted([*self.GOOD, export.BINARIES, export.MANIFEST]))
        self.assertIn("leak gate is clean", out)
        self.assertNotIn("warning", err)

    def test_the_leak_gate_runs_on_the_exported_bytes_with_the_private_terms(self) -> None:
        self.good_source()
        (self.source / "README.md").write_text("Zorblax records at 1080p\n", encoding="utf-8")
        code, out, err = self.run_cli(str(self.draft))
        self.assertEqual(code, 1)
        self.assertIn("[private_term]", out)
        self.assertIn("do not publish", err)
        self.assertTrue((self.draft / "README.md").exists(), "the draft stays so a reviewer can read it")

    def test_without_a_private_terms_file_the_export_warns_and_checks_the_generic_rules(self) -> None:
        self.good_source()
        (self.source / "README.md").write_text("Zorblax records at 1080p\n", encoding="utf-8")
        code, out, err = self.run_cli(str(self.draft), terms=False)
        self.assertEqual(code, 0, out + err)
        self.assertIn("warning: no private-terms file", err)
        shutil.rmtree(self.draft)
        os.environ[leak_gate.PRIVATE_TERMS_ENV] = str(self.terms)
        self.assertEqual(self.run_cli(str(self.draft), terms=False)[0], 1, "the environment variable names the file")

    def test_an_unreadable_private_terms_file_is_refused_before_writing(self) -> None:
        self.good_source()
        self.terms.write_text("# nothing\n", encoding="utf-8")
        self.refused("has no terms")

    def test_every_manifest_entry_is_scanned_whatever_folder_it_is_in(self) -> None:
        planted = f"{HOME}alice/x\n"
        names = ["engine/out/notes.md", "engine/dist/notes.md", "engine/__pycache__/notes.md", "src/node_modules/a.md"]
        self.make_source({**self.GOOD, **{name: planted for name in names}})
        code, out, err = self.run_cli(str(self.draft))
        self.assertEqual(code, 1, out + err)
        for name in names:
            with self.subTest(name=name):
                self.assertIn(f"{name}:1: [home_path]", out)

    def test_utf16_text_in_the_export_is_read(self) -> None:
        self.good_source()
        (self.source / "docs/utf16.txt").write_bytes(("token sk-" + "abcdefghij" * 3 + "\n").encode("utf-16"))
        self.make_source(dict(self.GOOD), [*sorted(self.GOOD), "docs/utf16.txt", export.BINARIES, export.MANIFEST])
        code, out, _ = self.run_cli(str(self.draft))
        self.assertEqual(code, 1)
        self.assertIn("docs/utf16.txt:1: [secret]", out)

    def test_a_byte_order_mark_neither_hides_text_nor_makes_a_binary_file_text(self) -> None:
        planted = f'ROOT = "{HOME}alice/work"'.encode()
        even = b"\xff\xfe" + planted + b" " * (len(planted) % 2)
        # Decodes as UTF-16 noise without an error: text, and the bytes after the mark are scanned as UTF-8 too.
        self.make_source(dict(self.GOOD), binaries={"docs/even.dat": even}, listed_binaries="")
        code, out, err = self.run_cli(str(self.draft))
        self.assertEqual(code, 1, out + err)
        self.assertIn("docs/even.dat:1: [home_path]", out)
        shutil.rmtree(self.draft)
        (self.source / "docs/even.dat").unlink()
        # Does not decode under its mark: binary, so it ships only when listed with its bytes.
        self.make_source(dict(self.GOOD), binaries={"docs/odd.dat": even + b"x"}, listed_binaries="")
        self.refused("not in scripts/public-binaries.txt with these exact bytes: docs/odd.dat")

    def test_a_binary_file_must_be_listed_with_its_exact_bytes(self) -> None:
        shot = png_with_text(b"Comment", (HOME + "alice/workspace/shot.png").encode())
        icon = png_with_text(b"Software", b"icon tool")
        self.make_source(dict(self.GOOD), binaries={"docs/shot.png": shot, "build/icon.png": icon})
        code, out, err = self.run_cli(str(self.draft))
        self.assertEqual(code, 0, out + err)
        shutil.rmtree(self.draft)
        # Not listed: a screenshot with a home path in its text chunk.
        listed = f"{hashlib.sha256(icon).hexdigest()}  build/icon.png\n"
        self.make_source(dict(self.GOOD), binaries={"docs/shot.png": shot, "build/icon.png": icon},
                         listed_binaries=listed)
        self.refused("not in scripts/public-binaries.txt with these exact bytes: docs/shot.png")
        # Listed, but the bytes changed after the review.
        (self.source / "docs/shot.png").unlink()
        self.make_source(dict(self.GOOD), binaries={"build/icon.png": icon + b"\0"}, listed_binaries=listed)
        self.refused("with these exact bytes: build/icon.png")

    def test_a_missing_or_malformed_binary_allowlist_is_refused(self) -> None:
        self.make_source(dict(self.GOOD), listed_binaries="not a hash  build/icon.png\n")
        self.refused("binary allowlist has an invalid or duplicate line")
        self.good_source()
        (self.source / export.BINARIES).unlink()
        self.refused("missing or not regular")
        # Not listed and not there at all: the allowlist itself is required.
        self.make_source(dict(self.GOOD), [*sorted(self.GOOD), export.MANIFEST])
        (self.source / export.BINARIES).unlink()
        self.refused("the binary allowlist is missing or is a symlink")

    def test_the_binary_allowlist_can_be_rewritten_from_the_manifest(self) -> None:
        icon = png_with_text(b"Software", b"icon tool")
        self.make_source(dict(self.GOOD), binaries={"build/icon.png": icon}, listed_binaries="")
        code, out, _ = self.run_cli("--write-binaries")
        self.assertEqual(code, 0, out)
        self.assertEqual(export.read_binaries(self.source), {"build/icon.png": hashlib.sha256(icon).hexdigest()})
        self.assertEqual(self.run_cli(str(self.draft))[0], 0)

    def refused(self, expected: str, destination: Optional[Path] = None):
        code, _, err = self.run_cli(str(destination or self.draft))
        self.assertEqual(code, 2, err)
        self.assertIn(expected, err)
        self.assertFalse(self.draft.exists() and any(self.draft.iterdir()), "nothing is written when refused")

    def test_an_unreviewed_file_is_refused(self) -> None:
        self.good_source()
        (self.source / "src/new.ts").write_text("x\n", encoding="utf-8")
        self.refused("unreviewed file")

    def test_an_unreviewed_root_file_is_refused(self) -> None:
        self.good_source()
        (self.source / "NOTES.md").write_text("x\n", encoding="utf-8")
        self.refused("source root contains an unreviewed file")

    def test_a_symlink_in_a_scanned_directory_is_refused(self) -> None:
        self.good_source()
        os.symlink(self.source / "README.md", self.source / "src/link.ts")
        self.refused("scanned source directory contains a symlink")

    def test_a_listed_symlink_is_refused_as_a_listed_path(self) -> None:
        self.good_source()
        os.symlink(self.source / "README.md", self.source / "src/link.ts")
        (self.source / export.MANIFEST).write_text("README.md\nsrc/link.ts\n" + export.MANIFEST + "\n", encoding="utf-8")
        self.refused("reviewed source path contains a symlink")

    def test_generated_directories_and_files_are_ignored(self) -> None:
        self.good_source()
        (self.source / "engine/.venv").mkdir(parents=True)
        (self.source / "engine/.venv/x.py").write_text("x\n", encoding="utf-8")
        (self.source / "src/a.pyc").write_bytes(b"x")
        # Running the documented engine tests from the root leaves a pytest cache there.
        (self.source / ".pytest_cache").mkdir()
        (self.source / ".pytest_cache/README.md").write_text("x\n", encoding="utf-8")
        code, out, _ = self.run_cli(str(self.draft))
        self.assertEqual(code, 0, out)
        self.assertFalse((self.draft / ".pytest_cache").exists())

    def test_a_missing_listed_file_is_refused(self) -> None:
        self.good_source()
        (self.source / "src/a.ts").unlink()
        self.refused("missing or not regular")

    def test_blocked_file_types_in_the_manifest_are_refused(self) -> None:
        for name in (".env", "keys/server.pem", "src/data.sqlite", "run.log", ".npmrc", ".env.local"):
            with self.subTest(name=name):
                self.make_source({"README.md": "x\n"}, ["README.md", name, export.MANIFEST])
                self.refused("blocked file type")

    def test_a_duplicate_or_traversing_manifest_entry_is_refused(self) -> None:
        self.make_source({"README.md": "x\n"}, ["README.md", "README.md", export.MANIFEST])
        self.refused("duplicate entry")
        self.make_source({"README.md": "x\n"}, ["../outside.md", export.MANIFEST])
        self.refused("invalid entry")

    def test_the_destination_must_be_new_and_outside_the_source(self) -> None:
        self.good_source()
        self.draft.mkdir()
        (self.draft / "keep.txt").write_text("x\n", encoding="utf-8")
        code, _, err = self.run_cli(str(self.draft))
        self.assertEqual((code, "new destination" in err), (2, True))
        self.assertTrue((self.draft / "keep.txt").exists())
        shutil.rmtree(self.draft)
        self.refused("outside the source checkout", self.source / "draft")
        self.refused("parent folder must already exist", self.base / "nope" / "draft")

    def test_the_manifest_can_be_rewritten_from_git(self) -> None:
        from test_leak_gate import run_git

        self.good_source()
        run_git(self.source, "init", "-q")
        (self.source / export.MANIFEST).write_text("stale\n", encoding="utf-8")
        run_git(self.source, "add", "README.md", "src/a.ts", ".env.example", export.BINARIES, export.MANIFEST)
        code, out, _ = self.run_cli("--write-manifest")
        self.assertEqual(code, 0, out)
        lines = [ln for ln in (self.source / export.MANIFEST).read_text(encoding="utf-8").splitlines()
                 if ln and not ln.startswith("#")]
        self.assertEqual(lines, sorted([".env.example", "README.md", "src/a.ts", export.BINARIES, export.MANIFEST]))
        self.assertEqual(export.read_manifest(self.source), lines)

    def test_this_checkouts_manifest_and_binary_allowlist_are_valid_and_complete(self) -> None:
        repo = Path(__file__).resolve().parent.parent
        entries = export.read_manifest(repo)
        export.check_listed_files(repo, entries)
        export.check_unreviewed_files(repo, set(entries))
        export.check_binaries(repo, entries)
        self.assertIn("scripts/leak_gate.py", entries)
        self.assertIn(export.BINARIES, entries)
        self.assertEqual(set(export.read_binaries(repo)), set(export.binary_digests(repo, entries)),
                         "no stale line in the binary allowlist")


if __name__ == "__main__":
    unittest.main()
