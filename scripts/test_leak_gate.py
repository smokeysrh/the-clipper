"""Tests for scripts/leak_gate.py.

Every planted string is built from pieces: this file is itself scanned by the gate and must stay clean
(`test_the_gate_and_its_tests_scan_clean`). Private terms here are made up (`Zorblax`, `acme-corp`) and reach the
gate through the same loader a release run uses.
Run: python3 -m unittest discover -s scripts -p "test_*.py"
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Optional, Tuple
from unittest import mock

import leak_gate as gate

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent

UP = "Bridge" + "Clip"
UP_OWNER = "Bridge" + "Mind"
HANDLE = gate.HANDLE
SLUG = "test-name"
CREDIT = f"Based on {UP} by {UP_OWNER} (MIT)"
NOT_AFFILIATED = f"Not affiliated with or endorsed by {UP_OWNER}."
GRIND = "Grind" + "Squad"
HOME = "/ho" + "me/"

# Made-up private terms, in the file format a release run passes with --private-terms.
TERMS = "# made-up private terms\n\n\\bzorblax\\b\nacme[- ]?corp\n\\bq7\\d\\b\n# \\bfrobnitz\\b is commented out\n"
PRIVATE_LINE = "Zorblax records at 1080p"

# One planted line per generic category: (path, content).
PLANTED: Dict[str, Tuple[str, str]] = {
    "upstream_name": ("docs/guide.md", f"This is a fork of {UP}."),
    "competitor_mark": ("src/Card.tsx", "const rival = 'Opus" + "Clip'"),
    "owner": ("docs/guide.md", f"owned by {HANDLE}"),
    "grind_squad": ("docs/guide.md", f"A {GRIND} project"),
    "home_path": ("engine/paths.py", f'ROOT = "{HOME}alice/work"'),
    "network_address": ("engine/net.py", 'HOST = "100.97' + '.12.34"'),
    "channel_id": ("engine/ids.py", 'CHANNEL = "UC' + 'a1B2c3D4e5F6g7H8i9J0kL"'),
    "card_id": ("docs/guide.md", "fixed in #9" + "003 and task-" + "9001"),
    "secret": ("engine/keys.py", 'KEY = "sk-' + 'abcdefghij' * 3 + '"'),
    "personal_email": ("docs/guide.md", "mail me@" + "gmail.com"),
    "sound_file": ("assets/sfx/boom.wav", "RIFF"),
    "credential_file": (".env", "TOKEN=1"),
    "brand_look": ("engine/config.py", "# Night" + " Plate look"),
}


def write_tree(root: Path, files: Dict[str, str]) -> None:
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def categories(findings) -> set:
    return {f.category for f in findings}


def line_categories(text: str, rules: gate.Compiled = gate.GENERIC, path: str = "docs/notes.md") -> set:
    return categories(gate.scan_text(path, text, 1, "content", rules))


class TempTree(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="leak-gate-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def scan(self, files: Dict[str, str], **kwargs):
        write_tree(self.root, files)
        return gate.scan_tree(self.root, **kwargs)

    def terms_file(self, text: str = TERMS) -> Path:
        path = self.root.parent / f"{self.root.name}-terms.txt"
        path.write_text(text, encoding="utf-8")
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        return path

    def private_rules(self) -> gate.Compiled:
        return gate.GENERIC + gate.compile_rules(gate.load_private_terms(self.terms_file()))

    def main(self, *args: str) -> Tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = gate.main(list(args))
        return code, out.getvalue(), err.getvalue()


class PlantedFixtures(TempTree):
    def test_every_category_has_a_planted_fixture(self) -> None:
        self.assertEqual(set(PLANTED), set(gate.CATEGORIES))

    def test_each_category_fails_on_its_planted_fixture(self) -> None:
        for category, (path, content) in PLANTED.items():
            with self.subTest(category=category):
                with tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
                    write_tree(Path(one), {path: content})
                    self.assertIn(category, categories(gate.scan_tree(Path(one))))

    def test_a_clean_tree_passes(self) -> None:
        findings = self.scan({
            "README.md": "# Tool\nClips long videos.\n",
            "engine/a.py": "def clip(a, b):\n    return a + b\n",
            ".env.example": "KEY=\n",
        })
        self.assertEqual(findings, [])

    def test_a_planted_fixture_fails_through_the_command_line(self) -> None:
        write_tree(self.root, {"docs/guide.md": PLANTED["owner"][1]})
        self.assertEqual(self.main("--root", str(self.root))[0], 1)
        (self.root / "docs/guide.md").write_text("fine\n", encoding="utf-8")
        self.assertEqual(self.main("--root", str(self.root))[0], 0)
        self.assertEqual(self.main("--root", str(self.root / "missing"))[0], 2)


class PrivateTerms(TempTree):
    """Private terms live in a file outside the repository and reach the gate through the loader."""

    def test_the_rules_in_this_repository_do_not_know_the_private_terms(self) -> None:
        self.assertEqual(line_categories(PRIVATE_LINE), set())
        self.assertEqual(line_categories(PRIVATE_LINE, self.private_rules()), {gate.PRIVATE_CATEGORY})

    def test_terms_match_case_insensitively_in_any_form(self) -> None:
        rules = self.private_rules()
        for text in (
            "ask zorblax to merge", "ZORB" + "LAX: done", "# Zorblax's list",          # a persona, any case
            "run it under Acme-Corp cron", "AcmeCorp board",                            # internal tools
            "see Q7" + "1 notes", "the q7" + "2 outreach CLI",                          # a project id format
            "mail zorblax@example-startup.io",                                          # a name in a work address
        ):
            with self.subTest(text=text):
                self.assertEqual(line_categories(text, rules), {gate.PRIVATE_CATEGORY})
        self.assertEqual(line_categories("q712 and q7 are not ids; zorblaxes is another word", rules), set())

    def test_comments_and_blank_lines_are_not_terms(self) -> None:
        loaded = gate.load_private_terms(self.terms_file())
        self.assertEqual([rule.pattern for rule in loaded], [r"\bzorblax\b", "acme[- ]?corp", r"\bq7\d\b"])
        self.assertTrue(all(rule.category == gate.PRIVATE_CATEGORY for rule in loaded))
        self.assertEqual(line_categories("frobnitz", self.private_rules()), set())

    def test_a_missing_empty_or_broken_file_is_refused(self) -> None:
        for text, expected in (("# only a comment\n\n", "has no terms"), ("zorblax\n(unclosed\n", ":2: not a valid regex")):
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(gate.TermsError, expected):
                    gate.load_private_terms(self.terms_file(text))
        with self.assertRaisesRegex(gate.TermsError, "cannot read"):
            gate.load_private_terms(self.root / "missing.txt")
        code, _, err = self.main("--root", str(self.root), "--private-terms", str(self.root / "missing.txt"))
        self.assertEqual((code, "cannot read" in err), (2, True))

    def test_the_command_line_argument_or_the_environment_names_the_file(self) -> None:
        write_tree(self.root, {"docs/guide.md": PRIVATE_LINE + "\n"})
        terms = self.terms_file()
        code, out, err = self.main("--root", str(self.root), "--private-terms", str(terms))
        self.assertEqual(code, 1)
        self.assertIn("[private_term] Zorblax records", out)
        self.assertNotIn("warning", err)
        with mock.patch.dict(os.environ, {gate.PRIVATE_TERMS_ENV: str(terms)}):
            self.assertEqual(self.main("--root", str(self.root))[0], 1)
            self.assertEqual(gate.private_terms_path(None), terms)
            self.assertEqual(gate.private_terms_path(Path("other.txt")), Path("other.txt"), "the argument wins")

    def test_without_a_file_the_gate_warns_and_checks_the_generic_rules(self) -> None:
        write_tree(self.root, {"docs/guide.md": PRIVATE_LINE + "\n"})
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(gate.PRIVATE_TERMS_ENV, None)
            code, _, err = self.main("--root", str(self.root))
        self.assertEqual(code, 0)
        self.assertIn("warning: no private-terms file", err)
        self.assertIsNone(gate.private_terms_path(None, {}))

    def test_history_messages_and_patches_use_the_terms(self) -> None:
        run_git(self.root, "init", "-q")
        for files, message in (({"a.md": "one\n"}, "Zorblax: tidy"), ({"b.md": "ask acme-corp\n"}, "Add b")):
            write_tree(self.root, files)
            run_git(self.root, "add", "-A")
            run_git(self.root, "-c", "commit.gpgsign=false", "commit", "-q", "-m", message,
                    identity=gate.DEFAULT_IDENTITY)
        self.assertEqual(gate.scan_history(self.root, "HEAD", None, [gate.DEFAULT_IDENTITY], True), [])
        found = gate.scan_history(self.root, "HEAD", None, [gate.DEFAULT_IDENTITY], True, self.private_rules())
        self.assertEqual(categories(found), {gate.PRIVATE_CATEGORY})
        self.assertIn("b.md", [f.path.split(" ")[-1] for f in found], "an added line")
        self.assertTrue(any(f.path.startswith("commit ") and " " not in f.path[7:] for f in found), "a message")


class Probes(TempTree):
    def test_home_folders_without_a_trailing_slash_and_the_root_home(self) -> None:
        users, win = "/Us" + "ers/", "C:" + "\\"
        for text in (f'cwd = "{HOME}alice"', f"export HOME={HOME}alice", f"see {HOME}Alice/clips/a.mp4",
                     "/ro" + "ot/.config/app/key.json", "cp key /ro" + "ot/", "HOME=/ro" + "ot", 'cwd = "/ro' + 'ot"',
                     f'cwd = "{users}alice"', f"HOME={users}alice", f"open('{users}Alice')",
                     f"{win}Users\\alice\\clips", f"const p = '{win}\\Users\\\\alice\\\\clips'"):
            with self.subTest(text=text):
                self.assertEqual(line_categories(text), {"home_path"})
        # A generic placeholder account passes with or without the slash; a path merely containing "root" passes.
        for text in (f'HOME="{HOME}user"', f"{HOME}runner/work", "src/ro" + "ot/index.ts", "chroot /srv",
                     "/ro" + "otfs/etc", "https://example.com/ro" + "ot", f'HOME="{users}someone"',
                     f"assert.doesNotMatch(x, /\\{users})", f"assert.ok(!s.includes('{users}private'))"):
            with self.subTest(text=text):
                self.assertEqual(line_categories(text), set())
        self.assertEqual(line_categories(f"{HOME}username"), {"home_path"})

    def test_any_ipv4_literal_except_loopback_this_host_and_documentation_ranges(self) -> None:
        for text in ("ssh deploy@45." + "33.12.77", "server at 192." + "168.1.40:8080", "HOST=10." + "0.0.9",
                     "see 203.0." + "114.1", "see 192.0." + "3.1", "ends a sentence at 8.8." + "4.4."):
            with self.subTest(text=text):
                self.assertEqual(line_categories(text), {"network_address"})
        for text in ("ssh deploy@203.0." + "113.77", "192.0." + "2.5", "198.51." + "100.7", "127.0." + "0.1",
                     "127.1." + "2.3", "bind 0.0." + "0.0", "v1.2." + "3.4", "1.2.3." + "4.5", "256.1." + "1.1"):
            with self.subTest(text=text):
                self.assertEqual(line_categories(text), set())

    def test_ticket_ids_in_any_case(self) -> None:
        for text in ("Task-" + "9001 follow-up", "Card " + "9002 fix", "fixed in #9" + "003", "see card #4" + "56"):
            with self.subTest(text=text):
                self.assertEqual(line_categories(text), {"card_id"})
        for text in ("color: #FF" + "0000", "&#1" + "60;", "card 1080p"):
            with self.subTest(text=text):
                self.assertEqual(line_categories(text), set())

    def test_project_ids_personas_internal_tools_and_names_in_addresses_are_private_terms(self) -> None:
        # Covered with the made-up terms in PrivateTerms.test_terms_match_case_insensitively_in_any_form.
        rules = self.private_rules()
        self.assertEqual(line_categories("see Q7" + "1 notes", rules), {gate.PRIVATE_CATEGORY})
        self.assertEqual(line_categories("see Q7" + "1 notes"), set())

    def test_credentials_in_urls_bot_tokens_and_webhooks(self) -> None:
        for text in (
            "mongodb+srv://app:" + "hunter2pass@cluster0.ab1cd.mongodb.net/prod",
            "https://deploy:" + "s3cret@git.example.org/repo.git",
            "TOKEN=" + "7123456789:" + "AAH" + "x" * 32,
            "https://discord.com/api/web" + "hooks/123456789012345678/" + "A" * 60,
            "https://hooks.sl" + "ack.com/services/T000/B000/XXXX",
        ):
            with self.subTest(text=text[:30]):
                self.assertEqual(line_categories(text), {"secret"})

    def test_a_bare_hex_value_is_not_a_known_key_shape(self) -> None:
        # Known limit: the gate matches key SHAPES. A plain 36-character hex value assigned to a variable has
        # none, so a person still reads configuration values before a release (docs/RELEASING.md).
        self.assertEqual(line_categories("OPENAI_KEY='" + "a1b2c3d4e5f6" * 3 + "'"), set())

    def test_utf16_and_utf32_text_is_decoded_by_its_byte_order_mark(self) -> None:
        line = "token sk-" + "abcdefghij" * 3 + "\n"
        # A mark in front of UTF-8 text: read as UTF-16 it is noise, without a decode error at an even length and with
        # one at an odd length, so the bytes after the mark are read as UTF-8 too.
        planted = f'ROOT = "{HOME}alice/work"'.encode()
        even = planted + b" " * (len(planted) % 2)
        for name, data, expected in (
            ("utf16.txt", line.encode("utf-16"), {"secret"}),
            ("utf16be.txt", b"\xfe\xff" + line.encode("utf-16-be"), {"secret"}),
            ("utf32.txt", line.encode("utf-32"), {"secret"}),
            ("utf8bom.txt", line.encode("utf-8-sig"), {"secret"}),
            # Outside ASCII the decoded view is the one that matches: the UTF-16 bytes of U+2031 read as UTF-8 are "1 ".
            ("utf16-wide.txt", ("fixed in task-" + "9001\u2031\n").encode("utf-16"), {"card_id"}),
            ("spoof-even.dat", b"\xff\xfe" + even, {"home_path"}),
            ("spoof-odd.dat", b"\xff\xfe" + even + b"x", {"home_path"}),
            ("spoof-nul.dat", b"\xff\xfe" + even + b"\0\0binary", {"home_path"}),
            ("spoof-be.dat", b"\xfe\xff" + even, {"home_path"}),
            ("spoof-utf32.dat", b"\xff\xfe\0\0" + even, {"home_path"}),
        ):
            with self.subTest(name=name):
                (self.root / name).write_bytes(data)
                self.assertEqual(categories(gate.scan_file(self.root, name)), expected)

    def test_a_binary_file_is_not_read_as_text(self) -> None:
        # Its content is the export's business: an unlisted binary file is refused there (test_export_public_draft).
        png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + (HOME + "alice/shot.png").encode()
        self.assertEqual(gate.text_views(png), ())
        self.assertTrue(gate.is_binary(png))
        self.assertEqual(gate.text_views(b"\xef\xbb\xbfplain"), ("plain",))
        self.assertFalse(gate.is_binary("plain text\n".encode("utf-16")))
        # A byte-order mark the rest of the file does not decode under, or a decoded NUL, is binary for the export.
        self.assertTrue(gate.is_binary(b"\xff\xfe" + b"odd"))
        self.assertTrue(gate.is_binary("plain text\n".encode("utf-16") + b"\0\0"))
        self.assertFalse(gate.is_binary(b"\xff\xfe" + b"even"), "UTF-16 noise without an error is text (both views)")


class Allowlist(TempTree):
    def test_upstream_names_are_allowed_only_in_notice_files(self) -> None:
        for path in gate.NOTICE_PATHS:
            with self.subTest(path=path):
                with tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
                    write_tree(Path(one), {path: f"Copyright (c) 2026 {UP_OWNER} LLC. {UP}."})
                    self.assertEqual(gate.scan_tree(Path(one)), [])
        self.assertIn("upstream_name", categories(self.scan({"docs/x.md": f"{UP_OWNER} LLC"})))

    def test_the_credit_line_is_allowed_exactly(self) -> None:
        self.assertEqual(self.scan({"README.md": f"{CREDIT}. {NOT_AFFILIATED}\n"}), [])
        self.assertEqual(self.scan({"src/shared/brand.ts": f"export const CREDIT = '{CREDIT}'\n"}), [])

    def test_the_upstream_repository_link_is_allowed_only_in_credit_files(self) -> None:
        link = "https://github.com/bridge-" + "mind/bridge" + "clip"
        self.assertEqual(self.scan({"README.md": f"See {link}\n"}), [])
        self.assertEqual(self.scan({"NOTICE": f"See {link}\n"}), [])
        self.assertIn("upstream_name", categories(self.scan({"docs/links.md": f"See {link}\n"})))

    def test_the_credit_line_elsewhere_or_modified_still_fails(self) -> None:
        cases = {
            "docs/x.md": f"{CREDIT}\n",                       # same text, wrong file
            "README.md": f"{CREDIT} {UP} Pro\n",              # approved text plus a modified copy
            "NOTE.md": f"{CREDIT}\n",
            "src/main/x.ts": f"// {UP_OWNER}\n",
        }
        for path, content in cases.items():
            with self.subTest(path=path):
                with tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
                    write_tree(Path(one), {path: content})
                    self.assertIn("upstream_name", categories(gate.scan_tree(Path(one))))
        # Approved text with one more name glued on in the same line is not covered.
        findings = self.scan({"README.md": f"Based on {UP} by {UP_OWNER}\n"})
        self.assertIn("upstream_name", categories(findings))

    def test_the_owners_account_is_allowed_only_in_its_known_forms(self) -> None:
        ok = {
            "README.md": f"https://github.com/{HANDLE}/{SLUG}\n",
            "package.json": f'"url": "https://github.com/{HANDLE}"\n',
            "docs/x.md": f"Co-authored by {gate.NOREPLY_EMAIL}\n",
            ".github/CODEOWNERS": f"* @{HANDLE}\n",
            "CONTRIBUTING.md": f"Maintained by @{HANDLE}.\n",
            "src/main/update-provider.ts": f"export const REPO = {{ owner: '{HANDLE}', repo: '{SLUG}' }}\n",
            "tests/main/auto-updater.test.cjs": f"const LISTING = 'https://api.github.com/repos/{HANDLE}/{SLUG}/releases'\n",
            "electron-builder.yml": f"appId: io.github.{HANDLE}.{SLUG}\n",
            "src/main/index.ts": f"setAppUserModelId('io.github.{HANDLE}.{SLUG}')\n",
            "scripts/release/collect-artifacts.cjs": f"sourceRepository: '{HANDLE}/{SLUG}', sourceSha\n",
        }
        self.assertEqual(self.scan(ok), [])
        for path, content in {
            "docs/appid.md": f"appId: io.github.{HANDLE}.{SLUG}\n",
            "src/b.ts": f"const repo = '{HANDLE}/{SLUG}'\n",
            "docs/guide.md": f"owned by {HANDLE}\n",
            "README.md": f"ping @{HANDLE} on stream\n",
            "src/a.ts": f"// @{HANDLE}\n",
            "docs/other.md": f"{HANDLE}7128\n",
            "src/main/other.ts": f"const owner = {{ owner: '{HANDLE}' }}\n",
        }.items():
            with self.subTest(path=path), tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
                write_tree(Path(one), {path: content})
                self.assertIn("owner", categories(gate.scan_tree(Path(one))))

    def test_the_copyright_holder_is_allowed_only_on_a_copyright_or_credit_line(self) -> None:
        self.assertEqual(self.scan({
            "LICENSE": f"Copyright (c) 2026 {GRIND}\n",
            "NOTICE": f"A {GRIND} project\n",
            "package.json": f'"author": {{ "name": "{GRIND}" }}\n',
            "electron-builder.yml": f"copyright: Copyright © 2026 {GRIND}; portions © 2026 {UP_OWNER} LLC\n",
        }), [])
        for path, content in {
            "docs/x.md": f"Copyright (c) 2026 {GRIND}\n",
            "README.md": f"{GRIND} streams daily\n",
            "LICENSE": f"Copyright (c) 2026 {GRIND} and friends {GRIND}\n",
            "src/a.ts": f"// {GRIND}\n",
        }.items():
            with self.subTest(path=path):
                with tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
                    write_tree(Path(one), {path: content})
                    self.assertIn("grind_squad", categories(gate.scan_tree(Path(one))))

    def test_the_example_theme_may_name_its_look_and_nothing_else_may(self) -> None:
        look = "Night" + " Plate and #FBA10" + "2"
        concrete = ["engine/assets/themes/example.json", "engine/assets/fonts/Shorts" + "Sans-Caption.ttf",
                    "engine/THIRD_PARTY_NOTICES.md", "engine/tests/test_theme_example.py", "docs/themes.md",
                    "scripts/build_shorts_" + "sans.py"]
        for path in concrete:
            with self.subTest(path=path):
                with tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
                    write_tree(Path(one), {path: look})
                    self.assertEqual(gate.scan_tree(Path(one)), [])
        self.assertEqual(len(concrete), len(gate.THEME_PATHS), "one concrete path per allowed theme path")
        self.assertIn("brand_look", categories(self.scan({"engine/clip_engine/config.py": look})))

    def test_the_review_lists_may_name_theme_paths_and_the_end_ceiling_test_may_name_the_theme(self) -> None:
        font = "engine/assets/fonts/Shorts" + "Sans-Caption.ttf"
        listed = "\n".join([
            "engine/assets/themes/night" + "-plate/theme.json", "engine/tests/test_theme_night" + "_plate.py",
            font, "scripts/build_shorts_" + "sans.py",
        ]) + "\n"
        self.assertEqual(self.scan({"scripts/public-draft-manifest.txt": listed}), [])
        self.assertEqual(self.scan({"scripts/public-binaries.txt": "ab" * 32 + "  " + font + "\n"}), [])
        # A path that is not a theme path, or a line with more than a path on it, is still a finding.
        for name in gate.LIST_PATHS:
            for line in ("engine/clip_engine/night" + "_plate.py", "engine/assets/themes/x.json is a Night" + " Plate look"):
                with self.subTest(name=name, line=line), tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
                    write_tree(Path(one), {name: line + "\n"})
                    self.assertIn("brand_look", categories(gate.scan_tree(Path(one))))
        call = 'caption_style=get_caption_preset("night' + '-plate")'
        with tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
            write_tree(Path(one), {"engine/tests/test_end_ceiling.py": call + "\n"})
            self.assertEqual(gate.scan_tree(Path(one)), [])
        self.assertIn("brand_look", categories(self.scan({"engine/tests/test_other.py": call + "\n"})))
        with tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
            write_tree(Path(one), {"engine/tests/test_end_ceiling.py": call + "  # the Night" + " Plate look\n"})
            self.assertIn("brand_look", categories(gate.scan_tree(Path(one))))

    def test_upstreams_synthetic_fixtures_pass_in_place_and_fail_anywhere_else(self) -> None:
        # Real lines of this repository's tests: a log-redaction probe, a fake JWT, example TikTok links, colours
        # made only of digits.
        for name, category in (
            ("tests/main/security.test.cjs", "secret"),
            ("tests/zernio/client.test.cjs", "secret"),
            ("tests/zernio/posts.test.cjs", "channel_id"),
            ("tests/zernio/support/mock-posts.cjs", "channel_id"),
            ("src/renderer/components/CaptionPresetPicker.tsx", "card_id"),
            ("engine/tests/test_theme_loader.py", "card_id"),
        ):
            with self.subTest(name=name):
                self.assertEqual(list(gate.scan_file(REPO, name)), [])
                with tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
                    write_tree(Path(one), {"docs/copy.md": (REPO / name).read_text(encoding="utf-8")})
                    self.assertIn(category, categories(gate.scan_tree(Path(one))))

    def test_upstreams_network_fixture_lines_pass_in_place_and_fail_anywhere_else(self) -> None:
        self.assertTrue(gate.NETWORK_FIXTURES)
        for name in gate.NETWORK_FIXTURES:
            with self.subTest(name=name):
                self.assertNotIn("network_address", categories(gate.scan_file(REPO, name)))
                with tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
                    write_tree(Path(one), {"docs/copy.md": (REPO / name).read_text(encoding="utf-8")})
                    self.assertIn("network_address", categories(gate.scan_tree(Path(one))))
        # The exact line, not the file: the same file with one more address on a fixture line fails.
        name = sorted(gate.NETWORK_FIXTURES)[0]
        text = (REPO / name).read_text(encoding="utf-8")
        line = next(ln for ln in text.splitlines() if "network_address" in line_categories(ln, path="docs/x.md"))
        write_tree(self.root, {name: text.replace(line, line + "  # 10.9." + "8.7", 1)})
        self.assertIn("network_address", categories(gate.scan_file(self.root, name)))

    def test_upstreams_windows_home_fixture_lines_pass_in_place_and_fail_anywhere_else(self) -> None:
        self.assertTrue(gate.WINDOWS_HOME_FIXTURES)
        for name, lines in gate.WINDOWS_HOME_FIXTURES.items():
            with self.subTest(name=name):
                text = (REPO / name).read_text(encoding="utf-8")
                self.assertNotIn("home_path", categories(gate.scan_file(REPO, name)))
                with tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
                    write_tree(Path(one), {"docs/copy.md": text})
                    self.assertIn("home_path", categories(gate.scan_tree(Path(one))))
                # The placeholder account only: the same line with a real-looking name fails in place.
                write_tree(self.root, {name: text.replace("\\\\Test", "\\\\Alice")})
                self.assertIn("home_path", categories(gate.scan_file(self.root, name)))
                self.assertEqual(len(lines), sum("\\\\Test" in ln for ln in text.splitlines()), "one entry per line")

    def test_placeholder_credentials_in_urls_pass(self) -> None:
        for text in ("https://user:pass@example.com/video", "socks5h://u:p@proxy:1",
                     "socks5h://user:secret-pass@proxy:1"):
            with self.subTest(text=text):
                self.assertEqual(line_categories(text), set())
        self.assertEqual(line_categories("https://user:" + "hunter2@example.com"), {"secret"})

    def test_a_pinned_four_part_version_is_not_an_address_in_requirements_files(self) -> None:
        pin = "brotlicffi==1.2." + "0.2 ; implementation_name != 'cpython'\n"
        self.assertEqual(self.scan({"engine/requirements.lock": pin}), [])
        self.assertIn("network_address", categories(self.scan({"docs/deps.md": pin})))

    def test_a_third_party_licence_may_carry_its_authors_address(self) -> None:
        text = "shiqi.yu@" + "gmail.com"
        self.assertEqual(self.scan({"engine/assets/models/YuNet-LICENSE": text}), [])
        self.assertIn("personal_email", categories(self.scan({"docs/a.md": text})))

    def test_upstream_fixtures_pass_and_lookalikes_fail(self) -> None:
        self.assertEqual(self.scan({
            "tests/a.cjs": "const p = '/Us" + "ers/someone/private.mp4'\nconst ip = '100.64." + "0.1'\n",
        }), [])
        self.assertIn("network_address", categories(self.scan({"docs/n.md": "host 100.64." + "0.2"})))
        self.assertIn("home_path", categories(self.scan({"docs/p.md": "/Us" + "ers/alice/clip.mp4"})))
        # A name with a space or an apostrophe is a home folder too.
        self.assertIn("home_path", categories(self.scan({"docs/q.md": "/Us" + "ers/Jo O'Brien/Music/a.mp3"})))
        with tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
            write_tree(Path(one), {"tests/a.cjs": "/Us" + "ers/someone/Jo's Clips/a.mp3\n"})
            self.assertEqual(gate.scan_tree(Path(one)), [])
        self.assertIn("secret", categories(self.scan({"docs/s.md": "sk-" + "x" * 30})))

    def test_an_embedded_picture_cannot_fake_an_id(self) -> None:
        picture = "data:image/png;base64," + ("A" * 150) + "/UC" + "a1B2c3D4e5F6g7H8i9J0kL" + "/" + "A" * 150
        self.assertEqual(self.scan({"resources/icon.svg": f'<image href="{picture}"/>'}), [])
        self.assertIn("channel_id", categories(self.scan({"docs/id.md": "/UC" + "a1B2c3D4e5F6g7H8i9J0kL" + "/"})))


class ShortsPipeline(TempTree):
    """The allowlist entries for shorts/ (and the README's writer line): each passes in place and fails elsewhere.

    The terms file here names words the pipeline's features are called by (a private-terms file may list them for
    other reasons); they are public in shorts/, so they are not made up like TERMS.
    """

    FEATURE_TERMS = "\n".join([
        "tail" + "scale", "gold[-_ ]?set\\b", "hard" + "-words\\.txt", "algo" + "-flagged", "shorts (?:job|pipe" + "line)",
        "\\bda" + "y \\d+\\b", "\\bbeck" + "y\\b",
    ]) + "\n"

    def assert_in_place_only(self, category: str, allowed: str, line: str, elsewhere: str,
                             rules: gate.Compiled = gate.GENERIC) -> None:
        for path, expected in ((allowed, False), (elsewhere, True)):
            with self.subTest(category=category, path=path, line=line):
                with tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
                    write_tree(Path(one), {path: line + "\n"})
                    self.assertEqual(category in categories(gate.scan_tree(Path(one), rules=rules)), expected)

    def test_generic_entries(self) -> None:
        look = "the Night" + " Plate look"
        for category, allowed, line, elsewhere in (
            ("brand_look", "shorts/themes/README.md", look, "shorts/clip_fx.py"),
            ("brand_look", "shorts/tests/test_themes.py", look, "shorts/tests/test_watch.py"),
            ("brand_look", "shorts/clip_job.py", 'needed = ("Shorts' + 'Sans-Caption.ttf",) if P == "night' + '-plate"',
             "src/a.ts"),
            ("brand_look", "scripts/public-draft-manifest.txt", "shorts/themes/night" + "-plate/theme.json",
             "docs/notes.md"),
            ("brand_look", "THIRD_PARTY_NOTICES.md", "| Shorts" + " Sans card face (`shorts/themes/x/a.ttf`) | OFL |",
             "docs/notes.md"),
            ("network_address", "shorts/recordings.py", 'ip_network("100.64' + '.0.0/10")', "src/a.ts"),
            ("network_address", "shorts/windows/SETUP-STEPS.md", "-PcAddress 100.64" + ".0.5", "shorts/recordings.py"),
            ("network_address", "shorts/AGENTS.md", "a name ending in `.ts" + ".net`", "docs/notes.md"),
            ("secret", "shorts/tests/fake_youtube.py", 'CLIENT_SECRET = "GOCSPX' + "-" + "a1" * 12 + '"',
             "shorts/tests/test_watch.py"),
            ("channel_id", "shorts/tests/test_stats.py", "https://www.tiktok" + ".com/@exampletok/video/1",
             "shorts/stats.py"),
            ("channel_id", "shorts/tests/test_zernio.py", 'P = "PLexample' + 'playlist01"', "shorts/publish.py"),
            ("grind_squad", "README.md", "news: https://grind" + "squadai.com", "docs/notes.md"),
        ):
            self.assert_in_place_only(category, allowed, line, elsewhere)
        for path, expected in (("shorts/packs/example/bleep.wav", False), ("shorts/packs/mine/bleep.wav", True)):
            with self.subTest(path=path), tempfile.TemporaryDirectory(prefix="leak-gate-one-") as one:
                write_tree(Path(one), {path: "RIFF"})
                self.assertEqual("sound_file" in categories(gate.scan_tree(Path(one))), expected)

    def test_feature_words_and_the_writer_line(self) -> None:
        rules = gate.GENERIC + gate.compile_rules(gate.load_private_terms(self.terms_file(self.FEATURE_TERMS)))
        writer = "Beck" + "y, our AI social media manager, isn't out yet. When she is, she'll plug in."
        for allowed, line, elsewhere in (
            ("shorts/recordings.py", "a Tail" + "scale address", "src/a.ts"),
            ("shorts/watch.py", "import gold" + "_set", "src/a.ts"),
            ("scripts/public-binaries.txt", "ab" * 32 + "  shorts/gold" + "_set.py", "docs/notes.md"),
            ("shorts/config.example.json", '"wordlists/hard' + '-words.txt"', "docs/notes.md"),
            ("README.md", "The Shorts" + " pipeline (Linux):", "docs/notes.md"),
            ("shorts/stats.py", "read at da" + "y 7 after posting", "shorts/watch.py"),
            ("README.md", writer, "docs/notes.md"),
        ):
            self.assert_in_place_only(gate.PRIVATE_CATEGORY, allowed, line, elsewhere, rules)
        # Only that exact line: the name anywhere else in the README is still a finding.
        self.assertIn(gate.PRIVATE_CATEGORY, line_categories("Ask Beck" + "y.", rules, "README.md"))


class Walking(TempTree):
    def test_binary_content_is_skipped_but_its_name_is_not(self) -> None:
        write_tree(self.root, {"x/" + UP.lower() + "-icon.png": ""})
        (self.root / "x" / "data.bin").write_bytes(b"\0\1" + UP.encode())
        found = gate.scan_tree(self.root)
        self.assertEqual({(f.path, f.line) for f in found}, {("x/" + UP.lower() + "-icon.png", 0)})

    def test_symlinks_and_vendor_directories_are_not_followed(self) -> None:
        outside = self.root / "outside"
        write_tree(outside, {"a.md": PLANTED["owner"][1]})
        site = self.root / "site"
        write_tree(site, {"node_modules/pkg/a.md": PLANTED["owner"][1], "ok.md": "fine"})
        os.symlink(outside / "a.md", site / "link.md")
        self.assertEqual(gate.scan_tree(site), [])

    def test_only_limits_the_scan(self) -> None:
        write_tree(self.root, {"docs/a.md": PLANTED["owner"][1], "engine/a.py": "x = 1\n"})
        self.assertEqual(gate.scan_tree(self.root, ["engine"]), [])
        self.assertTrue(gate.scan_tree(self.root, ["docs"]))
        self.assertTrue(gate.scan_tree(self.root, ["docs/a.md"]))

    def test_a_checkout_is_read_through_git(self) -> None:
        planted = PLANTED["owner"][1]
        write_tree(self.root, {"tracked.md": planted, "new.md": planted, "ignored.md": planted,
                               ".gitignore": "ignored.md\n"})
        run_git(self.root, "init", "-q")
        run_git(self.root, "add", "tracked.md", ".gitignore")
        self.assertEqual(sorted({f.path for f in gate.scan_tree(self.root)}), ["new.md", "tracked.md"])


def run_git(repo: Path, *args: str, identity: Optional[str] = None) -> str:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(repo), "GIT_CONFIG_GLOBAL": os.devnull,
           "GIT_CONFIG_SYSTEM": os.devnull}
    if identity:
        name, email = identity.rstrip(">").split(" <")
        env.update(GIT_AUTHOR_NAME=name, GIT_AUTHOR_EMAIL=email, GIT_COMMITTER_NAME=name, GIT_COMMITTER_EMAIL=email)
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env,
                          text=True).stdout.strip()


class History(TempTree):
    UPSTREAM = "Upstream Dev <dev@example.com>"

    def commit(self, files: Dict[str, str], message: str, identity: str) -> str:
        write_tree(self.root, files)
        run_git(self.root, "add", "-A")
        run_git(self.root, "-c", "commit.gpgsign=false", "commit", "-q", "-m", message, identity=identity)
        return run_git(self.root, "rev-parse", "HEAD")

    def setUp(self) -> None:
        super().setUp()
        run_git(self.root, "init", "-q")
        self.base = self.commit({"a.md": "one\n"}, "upstream work (#12)", self.UPSTREAM)

    def test_commits_after_the_base_under_the_owners_noreply_identity_pass(self) -> None:
        self.commit({"b.md": "two\n"}, "Add b", gate.DEFAULT_IDENTITY)
        self.assertEqual(gate.scan_history(self.root, "HEAD", self.base, [gate.DEFAULT_IDENTITY], True), [])

    def test_the_base_itself_is_not_checked(self) -> None:
        self.assertEqual(gate.scan_history(self.root, "HEAD", self.base, [gate.DEFAULT_IDENTITY], True), [])
        self.assertIn("identity", categories(gate.scan_history(self.root, "HEAD", None, [gate.DEFAULT_IDENTITY], False)))

    def test_a_company_or_personal_identity_fails(self) -> None:
        for index, who in enumerate(("Zorblax <bot@acme-corp.example>", "me <me@" + "gmail.com>")):
            with self.subTest(who=who):
                self.commit({f"c{index}.md": "x\n"}, "Add c", who)
                found = gate.scan_history(self.root, "HEAD", self.base, [gate.DEFAULT_IDENTITY], False)
                self.assertIn(f"{who}", " ".join(f.excerpt for f in found))
                self.assertIn("identity", categories(found))

    def test_a_message_with_a_card_id_fails(self) -> None:
        self.commit({"d.md": "x\n"}, "task-" + "9001: tidy", gate.DEFAULT_IDENTITY)
        found = gate.scan_history(self.root, "HEAD", self.base, [gate.DEFAULT_IDENTITY], False)
        self.assertEqual(categories(found), {"card_id"})

    def test_added_lines_are_scanned_only_with_patches(self) -> None:
        self.commit({"e.md": PLANTED["home_path"][1] + "\n"}, "Add e", gate.DEFAULT_IDENTITY)
        self.assertEqual(gate.scan_history(self.root, "HEAD", self.base, [gate.DEFAULT_IDENTITY], False), [])
        found = gate.scan_history(self.root, "HEAD", self.base, [gate.DEFAULT_IDENTITY], True)
        self.assertEqual(categories(found), {"home_path"})
        self.assertTrue(found[0].path.endswith("e.md"))

    def test_history_through_the_command_line(self) -> None:
        self.commit({"f.md": "ok\n"}, "Add f", gate.DEFAULT_IDENTITY)
        args = ["--root", str(self.root), "--history", "HEAD", "--base", self.base, "--patches"]
        self.assertEqual(self.main(*args)[0], 0)
        self.commit({"g.md": "x\n"}, "Add g", "Zorblax <a@b.c>")
        self.assertEqual(self.main(*args)[0], 1)
        self.assertEqual(self.main("--root", str(self.root), "--history", "no-such-revision")[0], 2)


class Output(TempTree):
    def test_json_output_lists_findings(self) -> None:
        write_tree(self.root, {"docs/guide.md": PLANTED["owner"][1]})
        code, out, _ = self.main("--root", str(self.root), "--json")
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out)[0]["category"], "owner")

    def test_an_excerpt_is_short_even_on_a_huge_line(self) -> None:
        findings = self.scan({"a.txt": "x " * 2500 + PLANTED["owner"][1] + " y" * 2500})
        self.assertLess(len(findings[0].excerpt), 200)


class SelfCheck(unittest.TestCase):
    def test_the_gate_and_its_tests_scan_clean(self) -> None:
        names = [p.name for p in sorted(SCRIPTS.glob("*.py")) if p.name in ("leak_gate.py", Path(__file__).name)]
        self.assertIn("leak_gate.py", names)
        findings = []
        for name in names:
            findings.extend(gate.scan_file(REPO, f"scripts/{name}"))
        self.assertEqual([f.render() for f in findings], [])


if __name__ == "__main__":
    unittest.main()
