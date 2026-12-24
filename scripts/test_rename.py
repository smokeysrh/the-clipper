"""Tests for scripts/rename.py.

The placeholder tokens are built from pieces: this file is scanned by the gate and would be rewritten by a rename.
Run: python3 -m unittest discover -s scripts -p "test_*.py"
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict

import leak_gate
import rename as rn
from test_leak_gate import write_tree

REPO = Path(__file__).resolve().parent.parent
DISPLAY, SLUG, IDENT, ENV = rn.DISPLAY_TOKEN, rn.SLUG_TOKEN, rn.IDENT_TOKEN, rn.ENV_TOKEN
UP = "Bridge" + "Clip"
# Display names an earlier validator accepted that broke YAML or JavaScript once written in.
ODD_NAMES = ("Clip: Forge", "Clip/Forge", "Clip #1", "*Clip", "Clip (beta)", "Clip\n", "Clip_Forge", "Clip's",
             "-Clip", "Clip.", "Clip\tForge", "Clip+Forge", "Clip!", "Clïp")

TREE: Dict[str, str] = {
    "package.json": f'{{ "name": "{SLUG}", "productName": "{DISPLAY}" }}\n',
    "src/shared/brand.ts": f"export const APP_NAME = '{DISPLAY}'\nwindow.{IDENT}\nprocess.env.{ENV}_HOME\n",
    f"docs/{SLUG}-guide.md": f"Welcome to {DISPLAY} ({SLUG}).\n",
    f"engine/{IDENT}/settings.py": f"APP = '{DISPLAY}'\nPREFIX = '{ENV}_'\n",
    "README.md": "No names here.\n",
}


def js_yaml_resolvable() -> bool:
    """Whether node can load the project's js-yaml, which applying a rename to YAML or JavaScript files needs."""
    if shutil.which(rn.NODE) is None:
        return False
    try:
        return rn._node(REPO, "-e", rn.YAML_CHECKER, rn._module_search_paths(REPO)).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


needs_js_yaml = unittest.skipUnless(js_yaml_resolvable(), "node cannot load js-yaml from this checkout: run npm ci")


class RenameCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="rename-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        write_tree(self.root, TREE)

    def run_cli(self, *args: str, name: str = "Test Name", slug: str = "test-name"):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = rn.main([f"--name={name}", f"--slug={slug}", "--root", str(self.root), *args])
        return code, out.getvalue(), err.getvalue()

    def tree(self) -> Dict[str, str]:
        return {p.relative_to(self.root).as_posix(): p.read_text(encoding="utf-8")
                for p in sorted(self.root.rglob("*")) if p.is_file()}


class RenameTest(RenameCase):
    def test_the_four_forms_map_to_the_four_new_forms(self) -> None:
        names = rn.validate("Test Name", "test-name")
        self.assertEqual(names.mapping(), {DISPLAY: "Test Name", SLUG: "test-name", IDENT: "test_name", ENV: "TEST_NAME"})
        self.assertEqual(names.apply(f"{DISPLAY} {SLUG} {IDENT} {ENV}"), ("Test Name test-name test_name TEST_NAME", 4))

    def test_apply_rewrites_contents_and_renames_files_and_folders(self) -> None:
        code, out, err = self.run_cli()
        self.assertEqual(code, 0, out + err)
        after = self.tree()
        self.assertEqual(sorted(after), ["README.md", "docs/test-name-guide.md", "engine/test_name/settings.py",
                                         "package.json", "src/shared/brand.ts"])
        self.assertEqual(after["package.json"], '{ "name": "test-name", "productName": "Test Name" }\n')
        self.assertEqual(after["src/shared/brand.ts"],
                         "export const APP_NAME = 'Test Name'\nwindow.test_name\nprocess.env.TEST_NAME_HOME\n")
        self.assertEqual(after["engine/test_name/settings.py"], "APP = 'Test Name'\nPREFIX = 'TEST_NAME_'\n")
        self.assertFalse((self.root / f"engine/{IDENT}").exists(), "the emptied folder is removed")
        self.assertEqual(rn.leftovers(self.root), [])

    def test_a_second_run_finds_nothing_to_rename(self) -> None:
        self.assertEqual(self.run_cli()[0], 0)
        code, _, err = self.run_cli(name="Other Name", slug="other-name")
        self.assertEqual(code, 2)
        self.assertIn("no placeholder found", err)

    def test_dry_run_lists_changes_and_writes_nothing(self) -> None:
        before = self.tree()
        code, out, _ = self.run_cli("--dry-run")
        self.assertEqual(code, 0)
        self.assertEqual(self.tree(), before)
        self.assertIn("package.json: 2 replacement(s)", out)
        self.assertIn(f"rename engine/{IDENT}/settings.py -> engine/test_name/settings.py", out)
        self.assertNotIn("README.md", out)

    def test_diff_shows_a_unified_diff_and_writes_nothing(self) -> None:
        before = self.tree()
        code, out, _ = self.run_cli("--diff")
        self.assertEqual(code, 0)
        self.assertEqual(self.tree(), before)
        self.assertIn("--- a/package.json", out)
        self.assertIn('+{ "name": "test-name", "productName": "Test Name" }', out)
        self.assertIn(f"--- a/engine/{IDENT}/settings.py\n+++ b/engine/test_name/settings.py", out)

    def test_bad_names_are_refused_before_anything_is_written(self) -> None:
        before = self.tree()
        bad = [
            ("Test Name", "Test-Name"), ("Test Name", "test_name"), ("Test Name", "-test"), ("Test Name", "test--name"),
            ("Test Name", "1test"), ("Test Name", "test-name\n"), ("", "test-name"), (" Test", "test-name"),
            ("Test ", "test-name"), ('Test "Name"', "test-name"), ("Test <Name>", "test-name"), ("Test\\Name", "test-name"),
            ("1234", "test-name"), ("A" * 61, "test-name"), ("Test Name", "a" * 80), (DISPLAY, "test-name"),
            ("Test Name", SLUG), (f"My {ENV}", "test-name"), (f"The {UP} Fork", "test-name"),
            ("Test Name", UP.lower() + "-fork"), ("Op" + "usClip Pro", "test-name"),
        ]
        for name, slug in bad + [(name, "test-name") for name in ODD_NAMES]:
            with self.subTest(name=name[:20], slug=slug[:20]):
                code, _, err = self.run_cli(name=name, slug=slug)
                self.assertEqual(code, 2, err)
                self.assertTrue(err.startswith("rename refused"))
        self.assertEqual(self.tree(), before)

    def test_plain_names_are_accepted(self) -> None:
        for name in ("The Clipper", "Clip Forge 2", "Clip.Forge", "Re-Clip", "A", "A" * 60):
            with self.subTest(name=name[:20]):
                self.assertEqual(rn.validate(name, "test-name").display, name)


class SyntaxCheckTest(RenameCase):
    """After applying, every changed JSON/YAML file must parse and every changed JS file must pass `node --check`.

    The tests that apply a rename to YAML files need node and the project's js-yaml (`npm ci`); without them they skip.
    """

    PARSING = {
        "electron-builder.yml": f'productName: "{DISPLAY}"\nappId: io.example.{SLUG}\n',
        "data/app.json": f'{{ "name": "{SLUG}", "title": "{DISPLAY}" }}\n',
        "scripts/tool.cjs": f"const isMap = name => /^{SLUG}-[A-Za-z0-9._-]+\\.blockmap$/.test(name)\n",
    }

    @needs_js_yaml
    def test_changed_files_that_still_parse_pass(self) -> None:
        write_tree(self.root, self.PARSING)
        code, out, err = self.run_cli(name="The Clipper", slug="the-clipper")
        self.assertEqual(code, 0, out + err)
        self.assertIn("still parse", out)
        self.assertEqual((self.root / "electron-builder.yml").read_text(encoding="utf-8").splitlines()[0],
                         'productName: "The Clipper"')

    @needs_js_yaml
    def test_a_changed_file_that_no_longer_parses_fails_the_run(self) -> None:
        write_tree(self.root, {
            "config.yml": f"name: [{DISPLAY}\n",
            "data/app.json": f'{{ "name": "{DISPLAY}"\n',
            "scripts/tool.cjs": f"const name = '{DISPLAY}' +\n",
            "scripts/fine.cjs": f"const name = '{DISPLAY}'\n",
        })
        code, out, err = self.run_cli()
        self.assertEqual(code, 1, out + err)
        self.assertIn("config.yml: ", out)
        self.assertIn("YAML no longer parses", out)
        self.assertIn("data/app.json: JSON no longer parses", out)
        self.assertIn("scripts/tool.cjs: node --check fails", out)
        self.assertNotIn("scripts/fine.cjs: node", out)
        self.assertIn("check(s) failed", err)

    @needs_js_yaml
    def test_names_the_old_validator_accepted_break_files_and_the_check_says_so(self) -> None:
        # What the old validator let through: each one breaks a YAML or JS file, and the check after applying says so.
        for name in ("Clip: Forge", "*Clip", "Clip/Forge"):
            with self.subTest(name=name):
                write_tree(self.root, {
                    "electron-builder.yml": f"productName: {name}\n",
                    "scripts/tool.cjs": f"const isMap = n => /^{name}-[A-Za-z0-9._-]+\\.blockmap$/.test(n)\n",
                })
                problems = rn.syntax_problems(self.root, ["electron-builder.yml", "scripts/tool.cjs"])
                self.assertTrue(any(p.startswith("electron-builder.yml") for p in problems) or
                                any(p.startswith("scripts/tool.cjs") for p in problems), problems)
        write_tree(self.root, {"electron-builder.yml": "productName: Clip Forge\n",
                               "scripts/tool.cjs": "const isMap = n => /^clip-forge-x$/.test(n)\n"})
        self.assertEqual(rn.syntax_problems(self.root, ["electron-builder.yml", "scripts/tool.cjs"]), [])

    def test_no_node_refuses_before_writing(self) -> None:
        write_tree(self.root, self.PARSING)
        before = self.tree()
        original = rn.NODE
        rn.NODE = "no-such-node-binary"
        self.addCleanup(setattr, rn, "NODE", original)
        code, _, err = self.run_cli()
        self.assertEqual((code, "node is not on PATH" in err), (2, True), err)
        self.assertEqual(self.tree(), before)

    def test_no_js_yaml_refuses_before_writing(self) -> None:
        write_tree(self.root, self.PARSING)
        before = self.tree()
        original = rn._module_search_paths
        rn._module_search_paths = lambda root: json.dumps([str(root)])
        self.addCleanup(setattr, rn, "_module_search_paths", original)
        code, _, err = self.run_cli()
        self.assertEqual((code, "js-yaml was not found" in err), (2, True), err)
        self.assertEqual(self.tree(), before)

    def test_dry_run_and_diff_need_no_node(self) -> None:
        write_tree(self.root, self.PARSING)
        original = rn.NODE
        rn.NODE = "no-such-node-binary"
        self.addCleanup(setattr, rn, "NODE", original)
        self.assertEqual(self.run_cli("--dry-run")[0], 0)
        self.assertEqual(self.run_cli("--diff")[0], 0)

    def test_a_missing_root_is_refused(self) -> None:
        code, _, err = self.run_cli("--root", str(self.root / "nope"))
        self.assertEqual((code, "is not a directory" in err), (2, True))

    def test_a_colliding_target_is_refused_and_nothing_is_written(self) -> None:
        write_tree(self.root, {"docs/test-name-guide.md": "already here\n"})
        before = self.tree()
        code, _, err = self.run_cli()
        self.assertEqual((code, "same path" in err), (2, True))
        self.assertEqual(self.tree(), before)

    def test_a_leftover_token_in_any_spelling_fails_the_check(self) -> None:
        spellings = [DISPLAY.upper(), DISPLAY.lower(), "X" + "clip Name", "x" + "clip-Name", "X" + "CLIP-NAME"]
        for spelling in spellings:
            with self.subTest(spelling=spelling):
                self.setUp()
                write_tree(self.root, {"docs/extra.md": f"see {spelling}\n"})
                code, out, err = self.run_cli()
                self.assertEqual(code, 1, out)
                self.assertIn("docs/extra.md:1: placeholder left in the content", out)
                self.assertIn("check(s) failed", err)

    def test_a_placeholder_in_a_binary_file_or_a_file_name_fails_the_check(self) -> None:
        (self.root / "art").mkdir()
        (self.root / "art" / "logo.bin").write_bytes(b"\0\1" + SLUG.encode() + b"\2")
        write_tree(self.root, {f"docs/{SLUG.upper()}.md": "x\n"})
        code, out, _ = self.run_cli()
        self.assertEqual(code, 1, out)
        self.assertIn("art/logo.bin:1: placeholder left in the content", out)
        self.assertIn("placeholder in the file name", out)

    def test_an_upstream_name_outside_the_allowlist_fails_the_check(self) -> None:
        write_tree(self.root, {"docs/credit.md": f"Forked from {UP}\n"})
        code, out, _ = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("[upstream_name]", out)
        # In the files the allowlist names, it passes.
        (self.root / "docs/credit.md").unlink()
        write_tree(self.root, {"LICENSE": f"Copyright (c) 2026 {UP} LLC\n"})
        self.assertEqual(rn.leftovers(self.root), [])

    def test_symlinks_are_not_followed_or_rewritten(self) -> None:
        outside = self.root / "outside.md"
        outside.write_text(f"{DISPLAY}\n", encoding="utf-8")
        site = self.root / "site"
        site.mkdir()
        os.symlink(outside, site / "link.md")
        self.assertNotIn("site/link.md", rn.plan(self.root, rn.validate("Test Name", "test-name")).counts)

    def test_crlf_files_keep_their_line_endings(self) -> None:
        (self.root / "windows.ps1").write_bytes(f"$n = '{DISPLAY}'\r\nWrite-Host $n\r\n".encode())
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual((self.root / "windows.ps1").read_bytes(), b"$n = 'Test Name'\r\nWrite-Host $n\r\n")

    def test_this_script_does_not_contain_the_placeholder_it_replaces(self) -> None:
        source = Path(rn.__file__).read_text(encoding="utf-8")
        self.assertIsNone(rn.LEFTOVER.search(source))


class PlaceholderPlacementTest(unittest.TestCase):
    """Where this repository writes the placeholder decides whether every allowed name types and reads right."""

    def lines(self, suffixes=None):
        for relative in leak_gate.list_files(REPO):
            if suffixes is not None and Path(relative).suffix not in suffixes:
                continue
            text = rn.read_text(REPO / relative)
            for number, line in enumerate((text or "").splitlines(), start=1):
                yield f"{relative}:{number}", line

    def test_the_display_name_and_any_whole_value_in_yaml_are_double_quoted(self) -> None:
        # Unquoted, an allowed name such as True, Null or 1e5 (or a slug such as null) loads as a boolean, null or number.
        tokens = "|".join(re.escape(token) for token in rn.TOKENS)
        quoted = re.compile(r':\s+"[^"\\]*(?:' + tokens + r')[^"\\]*"\s*$')
        whole = re.compile(r"^\s*(?:-\s+|[\w.-]+:\s+)(?:" + tokens + r")\s*$")
        unquoted = [where for where, line in self.lines(rn.YAML_SUFFIXES)
                    if (DISPLAY in line or whole.match(line)) and not quoted.search(line)]
        self.assertEqual(unquoted, [])

    def test_no_article_stands_before_the_display_name(self) -> None:
        # A name that starts with "The" would otherwise read "the The ..." after the rename.
        article = re.compile(r"\b(?:[Tt]he|[Aa]n?) " + re.escape(DISPLAY) + r"\b")
        self.assertEqual([where for where, line in self.lines() if article.search(line)], [])


if __name__ == "__main__":
    unittest.main()
