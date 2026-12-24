#!/usr/bin/env python3
"""Rename the placeholder product name to the real one, mechanically.

The tree is built under a placeholder in four forms. This script maps them to the real name:

    display   <PLACEHOLDER_DISPLAY>   ->  --name   (the name as people read it, e.g. "Clip Forge")
    slug      <placeholder-slug>      ->  --slug   (lowercase, hyphens: npm name, repository, file names)
    identifier <placeholder_ident>    ->  the slug with "-" as "_" (Python and JS identifiers, storage keys)
    env       <PLACEHOLDER_ENV>       ->  the identifier in upper case (environment variable prefix)

Each form is replaced in file contents and in file and folder names, then the result is checked: no
placeholder token (any case, any separator) may be left, in text, binary files or paths, the upstream and
competitor names may appear only where the leak gate allows them, and every changed `*.json`, `*.yml`/`*.yaml`
must still parse and every changed `*.js`/`*.cjs` must pass `node --check`. The display name is plain on purpose
(letters, digits, spaces, dots, hyphens): it is written into YAML and into JavaScript strings. Wherever a YAML value
holds the display name, or is a placeholder alone, the value is double-quoted, so names like True, Null or 1e5 stay
strings.

Applying needs `node` on PATH and the project's `node_modules` (for `js-yaml`): run `npm ci` first.

    python3 scripts/rename.py --name "Clip Forge" --slug clip-forge --dry-run   list what would change
    python3 scripts/rename.py --name "Clip Forge" --slug clip-forge --diff      show it as a unified diff
    python3 scripts/rename.py --name "Clip Forge" --slug clip-forge             apply, then check

Exit: 0 done and clean, 1 applied but a check failed, 2 refused (bad input or nothing to rename).
Standard library only. This file builds the placeholder from pieces so a rename does not rewrite itself.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import leak_gate

# The placeholder, in pieces: the literal never appears in this file.
_STEM = "X" + "Clip"
DISPLAY_TOKEN = _STEM + "Name"
SLUG_TOKEN = "x" + "clip-name"
IDENT_TOKEN = "x" + "clip_name"
ENV_TOKEN = "X" + "CLIP_NAME"
TOKENS = (DISPLAY_TOKEN, SLUG_TOKEN, IDENT_TOKEN, ENV_TOKEN)
# Anything that reads as the placeholder, however it was cased or separated.
LEFTOVER = re.compile(r"x" + r"clip[-_ ]?name", re.IGNORECASE)
LEFTOVER_BYTES = re.compile(rb"x" + rb"clip[-_ ]?name", re.IGNORECASE)
TOKEN_PATTERN = re.compile("|".join(re.escape(token) for token in TOKENS))
# Categories of the leak gate that a rename can cause or cure.
NAME_CATEGORIES = frozenset({"upstream_name", "competitor_mark"})

SLUG_PATTERN = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
MAX_NAME_LENGTH = 60
# 1-60 characters, starting and ending with a letter or digit: safe in a double-quoted YAML value and a JS literal.
NAME_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9 .-]{0,58}[A-Za-z0-9])?")
BINARY_SNIFF_BYTES = 8192
# Changed files that must still parse after the rename, by suffix.
JSON_SUFFIXES = frozenset({".json"})
YAML_SUFFIXES = frozenset({".yml", ".yaml"})
JS_SUFFIXES = frozenset({".js", ".cjs"})
NODE = "node"
NODE_TIMEOUT_SECONDS = 120
# Parses each YAML file named on the command line with the project's js-yaml; exit 3 when js-yaml is missing.
YAML_CHECKER = r"""
const fs = require('fs')
const [searchPaths, ...files] = process.argv.slice(1)
let yaml
try { yaml = require(require.resolve('js-yaml', { paths: JSON.parse(searchPaths) })) } catch { process.exit(3) }
let bad = 0
for (const file of files) {
  try { yaml.loadAll(fs.readFileSync(file, 'utf8')) } catch (error) {
    bad++
    console.log(`${file}: ${String(error.message).split('\n')[0]}`)
  }
}
process.exit(bad ? 1 : 0)
"""


class Refused(Exception):
    """Bad input or nothing to do; nothing was written."""


@dataclass(frozen=True)
class Names:
    display: str
    slug: str

    @property
    def ident(self) -> str:
        return self.slug.replace("-", "_")

    @property
    def env(self) -> str:
        return self.ident.upper()

    def mapping(self) -> Dict[str, str]:
        return {DISPLAY_TOKEN: self.display, SLUG_TOKEN: self.slug, IDENT_TOKEN: self.ident, ENV_TOKEN: self.env}

    def apply(self, text: str) -> Tuple[str, int]:
        mapping = self.mapping()
        return TOKEN_PATTERN.subn(lambda match: mapping[match.group(0)], text)


def validate(name: str, slug: str) -> Names:
    if not SLUG_PATTERN.fullmatch(slug) or len(slug) > MAX_NAME_LENGTH:
        raise Refused("the slug must be lowercase letters and digits joined by single hyphens, starting with a letter")
    if not NAME_PATTERN.fullmatch(name) or not re.search(r"[A-Za-z]", name):
        raise Refused("the name must be 1-60 letters, digits, spaces, dots or hyphens, with a letter, starting and"
                      " ending with a letter or digit")
    for value in (name, slug):
        if LEFTOVER.search(value):
            raise Refused("the new name may not look like the placeholder")
        if any(f.category in NAME_CATEGORIES for f in leak_gate.scan_text("name", value, 1, "content")):
            raise Refused("the new name may not contain an upstream or competitor name")
    return Names(name, slug)


@dataclass
class Plan:
    """What a rename would do: new content per file, and the path moves."""

    contents: Dict[str, str]  # relative path -> new text (only files that change)
    counts: Dict[str, int]  # relative path -> replacements
    moves: Dict[str, str]  # old relative path -> new relative path
    old_text: Dict[str, str]


def read_text(path: Path) -> Optional[str]:
    """The file's text, or None for a binary file."""
    data = path.read_bytes()
    if b"\0" in data[:BINARY_SNIFF_BYTES]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def plan(root: Path, names: Names) -> Plan:
    contents: Dict[str, str] = {}
    counts: Dict[str, int] = {}
    old_text: Dict[str, str] = {}
    moves: Dict[str, str] = {}
    files = leak_gate.list_files(root)
    for relative in files:
        text = read_text(root / relative)
        if text is not None:
            new, count = names.apply(text)
            if count:
                contents[relative], counts[relative], old_text[relative] = new, count, text
        renamed = "/".join(names.apply(part)[0] for part in relative.split("/"))
        if renamed != relative:
            moves[relative] = renamed
    targets = set(moves.values())
    existing = set(files)
    if len(targets) != len(moves) or (targets & (existing - set(moves))):
        raise Refused("two files would end up at the same path")
    return Plan(contents, counts, moves, old_text)


def apply_plan(root: Path, result: Plan) -> None:
    for relative, new in result.contents.items():
        (root / relative).write_text(new, encoding="utf-8", newline="")
    for old, new in result.moves.items():
        target = root / new
        target.parent.mkdir(parents=True, exist_ok=True)
        (root / old).rename(target)
        parent = (root / old).parent
        while parent != root and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent


def render_diff(result: Plan) -> str:
    chunks: List[str] = []
    for relative in sorted(set(result.contents) | set(result.moves)):
        new_path = result.moves.get(relative, relative)
        old = result.old_text.get(relative)
        new = result.contents.get(relative, old)
        if old is None or new is None:
            chunks.append(f"rename {relative} -> {new_path} (binary or unchanged content)\n")
            continue
        chunks.append("".join(difflib.unified_diff(
            old.splitlines(keepends=True), new.splitlines(keepends=True),
            fromfile=f"a/{relative}", tofile=f"b/{new_path}",
        )))
    return "".join(chunks)


def render_dry_run(result: Plan) -> str:
    lines = [f"{path}: {count} replacement(s)" for path, count in sorted(result.counts.items())]
    lines += [f"rename {old} -> {new}" for old, new in sorted(result.moves.items())]
    total = sum(result.counts.values())
    lines.append(f"{len(result.counts)} file(s) with {total} replacement(s), {len(result.moves)} path(s) renamed")
    return "\n".join(lines)


def leftovers(root: Path) -> List[str]:
    """Problems left in the tree after a rename: placeholder tokens, and upstream or competitor names."""
    problems: List[str] = []
    for relative in leak_gate.list_files(root):
        if LEFTOVER.search(relative):
            problems.append(f"{relative}: placeholder in the file name")
        data = (root / relative).read_bytes()
        for number, line in enumerate(data.splitlines(), start=1):
            if LEFTOVER_BYTES.search(line):
                problems.append(f"{relative}:{number}: placeholder left in the content")
                break
    for finding in leak_gate.scan_tree(root):
        if finding.category in NAME_CATEGORIES:
            problems.append(finding.render())
    return problems


def changed_paths(result: Plan) -> List[str]:
    """Where each file whose content or path the rename changes ends up."""
    return sorted({result.moves.get(path, path) for path in (*result.contents, *result.moves)})


def _module_search_paths(root: Path) -> str:
    """Where the checks look for js-yaml: the renamed tree, then the checkout this script came from."""
    return json.dumps([str(root), str(Path(__file__).resolve().parent.parent)])


def _node(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([NODE, *args], cwd=str(root), capture_output=True, text=True, timeout=NODE_TIMEOUT_SECONDS)


def check_tools(root: Path, paths: Iterable[str]) -> None:
    """Refuse before writing anything when the checks after the rename could not run."""
    suffixes = {Path(path).suffix for path in paths}
    if not suffixes & (YAML_SUFFIXES | JS_SUFFIXES):
        return
    if shutil.which(NODE) is None:
        raise Refused("node is not on PATH, so the renamed JavaScript and YAML files could not be checked")
    if suffixes & YAML_SUFFIXES:
        try:
            ready = _node(root, "-e", YAML_CHECKER, _module_search_paths(root)).returncode == 0
        except (OSError, subprocess.TimeoutExpired) as error:
            raise Refused(f"node could not run the YAML check: {error}") from None
        if not ready:
            raise Refused("js-yaml was not found: run npm ci first, so the renamed YAML files can be checked")


def syntax_problems(root: Path, paths: Iterable[str]) -> List[str]:
    """Changed JSON and YAML files that no longer parse, and changed JavaScript files `node --check` rejects."""
    problems: List[str] = []
    yaml_files: List[str] = []
    try:
        for relative in paths:
            suffix = Path(relative).suffix
            if suffix in JSON_SUFFIXES:
                try:
                    json.loads((root / relative).read_text(encoding="utf-8"))
                except ValueError as error:
                    problems.append(f"{relative}: JSON no longer parses after the rename: {error}")
            elif suffix in YAML_SUFFIXES:
                yaml_files.append(relative)
            elif suffix in JS_SUFFIXES:
                checked = _node(root, "--check", relative)
                if checked.returncode != 0:
                    reason = next((line for line in checked.stderr.splitlines() if "Error" in line), "syntax error")
                    problems.append(f"{relative}: node --check fails after the rename: {reason.strip()}")
        if yaml_files:
            checked = _node(root, "-e", YAML_CHECKER, _module_search_paths(root), *yaml_files)
            failures = [line for line in checked.stdout.splitlines() if line.strip()]
            problems.extend(f"{line} (YAML no longer parses after the rename)" for line in failures)
            if checked.returncode != 0 and not failures:
                problems.append(f"the YAML check could not run (node exit {checked.returncode}); YAML files not checked")
    except (OSError, subprocess.TimeoutExpired) as error:
        problems.append(f"the syntax check could not finish: {error}")
    return problems


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Rename the placeholder product name to the real one.")
    parser.add_argument("--name", required=True, help='display name, e.g. "Clip Forge"')
    parser.add_argument("--slug", required=True, help="lowercase slug, e.g. clip-forge")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="list the changes, write nothing")
    mode.add_argument("--diff", action="store_true", help="print the changes as a unified diff, write nothing")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        names = validate(args.name, args.slug)
        root = args.root.resolve()
        if not root.is_dir():
            raise Refused(f"{root} is not a directory")
        result = plan(root, names)
        if not result.counts and not result.moves:
            raise Refused("no placeholder found: already renamed, or the wrong folder")
        if not (args.dry_run or args.diff):
            check_tools(root, changed_paths(result))
    except Refused as refusal:
        print(f"rename refused: {refusal}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(render_dry_run(result))
        return 0
    if args.diff:
        print(render_diff(result), end="")
        return 0
    apply_plan(root, result)
    print(render_dry_run(result))
    problems = leftovers(root) + syntax_problems(root, changed_paths(result))
    for problem in problems:
        print(problem)
    if problems:
        print(f"rename applied but {len(problems)} check(s) failed", file=sys.stderr)
        return 1
    print("rename applied; no placeholder left; no upstream or competitor name outside the allowlist; changed"
          " JSON, YAML and JavaScript files still parse")
    return 0


if __name__ == "__main__":
    sys.exit(main())
