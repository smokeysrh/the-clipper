#!/usr/bin/env python3
"""Export the reviewed public source snapshot into a NEW directory, then run the leak gate on it.

    python3 scripts/export_public_draft.py --private-terms PATH /path/to/new-draft-directory
    python3 scripts/export_public_draft.py --write-manifest     rewrite the manifest from `git ls-files`
    python3 scripts/export_public_draft.py --write-binaries     rewrite the binary allowlist from the manifest

Only files named in scripts/public-draft-manifest.txt (one relative path per line) are copied. The export
refuses unreviewed files and symlinks in the source directories, blocked file types (keys, databases,
logs, dumps, `.env*` except `.env.example`), a destination inside the source checkout, and any binary file
whose path and SHA-256 are not listed in scripts/public-binaries.txt (the gate cannot read a binary, so a
person reviewed each one; a changed icon needs a new review). After the copy the leak gate scans exactly the
manifest entries in the draft; a finding exits 1 and the draft must not be published.

A release run must pass the private-terms file kept outside the repository (`--private-terms PATH`, or the
THE_CLIPPER_LEAK_TERMS environment variable); without it the gate warns and checks the generic rules only.
Add a file to the manifest only after reviewing its contents and rights.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional

import leak_gate

MANIFEST = "scripts/public-draft-manifest.txt"
BINARIES = "scripts/public-binaries.txt"
SCANNED_DIRS = (".github", "bridge", "build", "docs", "engine", "resources", "scripts", "shorts", "src", "tests")
GENERATED_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv"})
GENERATED_FILES = frozenset({".DS_Store"})
BLOCKED_NAMES = frozenset({".npmrc", ".pypirc", "id_rsa", "id_ed25519"})
BLOCKED_SUFFIXES = frozenset({".pem", ".p8", ".p12", ".key", ".db", ".sqlite", ".sqlite3", ".dump", ".dmp", ".har",
                              ".token", ".secret", ".credentials", ".log"})
ALLOWED_ENV_FILE = ".env.example"
# Root files and folders that are build output or local state, never part of the snapshot.
LOCAL_ROOT_ENTRIES = frozenset({".git", "node_modules", "out", "dist", "engine-venv", "engine-bin", ".venv"})
HEADER = (
    "# Exact files reviewed for the public source snapshot.\n"
    "# Add new source or test files only after reviewing their contents and rights.\n"
    "# Rewrite with: python3 scripts/export_public_draft.py --write-manifest\n\n"
)
BINARIES_HEADER = (
    "# Binary files reviewed for the public source snapshot: SHA-256, two spaces, path (sha256sum format).\n"
    "# The leak gate cannot read these, so each one was opened and checked by a person. The export refuses any\n"
    "# other binary file, or these paths with other bytes. Rewrite with:\n"
    "# python3 scripts/export_public_draft.py --write-binaries  (then review every changed line)\n\n"
)
BINARY_LINE = re.compile(r"([0-9a-f]{64})  (\S.*)")


class ExportRefused(Exception):
    """The export stopped before writing anything, with a one-line reason."""


def read_manifest(source: Path) -> list[str]:
    path = source / MANIFEST
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ExportRefused("the review manifest is missing or is a symlink")
    entries: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        relative = Path(line)
        if relative.is_absolute() or any(part in (".", "..") for part in relative.parts):
            raise ExportRefused("the review manifest has an invalid entry")
        if (any((part.startswith(".env") and part != ALLOWED_ENV_FILE) or part == ".git" or part in BLOCKED_NAMES
                for part in relative.parts) or relative.suffix.lower() in BLOCKED_SUFFIXES):
            raise ExportRefused("the review manifest includes a blocked file type")
        if line in entries:
            raise ExportRefused("the review manifest has a duplicate entry")
        entries.append(line)
    if not entries:
        raise ExportRefused("the review manifest has no entries")
    return entries


def read_binaries(source: Path) -> Dict[str, str]:
    """Reviewed binary files: path -> SHA-256."""
    path = source / BINARIES
    if path.is_symlink() or not path.is_file():
        raise ExportRefused("the binary allowlist is missing or is a symlink")
    listed: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        match = BINARY_LINE.fullmatch(line)
        if not match or match.group(2) in listed:
            raise ExportRefused("the binary allowlist has an invalid or duplicate line")
        listed[match.group(2)] = match.group(1)
    return listed


def binary_digests(source: Path, entries: Iterable[str]) -> Dict[str, str]:
    """The manifest entries the leak gate cannot read as text, with their SHA-256."""
    digests: Dict[str, str] = {}
    for relative in entries:
        data = (source / relative).read_bytes()
        if leak_gate.is_binary(data):
            digests[relative] = hashlib.sha256(data).hexdigest()
    return digests


def check_binaries(source: Path, entries: Iterable[str]) -> None:
    listed = read_binaries(source)
    for relative, digest in binary_digests(source, entries).items():
        if listed.get(relative) != digest:
            raise ExportRefused(f"a binary file is not in {BINARIES} with these exact bytes: {relative}")


def check_listed_files(source: Path, entries: Iterable[str]) -> None:
    for relative in entries:
        current = source
        for part in Path(relative).parts:
            current = current / part
            if current.is_symlink():
                raise ExportRefused("a reviewed source path contains a symlink")
        if not current.is_file() or not stat.S_ISREG(current.stat().st_mode):
            raise ExportRefused("a reviewed source file is missing or not regular")


def check_unreviewed_files(source: Path, entries: set[str]) -> None:
    for directory in SCANNED_DIRS:
        root = source / directory
        if root.is_symlink() or not root.is_dir():
            raise ExportRefused("a reviewed source directory is missing or is a symlink")
        for current, directories, files in os.walk(root, followlinks=False):
            directories[:] = [d for d in directories if d not in GENERATED_DIRS]
            for child in directories:
                if (Path(current) / child).is_symlink():
                    raise ExportRefused("a scanned source directory contains a symlink")
            for child in files:
                item = Path(current) / child
                if item.is_symlink():
                    raise ExportRefused("a scanned source directory contains a symlink")
                if child in GENERATED_FILES or child.endswith(".pyc"):
                    continue
                if item.relative_to(source).as_posix() not in entries:
                    raise ExportRefused("a scanned source directory contains an unreviewed file")
    for item in sorted(source.iterdir()):
        if (item.name in LOCAL_ROOT_ENTRIES or item.name in SCANNED_DIRS or item.name in GENERATED_FILES
                or item.name in GENERATED_DIRS):
            continue
        if item.is_symlink() or not item.is_file():
            raise ExportRefused("the source root contains an unreviewed folder or symlink")
        if item.name not in entries:
            raise ExportRefused("the source root contains an unreviewed file")


def check_destination(source: Path, requested: Path) -> Path:
    destination = requested.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise ExportRefused("choose a new destination path")
    resolved = destination.resolve(strict=False)
    try:
        parent = resolved.parent.resolve(strict=True)
    except FileNotFoundError:
        raise ExportRefused("the destination's parent folder must already exist") from None
    if resolved == source or source in resolved.parents:
        raise ExportRefused("choose a destination outside the source checkout")
    if parent == Path("/"):
        raise ExportRefused("choose a dedicated parent directory for the draft")
    return resolved


def export(source: Path, requested_destination: Path) -> tuple[Path, list[str]]:
    """Copy the manifest entries into a new directory; returns it and the entries copied."""
    source = source.resolve(strict=True)
    destination = check_destination(source, requested_destination)
    entries = read_manifest(source)
    check_listed_files(source, entries)
    check_unreviewed_files(source, set(entries))
    check_binaries(source, entries)
    destination.mkdir()
    for relative in sorted(entries):
        output = destination / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, output, follow_symlinks=False)
    return destination, entries


def write_manifest(source: Path) -> int:
    """Rewrite the manifest from the files git tracks (reviewed by reading the diff)."""
    tracked = subprocess.run(
        ["git", "-C", str(source), "ls-files", "-z"], check=True, capture_output=True,
    ).stdout.decode("utf-8").split("\0")
    entries = sorted(name for name in tracked if name and name != MANIFEST and (source / name).is_file())
    entries.append(MANIFEST)
    (source / MANIFEST).write_text(HEADER + "\n".join(sorted(entries)) + "\n", encoding="utf-8")
    return len(entries)


def write_binaries(source: Path) -> int:
    """Rewrite the binary allowlist from the manifest's binary files (review every changed line)."""
    digests = binary_digests(source, read_manifest(source))
    lines = [f"{digest}  {relative}" for relative, digest in sorted(digests.items())]
    (source / BINARIES).write_text(BINARIES_HEADER + "".join(line + "\n" for line in lines), encoding="utf-8")
    return len(lines)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("destination", nargs="?", type=Path, help="a new directory outside this checkout")
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent.parent, help=argparse.SUPPRESS)
    parser.add_argument("--private-terms", type=Path, metavar="PATH",
                        help=f"the leak gate's private-terms file (default: ${leak_gate.PRIVATE_TERMS_ENV})")
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--write-binaries", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.write_manifest:
            print(f"manifest written: {write_manifest(args.source.resolve())} entries")
            return 0
        if args.write_binaries:
            print(f"binary allowlist written: {write_binaries(args.source.resolve())} files")
            return 0
        if args.destination is None:
            parser.error("pass a new draft directory")
        try:
            rules = leak_gate.gate_rules(leak_gate.private_terms_path(args.private_terms))
        except leak_gate.TermsError as error:
            raise ExportRefused(str(error)) from None
        draft, entries = export(args.source, args.destination)
    except ExportRefused as refusal:
        print(f"Public draft export refused: {refusal}", file=sys.stderr)
        return 2
    findings = [finding for relative in sorted(entries) for finding in leak_gate.scan_file(draft, relative, rules)]
    for finding in findings:
        print(finding.render())
    if findings:
        print(f"Public draft at {draft} FAILED the leak gate ({len(findings)} finding(s)): do not publish it.",
              file=sys.stderr)
        return 1
    print(f"Reviewable source draft created at {draft}; the leak gate is clean.")
    print("Review ownership, dependency rights and secret-scan results before publishing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
