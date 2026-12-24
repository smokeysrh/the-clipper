# Releasing The Clipper

The Clipper v1 ships as **source only**: the repository is the release. There are no signed installers, no update feed and no download site. Anyone builds it from a checkout, as the README describes. This page covers what a maintainer checks before tagging, and what changes if you ever publish binaries.

## Before you tag

1. Run the checks: `npm run typecheck`, `npm run lint`, `npm test`, `npm run build`, and the engine tests (`engine/.venv/bin/python -m pytest -q engine/tests`).
2. Run the leak gate on the tree and on the export, with the private-terms file the maintainer keeps outside the repository (one regex per line for the names, internal tools and id formats that must never ship; it is never committed): `python3 scripts/leak_gate.py --private-terms <file>`, then `python3 scripts/export_public_draft.py --private-terms <file> <new empty folder>` (it scans exactly the manifest entries in the export, and refuses any binary file not listed with its SHA-256 in `scripts/public-binaries.txt`). `THE_CLIPPER_LEAK_TERMS=<file>` works instead of the flag. A run without the file prints a warning and checks only the generic rules, which is not a release check. The gate matches known key shapes, not every random value: read configuration files and examples yourself. Add a new file to `scripts/public-draft-manifest.txt` only after reading it (`python3 scripts/export_public_draft.py --write-manifest` rewrites the list from git; review the diff), and a new or changed binary file only after opening it (`--write-binaries`, then review the diff).
3. Check the history before the first push: `python3 scripts/leak_gate.py --private-terms <file> --history HEAD --base <last commit of the upstream history> --patches`.
4. Make sure `package.json` has the version you are tagging, then create an annotated `vX.Y.Z` tag on the reviewed commit. Never move or reuse a tag; a fix gets a new version.

## Runtime reproduction

macOS: `bash scripts/prepare-resources.sh arm64` on Apple silicon, or `x64` on Intel. This builds LGPL FFmpeg and stages its caption libraries and licenses.

Windows/Linux x64: `python scripts/release/stage-runtime.py` from a clean checkout. Windows requires Visual C++ build tools for the relocatable yt-dlp launcher. Linux requires `patchelf`. Python and FFmpeg downloads are pinned by SHA-256 in `scripts/release/runtime-lock.json`. An HTTPS mirror may be selected with `THE_CLIPPER_FFMPEG_MIRROR`, preserving the same digest checks.

Then run `npm ci`, the tests, `npm run build`, and electron-builder for the native target (`npm run dist:linux-x64`, `dist:mac`, `dist:win`). Packages are unsigned: `electron-builder.yml` has no signing identity.

`scripts/release/verify-runtime.py <packaged-resources-directory>` copies resources to a path containing spaces and tests the shipped Python, FFmpeg, framing model, captions, speed, audio and downloader without relying on the checkout. `scripts/release/collect-artifacts.cjs` rejects missing platforms, mismatched versions and altered artifacts.

## If you publish binaries

Binaries bring duties that a source repository does not have:

- **FFmpeg and its libraries are LGPL.** Publish the corresponding source for the exact build you ship (or a written offer), and keep the notices in `THIRD_PARTY_NOTICES.md`. A link to upstream build recipes is not that distribution.
- **`mutagen` (pulled in by yt-dlp) is GPL-2.0-or-later.** A bundled Python environment needs its source as well.
- **NVIDIA CUDA wheels are proprietary.** Never bundle them; the local-Whisper setup script downloads them on the user's machine.
- **Signing and updates are yours to set up.** Put your own identity in `electron-builder.yml` (`mac.identity`, `win.signtoolOptions`), set `MAC_TEAM_ID` in `src/main/auto-updater.ts`, publish an update feed, and only then change `AUTO_UPDATE_ENABLED` in `src/shared/updates.ts`. Test a real signed update from the first installed version to the next before claiming update support.
- **Turn update signature checks back on.** `electron-builder.yml` sets `win.verifyUpdateCodeSignature: false` only because v1 signs nothing and has no update feed; set it to `true` when you sign Windows builds.
- Keep the licence files with every copy: `LICENSE`, `engine/LICENSE`, `THIRD_PARTY_NOTICES.md`, `engine/THIRD_PARTY_NOTICES.md`, and the font and model licences under `engine/assets`.
