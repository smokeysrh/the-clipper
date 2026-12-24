# The Clipper: guide for your agent

This repository is The Clipper, free and MIT licensed, in two parts that share one clipping engine:

- the desktop clip app at the root: an Electron app with a Python engine (`engine/`, `bridge/`). Detail: `docs/APP.md`.
- `shorts/`: a pipeline that turns finished stream recordings into short vertical videos and holds every one for a
  person to approve. Its own guide is `shorts/AGENTS.md`; read it before you touch that folder.

You (the agent) install it, check each step and report each result to the human. The human decides what is posted.

## Ask the human first

- Which part do they want: the desktop app, the pipeline in `shorts/`, or both? The pipeline needs Linux with a systemd user
  session. The app runs from source on Linux and macOS; Windows is experimental.
- May you install system packages (`sudo apt-get ...`)?
- The app: do they have an OpenRouter account? Live app jobs need their OpenRouter key; the tests do not.
- The pipeline: the questions in `shorts/AGENTS.md` ("Ask the human first"): where the recordings are, which
  platforms, which AI command line (Claude Code or Codex, installed and signed in by them), the writer, the look, the
  sounds, and whether to post through Zernio.
- Do they have an NVIDIA GPU? Local speech-to-text uses it when the driver is there; without one it runs on the CPU,
  slower.

## Keys

Never ask for a key or password in chat, and never print, log or commit one.

- The app: the human pastes the OpenRouter key (and, if they want posting, the Zernio key) into the app's setup card or
  Settings. The app keeps keys in the operating system's secure storage.
- The pipeline: keys live in the env file next to `shorts/config.json` (`shorts/.env`, mode 0600, or the file
  `SHORTS_ENV_FILE` names). The human types them in, or runs `python3 shorts/connect.py` for the Zernio key. The file is
  ignored by git.

## Install, in this order

Run from the repository root (Linux shown; macOS and Windows notes are in `docs/APP.md`). After each step, run its
check and report what it printed.

1. System tools: git, Python 3.12 with venv, FFmpeg with the `ass` and `drawtext` filters, Node.js 22 with npm.
   Ubuntu 24.04:

       sudo apt-get update
       sudo apt-get install -y git curl ca-certificates python3.12 python3.12-venv ffmpeg

   Ubuntu's own Node.js is too old: install Node.js 22 from https://nodejs.org (or NodeSource's `node_22.x` apt
   repository, or nvm).

   Check: `python3.12 --version` (3.12.x), `node --version` (v22.x),
   `ffmpeg -hide_banner -filters | grep -wE 'ass|drawtext'` (two lines).

2. The engine's Python (`engine/.venv`, used by the app and by `shorts/`):

       python3.12 -m venv engine/.venv
       engine/.venv/bin/pip install --require-hashes -r engine/requirements.lock
       engine/.venv/bin/pip install pytest

   Check: `engine/.venv/bin/python -m pytest -q engine/tests` passes (a few skipped tests are normal: they need a
   GPU, a staged `engine-bin/` or an optional font).

3. The desktop app:

       npm ci

   Check: `npm run typecheck`, `npm run lint`, `npm test` and `npm run build` each exit 0. On a desktop session
   `npm run dev` starts the app; it then asks for the OpenRouter key (the human pastes it).

4. Local speech-to-text (the pipeline transcribes every recording with it):

       bash scripts/setup-local-whisper.sh

   It makes `~/.local/share/the-clipper/whisper-venv` and downloads the `large-v3-turbo` speech model (about 1.6 GB).
   Check: its last line is `Local Whisper is ready: …/whisper-venv/bin/python`.

5. The pipeline: go to `shorts/` and follow `shorts/AGENTS.md` from "Install and check" (config with the
   human, the checks, the daily run). Its tests:

       cd shorts && python3 -B -m unittest discover -s tests

   Check: `OK` at the end (a few skipped tests are normal; they need a real recording share). They make no network or
   model call.

If a step fails, read the message, fix that step and run its check again before going on. Report anything you could
not make pass.

## Where things are

| Path | What |
|---|---|
| `src/`, `bridge/`, `engine/` | The app, its worker protocol and the clipping engine (`docs/ARCHITECTURE.md`) |
| `shorts/` | The pipeline (`shorts/AGENTS.md`) |
| `docs/` | App detail (`docs/APP.md`), engine features, releasing (`docs/RELEASING.md`) |
| `scripts/` | Build, release and leak-gate helpers |
