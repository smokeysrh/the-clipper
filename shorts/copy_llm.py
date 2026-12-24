"""The copy call: one batched request for the Shorts' titles and post text. Two ways to answer it.

`bare` (the default). clip_job.py runs this file inside the engine venv with a clean environment, and it makes one
call through the engine's cli_llm: plain Claude Code or Codex CLI, nothing else needed:

    env -i HOME=... PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\\\
        PYTHONPATH=<engine checkout>/engine <engine checkout>/engine/.venv/bin/python copy_llm.py < request.json

stdin:  {"cliPath": "<the Claude Code or Codex CLI, or the clip job's wrapper around it>",
         "backend": "claude-cli" | "codex-cli",              # optional, default claude-cli
         "model": "<model name the CLI understands>",
         "payload": <chat payload with response_format and reasoning.effort>}
        (`claudePath` is accepted as the old name of `cliPath`)
stdout: {"content": "<JSON text>", "model": "<model that answered>", "usage": {...}}
        or {"error": "<the engine's fixed safe message>", "reason": "<cli_* code>"} with exit 1
        or {"error": "<what is wrong with the request>", "reason": "bad_request"} with exit 2.

`command`. `copy.command` in the config names an external writer program: any program that reads one JSON request on
stdin and writes one JSON reply on stdout (a paid writing persona, a script of your own, a different model). The job
calls `run_external_writer` below, from its own Python, and it needs neither the engine nor a model CLI.

  request (JSON on stdin):
    {"version": 1,
     "system": "<the built-in rules text: every limit the checks enforce, in words>",
     "prompt": "<the shorts and the stream title, as the bare engine would send them; data is fenced>",
     "frames": {"<short key>": ["/abs/path/frame.jpg", ...]},   # stills from each short; the prompt's frame lines name them
     "schema": {<JSON schema of the reply>}}
  reply (JSON on stdout, exit 0): the same object the bare engine's model answers with:
    {"shorts": [{"key": "<short key>", "candidates": [{"title": "..."}], "awayPremise": false, "clipType": "<type>",
                 "alsoBusiness": false, "youtube": {"description": "...", "hashtags": ["#..."], "pinnedComment": "..."},
                 "tiktok": {"hook": "...", "question": "...", "hashtags": ["#..."]}, "hookSeconds": 8.5}]}
    (plus `cover_mode`, `bleeps`, `effects` and `emoji` per short when the request's schema has them). One entry for
    every short in the request, keyed by the request's own keys. The same checks run on a command's words as on the
    bare engine's, and a failing short is sent back with what failed in the next request's prompt (up to 3 tries).
  A writer that cannot start, runs past `timeout_s`, exits non-zero, prints something that is not one JSON object or
  has no `shorts` list stops the copy step with a plain-English message and the clip is held; nothing it printed on
  stderr is ever quoted beyond its last line.
"""

import json
import os
import shlex
import subprocess
import sys

sys.dont_write_bytecode = True

BACKENDS = ("claude-cli", "codex-cli")
DEFAULT_BACKEND = "claude-cli"
EXTERNAL_REQUEST_VERSION = 1
STDERR_QUOTE_CHARS = 300  # how much of a writer's last stderr line a message may quote


class WriterError(Exception):
    """The external writer could not give a usable reply. The message is plain English, safe to show."""


def settings_for(request: dict):
    """Engine settings for one call. Raises ValueError, in plain English, for a request that cannot be run."""
    from clip_engine.config import Settings  # the engine, via PYTHONPATH; imported here so the job's own Python can import this file

    backend = request.get("backend") or DEFAULT_BACKEND
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(BACKENDS)}, not {backend!r}")
    cli_path = request.get("cliPath") or request.get("claudePath")
    if not isinstance(cli_path, str) or not cli_path.strip():
        raise ValueError("cliPath is missing: say where the Claude Code or Codex CLI is")
    if not isinstance(request.get("model"), str) or not request["model"].strip():
        raise ValueError("model is missing")
    if backend == "claude-cli":
        return Settings(llm_backend=backend, llm_cli_model=request["model"], claude_cli_path=cli_path)
    return Settings(llm_backend=backend, llm_cli_model=request["model"], codex_cli_path=cli_path)


def last_line(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1][:STDERR_QUOTE_CHARS] if lines else ""


def run_external_writer(command: str, request: dict, timeout_s: int) -> dict:
    """Run the configured writer program on one copy request and return its reply (the object with a `shorts` list).

    `command` is split like a shell line (quotes work) but is never run through a shell. The writer gets `request` as
    JSON on stdin and a clean environment (PATH, HOME, LANG only). Raises WriterError, in plain English, when the
    command is empty or cannot be started, times out, exits non-zero, or does not print one JSON object with a `shorts`
    list of objects each carrying a text `key`. It checks the shape only: whether the words pass is the copy checks' job.
    """
    try:
        argv = shlex.split(command or "")
    except ValueError:
        raise WriterError("copy.command can't be read: check its quotes") from None
    if not argv:
        raise WriterError("copy.engine is \"command\" but copy.command is empty: name the writer program in copy.command")
    try:
        body = json.dumps(request, ensure_ascii=False)
    except (TypeError, ValueError):
        raise WriterError("the copy request could not be written as JSON (a bug in the clip job, not in your writer)") from None
    env = {name: os.environ[name] for name in ("PATH", "HOME", "LANG") if name in os.environ}
    env.setdefault("PATH", "/usr/bin:/bin")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        done = subprocess.run(argv, input=body, env=env, capture_output=True, text=True, timeout=timeout_s)
    except FileNotFoundError:
        raise WriterError(f"the copy writer {argv[0]!r} was not found: check copy.command") from None
    except PermissionError:
        raise WriterError(f"the copy writer {argv[0]!r} can't be run (permission denied): check copy.command") from None
    except subprocess.TimeoutExpired:
        raise WriterError(f"the copy writer {argv[0]!r} did not answer within {timeout_s} seconds") from None
    except OSError as error:
        raise WriterError(f"the copy writer {argv[0]!r} could not be started ({type(error).__name__})") from None
    if done.returncode != 0:
        said = last_line(done.stderr)
        raise WriterError(f"the copy writer {argv[0]!r} stopped with exit {done.returncode}" + (f": {said}" if said else ""))
    try:
        reply = json.loads(done.stdout)
    except ValueError:
        raise WriterError(f"the copy writer {argv[0]!r} did not print one JSON object") from None
    shorts = reply.get("shorts") if isinstance(reply, dict) else None
    if not isinstance(shorts, list):
        raise WriterError(f"the copy writer {argv[0]!r} printed JSON without a \"shorts\" list")
    for item in shorts:
        if not isinstance(item, dict) or not isinstance(item.get("key"), str):
            raise WriterError(f"the copy writer {argv[0]!r} printed a \"shorts\" entry that is not an object with a text \"key\"")
    return reply


def main() -> int:
    import asyncio

    from clip_engine.services.cli_llm import cli_chat_completion  # the engine, via PYTHONPATH
    from clip_engine.services.openrouter import OpenRouterError, message_text

    request = json.load(sys.stdin)
    try:
        settings = settings_for(request)
    except ValueError as error:
        json.dump({"error": str(error), "reason": "bad_request"}, sys.stdout)
        return 2
    try:
        body, usage = asyncio.run(cli_chat_completion(settings, request["payload"]))
    except OpenRouterError as error:  # CliLlmError: fixed messages that never echo CLI output
        json.dump({"error": str(error), "reason": getattr(error, "reason", "cli_failed")}, sys.stdout)
        return 1
    content, finish = message_text(body)
    json.dump({"content": content, "model": body.get("model"), "finish": finish, "usage": usage}, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
