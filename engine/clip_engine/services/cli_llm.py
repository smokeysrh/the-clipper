"""
Subscription CLI backends for the planner and layout-vision calls.

`cli_chat_completion` honours the same contract as
`openrouter.chat_completion`: it takes an OpenRouter-shaped chat payload and
returns `(response_json, usage)` or raises `OpenRouterError` with `retryable`
set for transient failures. Behind it the unmodified official `claude` or
`codex` binary runs in headless mode as a child process.

Compliance boundaries (do not weaken):
  * Only the official binaries are spawned; nothing here reads, copies or
    forwards their credentials, and no provider endpoint is called directly.
  * The child gets an allow-listed environment. API-key variables are not
    passed, so the CLI can only use its own signed-in subscription session.
  * Images are written to a private per-call directory. Claude may read only
    that directory (a scoped Read rule); Codex receives the images as
    attachments and runs in a read-only sandbox.
  * At most `llm_cli_max_concurrency` CLI processes run at once.
"""

import asyncio
import base64
import json
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Any, Optional

from clip_engine.services.openrouter import OpenRouterError
from clip_engine.services.process_tree import terminate_process

logger = logging.getLogger(__name__)

BACKEND_CLAUDE = "claude-cli"
BACKEND_CODEX = "codex-cli"

# Environment variables the CLI child may inherit. Provider API keys are left
# out on purpose: the subscription session is the only credential in play.
CHILD_ENV_ALLOWLIST = (
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "TMPDIR",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY",
    "https_proxy", "http_proxy", "no_proxy",
)

MAX_CLI_OUTPUT_BYTES = 16 * 1024 * 1024
# Claude Code's output ceiling for claude-opus-5-5: its own model table says
# {default 64000, upper 128000}, and a real call with CLAUDE_CODE_MAX_OUTPUT_TOKENS=1000000
# logged "Capped from 1000000 to 128000" and succeeded. Reasoning tokens
# count against it, so a long planning call at max effort needs the whole budget.
CLAUDE_MAX_OUTPUT_TOKENS = 128000
# Claude Code's own wording when a reply runs into the cap; the number is the cap in force.
_OUTPUT_LIMIT_PATTERN = re.compile(r"exceeded the (\d+) output token maximum", re.IGNORECASE)
# How much of a failed CLI's stderr feeds the error classifier.
STDERR_CLASSIFY_BYTES = 4096

IMAGE_EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "image/gif": ".gif"}

_USAGE_LIMIT_MARKERS = ("usage limit", "limit reached", "out of extra usage", "quota")
_AUTH_MARKERS = (
    "not logged in", "please run /login", "invalid api key", "authentication",
    "unauthorized", "not signed in", "log in", "login required",
)
_TRANSIENT_MARKERS = ("overloaded", "rate limit", "try again", "temporarily", "timeout", "econnreset", "503", "529")
_TRANSIENT_STATUSES = {408, 429, 500, 502, 503, 504, 529}
_AUTH_STATUSES = {401, 403}

_semaphore: Optional[asyncio.Semaphore] = None
_semaphore_loop: Optional[asyncio.AbstractEventLoop] = None


class CliLlmError(OpenRouterError):
    """A CLI backend call failed. `retryable` marks transient failures.

    `reason` is a stable code (cli_not_found, cli_auth, cli_usage_limit,
    cli_model, cli_transient, cli_timeout, cli_invalid_output, cli_output_limit,
    cli_failed)
    that the outward-facing error policy maps to a fixed message.
    """

    def __init__(self, message: str, retryable: bool = False, reason: str = "cli_failed"):
        super().__init__(message, retryable=retryable)
        self.reason = reason


@dataclass
class PreparedCall:
    """A chat payload flattened for a CLI: prompt text plus image files."""

    system: str
    prompt: str
    images: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Schema validation (the CLI contract: structured output must still validate)
# ---------------------------------------------------------------------------

def validate_against_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Check `value` against the JSON-Schema subset the engine's schemas use.

    Supports type, properties, required, additionalProperties, items and enum.
    Returns human-readable problems; an empty list means valid.
    """
    problems: list[str] = []
    expected = schema.get("type")
    if expected is not None and not _type_matches(value, expected):
        return [f"{path}: expected {expected}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{path}: value not in enum")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                problems.append(f"{path}.{name}: missing required property")
        for name, child in value.items():
            if name in properties:
                problems.extend(validate_against_schema(child, properties[name], f"{path}.{name}"))
            elif schema.get("additionalProperties") is False:
                problems.append(f"{path}.{name}: unexpected property")
    elif isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            problems.extend(validate_against_schema(item, schema["items"], f"{path}[{index}]"))
            if len(problems) >= 10:
                break
    return problems[:10]


def _type_matches(value: Any, expected: Any) -> bool:
    names = expected if isinstance(expected, list) else [expected]
    for name in names:
        if name == "object" and isinstance(value, dict):
            return True
        if name == "array" and isinstance(value, list):
            return True
        if name == "string" and isinstance(value, str):
            return True
        if name == "boolean" and isinstance(value, bool):
            return True
        if name == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if name == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if name == "null" and value is None:
            return True
    return False


# ---------------------------------------------------------------------------
# Payload preparation
# ---------------------------------------------------------------------------

def _decode_data_url(url: str) -> Optional[tuple[str, bytes]]:
    if not url.startswith("data:") or ";base64," not in url:
        return None
    header, _, data = url.partition(";base64,")
    mime = header[len("data:"):].lower()
    if mime not in IMAGE_EXTENSIONS:
        return None
    try:
        return mime, base64.b64decode(data, validate=True)
    except (ValueError, TypeError):
        return None


def prepare_call(payload: dict[str, Any], image_dir: str, backend: str) -> PreparedCall:
    """Flatten OpenRouter-style messages into a prompt and image files.

    Images arrive as base64 data URLs. They are written under `image_dir`;
    the prompt refers to them by file name. Remote image URLs are never
    fetched, because the CLI must only see what the engine itself produced.
    """
    system_parts: list[str] = []
    prompt_parts: list[str] = []
    images: list[str] = []

    def add_image(url: str) -> str:
        decoded = _decode_data_url(url)
        if decoded is None:
            raise CliLlmError("The CLI backend only accepts embedded image data", retryable=False)
        mime, data = decoded
        name = f"frame_{len(images) + 1:03d}{IMAGE_EXTENSIONS[mime]}"
        path = os.path.join(image_dir, name)
        with open(path, "wb") as handle:
            handle.write(data)
        images.append(path)
        if backend == BACKEND_CODEX:
            return f"[attached image {len(images)}]"
        return f"[image file: {name}]"

    for message in payload.get("messages") or []:
        role = message.get("role")
        content = message.get("content")
        pieces: list[str] = []
        if isinstance(content, str):
            pieces.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    pieces.append(str(part.get("text", "")))
                elif part.get("type") == "image_url":
                    pieces.append(add_image(str((part.get("image_url") or {}).get("url", ""))))
        text = "\n".join(pieces)
        if role == "system":
            system_parts.append(text)
        else:
            prompt_parts.append(text)

    prompt = "\n\n".join(p for p in prompt_parts if p)
    if images and backend == BACKEND_CLAUDE:
        prompt += (
            "\n\nThe image files named above are in your working directory. "
            "Use the Read tool to view every one of them before you answer."
        )
    prompt += "\n\nReply with only the JSON object that matches the required schema."
    return PreparedCall(system="\n\n".join(p for p in system_parts if p), prompt=prompt, images=images)


def response_schema(payload: dict[str, Any]) -> Optional[dict[str, Any]]:
    fmt = payload.get("response_format") or {}
    schema = (fmt.get("json_schema") or {}).get("schema")
    return schema if isinstance(schema, dict) else None


def _effort_for_claude(effort: Optional[str], model: str) -> Optional[str]:
    if not effort or "haiku" in model.lower():
        return None
    return {"none": "low", "minimal": "low"}.get(effort, effort)


def _effort_for_codex(effort: Optional[str]) -> Optional[str]:
    if not effort:
        return None
    return {"none": "low", "minimal": "low", "xhigh": "high"}.get(effort, effort)


def payload_effort(payload: dict[str, Any]) -> Optional[str]:
    reasoning = payload.get("reasoning")
    return reasoning.get("effort") if isinstance(reasoning, dict) else None


# ---------------------------------------------------------------------------
# Command construction
# ---------------------------------------------------------------------------

def build_claude_command(
    binary: str, model: str, schema: Optional[dict[str, Any]], system_file: Optional[str],
    image_dir: Optional[str], effort: Optional[str],
) -> list[str]:
    cmd = [
        binary, "-p", "--output-format", "json", "--no-session-persistence",
        "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
        "--permission-mode", "dontAsk",
    ]
    if model:
        cmd += ["--model", model]
    chosen = _effort_for_claude(effort, model)
    if chosen:
        cmd += ["--effort", chosen]
    if schema is not None:
        cmd += ["--json-schema", json.dumps(schema, separators=(",", ":"))]
    if system_file:
        cmd += ["--system-prompt-file", system_file]
    if image_dir:
        # Read is the only tool, and only inside this call's image directory.
        # In dontAsk mode anything outside the rule is denied, not prompted.
        cmd += ["--tools", "Read", "--allowedTools", f"Read(/{image_dir}/**)"]
    else:
        cmd += ["--tools", ""]
    return cmd


def build_codex_command(
    binary: str, model: str, schema_file: Optional[str], last_message_file: str,
    cwd: str, images: list[str], effort: Optional[str],
) -> list[str]:
    cmd = [
        binary, "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only",
        "--color", "never", "--json", "-C", cwd, "-o", last_message_file,
    ]
    if model:
        cmd += ["-m", model]
    chosen = _effort_for_codex(effort)
    if chosen:
        cmd += ["-c", f'model_reasoning_effort="{chosen}"']
    if schema_file:
        cmd += ["--output-schema", schema_file]
    for image in images:
        cmd += ["-i", image]
    # The prompt is read from stdin ("-"), after every other option.
    cmd.append("-")
    return cmd


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def _classify(message: str, status: Optional[int]) -> CliLlmError:
    """Map a CLI failure to a safe error. Raw CLI output is never echoed."""
    lowered = (message or "").lower()
    limit_hit = _OUTPUT_LIMIT_PATTERN.search(message or "")
    if limit_hit:
        # Not retryable: the same call would run into the same cap and burn the same
        # allowance again. Only the number is taken from the CLI's text.
        return CliLlmError(
            f"The answer was longer than the {limit_hit.group(1)}-token output limit, so Claude Code "
            "stopped it. Raise the output limit for this call.",
            retryable=False, reason="cli_output_limit")
    if any(marker in lowered for marker in _USAGE_LIMIT_MARKERS):
        return CliLlmError(
            "CLI usage limit reached on your subscription. Wait for the limit to reset, then retry.",
            retryable=False, reason="cli_usage_limit")
    if status in _AUTH_STATUSES or any(marker in lowered for marker in _AUTH_MARKERS):
        return CliLlmError(
            "CLI is not signed in. Open the CLI once in a terminal, sign in, then retry.",
            retryable=False, reason="cli_auth")
    if status == 404 or "may not exist" in lowered or "model_not_found" in lowered or "not supported" in lowered:
        return CliLlmError(
            "CLI rejected the selected model. Pick a model your plan includes in Settings.",
            retryable=False, reason="cli_model")
    if status in _TRANSIENT_STATUSES or any(marker in lowered for marker in _TRANSIENT_MARKERS):
        return CliLlmError(
            "CLI request failed temporarily (rate limit or overload).", retryable=True, reason="cli_transient")
    return CliLlmError("CLI request failed.", retryable=False, reason="cli_failed")


def _token_usage(usage: dict[str, Any]) -> dict[str, Any]:
    prompt = sum(int(usage.get(key) or 0) for key in (
        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    completion = int(usage.get("output_tokens") or 0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        # Subscription runs are not billed per call. A dollar figure here
        # would be invented, so it is reported as zero with a billing marker.
        "cost": 0.0,
        "billing": "subscription",
    }


def _body(model: str, content: str, finish_reason: str, usage: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": model,
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": usage,
    }


def _check_structured(text: str, schema: Optional[dict[str, Any]]) -> None:
    if schema is None:
        return
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        raise CliLlmError("CLI returned invalid output (not JSON)", retryable=True, reason="cli_invalid_output") from None
    problems = validate_against_schema(parsed, schema)
    if problems:
        logger.warning("CLI structured output failed validation: %s", "; ".join(problems[:3]))
        raise CliLlmError("CLI returned invalid output (schema mismatch)", retryable=True, reason="cli_invalid_output")


def _stderr_detail(stderr: bytes) -> str:
    """Tail of the CLI's stderr, used only as classifier input; it is never surfaced."""
    return stderr[-STDERR_CLASSIFY_BYTES:].decode("utf-8", errors="replace")


def parse_claude_output(
    stdout: bytes, returncode: int, schema: Optional[dict[str, Any]], requested_model: str,
    stderr: bytes = b"",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Turn `claude -p --output-format json` output into (response, usage)."""
    try:
        data = json.loads(stdout.decode("utf-8", errors="replace"))
    except (ValueError, RecursionError):
        data = None
    if not isinstance(data, dict):
        if returncode == 0:
            raise CliLlmError("CLI returned invalid output", retryable=True, reason="cli_invalid_output")
        raise _classify(_stderr_detail(stderr), None)
    if data.get("is_error") or returncode != 0:
        status = data.get("api_error_status")
        detail = str(data.get("result") or "") or _stderr_detail(stderr)
        raise _classify(detail, status if isinstance(status, int) else None)

    structured = data.get("structured_output")
    if isinstance(structured, (dict, list)):
        content = json.dumps(structured)
    else:
        content = str(data.get("result") or "")
    if not content.strip():
        raise CliLlmError("CLI returned invalid output (empty)", retryable=True, reason="cli_invalid_output")
    _check_structured(content, schema)

    model = requested_model or "claude"
    per_model = data.get("modelUsage")
    if isinstance(per_model, dict) and per_model:
        def weight(item: tuple[str, Any]) -> int:
            entry = item[1] if isinstance(item[1], dict) else {}
            return sum(int(entry.get(key) or 0) for key in (
                "inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens"))
        model = max(per_model.items(), key=weight)[0]
    finish = "length" if data.get("stop_reason") == "max_tokens" else "stop"
    usage = _token_usage(data.get("usage") if isinstance(data.get("usage"), dict) else {})
    return _body(model, content, finish, usage), usage


def _codex_message(value: Any) -> str:
    """The text of a Codex failure payload, or "" when it carries none.

    `turn.failed` nests it as {"error": {"message": ...}}; `error` events put it at the top
    level. Either may be missing, empty, null or not a string.
    """
    if isinstance(value, dict):
        value = value.get("message")
    return value.strip() if isinstance(value, str) else ""


def parse_codex_output(
    jsonl: bytes, last_message: Optional[str], returncode: int,
    schema: Optional[dict[str, Any]], requested_model: str, stderr: bytes = b"",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Turn `codex exec --json` events (and the last-message file) into (response, usage)."""
    turn_failed = False
    failure_message: Optional[str] = None
    last_error_message: Optional[str] = None
    agent_text: Optional[str] = None
    token_usage: dict[str, Any] = {}
    for line in jsonl.decode("utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "turn.failed":
            # A failed turn may carry no message. Failure and message are tracked apart
            # so an empty one still falls back to the stderr tail below.
            turn_failed = True
            failure_message = _codex_message(event.get("error")) or failure_message
        elif kind == "error":
            # Warnings also use this event; only a failed turn or a bad exit code is fatal.
            last_error_message = _codex_message(event.get("message")) or last_error_message
        elif kind == "item.completed":
            item = event.get("item") or {}
            if item.get("type") == "agent_message":
                agent_text = str(item.get("text") or "")
        elif kind == "turn.completed" and isinstance(event.get("usage"), dict):
            token_usage = event["usage"]

    if turn_failed or returncode != 0:
        failure = failure_message or last_error_message or _stderr_detail(stderr)
        status: Optional[int] = None
        try:
            inner = json.loads(failure)
            if isinstance(inner, dict) and isinstance(inner.get("status"), int):
                status = inner["status"]
            failure = json.dumps(inner)
        except (ValueError, RecursionError):
            pass
        raise _classify(failure, status)

    content = (last_message or agent_text or "").strip()
    if not content:
        raise CliLlmError("CLI returned invalid output (empty)", retryable=True, reason="cli_invalid_output")
    _check_structured(content, schema)
    usage = _token_usage({
        "input_tokens": token_usage.get("input_tokens") or 0,
        "cache_read_input_tokens": 0,
        "output_tokens": (token_usage.get("output_tokens") or 0) + (token_usage.get("reasoning_output_tokens") or 0),
    })
    return _body(requested_model or "codex", content, "stop", usage), usage


# ---------------------------------------------------------------------------
# Process execution
# ---------------------------------------------------------------------------

def _child_env(binary: str, extra: Optional[dict[str, str]] = None) -> dict[str, str]:
    env = {key: os.environ[key] for key in CHILD_ENV_ALLOWLIST if os.environ.get(key)}
    env.update(extra or {})
    directory = os.path.dirname(binary) if os.path.isabs(binary) else ""
    if directory:
        # Script-based CLIs (e.g. codex) need their own interpreter on PATH.
        env["PATH"] = directory + os.pathsep + env.get("PATH", "/usr/bin:/bin")
    return env


def _get_semaphore(limit: int) -> asyncio.Semaphore:
    global _semaphore, _semaphore_loop
    loop = asyncio.get_running_loop()
    if _semaphore is None or _semaphore_loop is not loop:
        _semaphore = asyncio.Semaphore(max(1, limit))
        _semaphore_loop = loop
    return _semaphore


async def run_cli(
    cmd: list[str], stdin_text: str, cwd: str, timeout: float, extra_env: Optional[dict[str, str]] = None,
) -> tuple[bytes, bytes, int]:
    """Run a CLI headlessly and return (stdout, stderr, returncode)."""
    try:
        process = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, cwd=cwd, env=_child_env(cmd[0], extra_env),
        )
    except FileNotFoundError:
        raise CliLlmError("CLI not found. Install it or set its path in Settings.", retryable=False, reason="cli_not_found") from None
    except OSError:
        raise CliLlmError("CLI could not be started.", retryable=False, reason="cli_not_found") from None
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(stdin_text.encode("utf-8")), timeout=timeout)
    except asyncio.TimeoutError:
        # The CLI stays in the bridge's process group (the desktop group kill is the
        # backstop); the call's own descendant tree is stopped here, bridge untouched.
        await terminate_process(process)
        raise CliLlmError("CLI request timed out", retryable=True, reason="cli_timeout") from None
    except BaseException:
        # Cancellation (job cancelled) must not leave the CLI or anything it forked running.
        await terminate_process(process)
        raise
    if len(stdout) > MAX_CLI_OUTPUT_BYTES:
        raise CliLlmError("CLI output exceeded the size limit", retryable=False)
    return stdout, stderr, process.returncode if process.returncode is not None else -1


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def cli_chat_completion(
    settings: Any, payload: dict[str, Any], *, vision: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one chat payload through the configured CLI backend.

    `vision=True` selects the framing model instead of the planner model.
    """
    backend = settings.llm_backend
    if backend not in (BACKEND_CLAUDE, BACKEND_CODEX):
        raise CliLlmError("Unsupported CLI backend", retryable=False)
    model = settings.cli_vision_model if vision else settings.cli_planner_model
    schema = response_schema(payload)
    effort = payload_effort(payload)
    parent = os.environ.get("THE_CLIPPER_WORK_ROOT") or None
    work = tempfile.mkdtemp(prefix="the-clipper-cli-", dir=parent)
    os.chmod(work, 0o700)
    # Resolve links so the scoped Read rule matches the path the CLI sees.
    work = os.path.realpath(work)
    try:
        image_dir = os.path.join(work, "frames")
        os.makedirs(image_dir, mode=0o700)
        prepared = prepare_call(payload, image_dir, backend)
        timeout = float(settings.llm_cli_timeout_seconds)
        async with _get_semaphore(settings.llm_cli_max_concurrency):
            if backend == BACKEND_CLAUDE:
                system_file = None
                if prepared.system:
                    system_file = os.path.join(work, "system.txt")
                    with open(system_file, "w", encoding="utf-8") as handle:
                        handle.write(prepared.system)
                cmd = build_claude_command(
                    settings.claude_cli_path, model, schema, system_file,
                    image_dir if prepared.images else None, effort)
                extra_env: dict[str, str] = {}
                max_tokens = payload.get("max_tokens")
                if isinstance(max_tokens, int) and max_tokens > 0:
                    extra_env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(min(max_tokens, CLAUDE_MAX_OUTPUT_TOKENS))
                logger.info("Running Claude Code CLI (model=%s, images=%d)", model or "default", len(prepared.images))
                stdout, stderr, code = await run_cli(
                    cmd, prepared.prompt, image_dir if prepared.images else work, timeout, extra_env)
                return parse_claude_output(stdout, code, schema, model, stderr)

            schema_file = None
            if schema is not None:
                schema_file = os.path.join(work, "schema.json")
                with open(schema_file, "w", encoding="utf-8") as handle:
                    json.dump(schema, handle)
            last_message_file = os.path.join(work, "last_message.txt")
            # Codex has no system-prompt flag; the instructions lead the prompt.
            prompt = (prepared.system + "\n\n" + prepared.prompt) if prepared.system else prepared.prompt
            cmd = build_codex_command(
                settings.codex_cli_path, model, schema_file, last_message_file, work, prepared.images, effort)
            logger.info("Running Codex CLI (model=%s, images=%d)", model or "default", len(prepared.images))
            stdout, stderr, code = await run_cli(cmd, prompt, work, timeout)
            last_message: Optional[str] = None
            if os.path.isfile(last_message_file):
                with open(last_message_file, encoding="utf-8", errors="replace") as handle:
                    last_message = handle.read()
            return parse_codex_output(stdout, last_message, code, schema, model, stderr)
    finally:
        shutil.rmtree(work, ignore_errors=True)
