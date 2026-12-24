"""Subscription CLI backend: command shape, parsing, structured-output checks and real child processes.

The CLIs are replaced by small shell scripts so nothing here touches a provider or a signed-in session.
"""
import asyncio
import base64
import gc
import json
import os
import stat
import time
import warnings

import pytest

from clip_engine.config import Settings
from clip_engine.services import cli_llm
from clip_engine.services.cli_llm import (
    CliLlmError, build_claude_command, build_codex_command, cli_chat_completion,
    parse_claude_output, parse_codex_output, prepare_call, validate_against_schema,
)
from clip_engine.services.openrouter import OpenRouterError

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "n": {"type": "number"}},
    "required": ["answer", "n"],
    "additionalProperties": False,
}
JPEG = b"\xff\xd8\xff\xe0" + b"0" * 32


def data_url(mime="image/jpeg", raw=JPEG):
    return f"data:{mime};base64," + base64.b64encode(raw).decode()


def payload(content=None, schema=SCHEMA):
    return {
        "model": "x",
        "max_tokens": 4000,
        "messages": [
            {"role": "system", "content": "You are a planner."},
            {"role": "user", "content": content or [{"type": "text", "text": "Plan."}]},
        ],
        "response_format": {"type": "json_schema", "json_schema": {"name": "t", "strict": True, "schema": schema}},
        "reasoning": {"effort": "medium", "exclude": True},
        # OpenRouter-only routing fields must be ignored by the CLI path.
        "plugins": [{"id": "response-healing"}],
        "provider": {"require_parameters": True},
        "models": ["a/b"],
    }


def settings(backend, **overrides):
    return Settings(_env_file=None, llm_backend=backend, **overrides)


def fake_cli(tmp_path, name, body):
    path = tmp_path / name
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


CLAUDE_OK = {
    "is_error": False, "subtype": "success", "stop_reason": "tool_use",
    "result": '{"answer":"ok","n":2}', "structured_output": {"answer": "ok", "n": 2},
    "usage": {"input_tokens": 2, "cache_creation_input_tokens": 5086, "cache_read_input_tokens": 10, "output_tokens": 74},
    "modelUsage": {
        "claude-haiku-4-5-20251001": {"inputTokens": 527, "outputTokens": 12},
        "claude-opus-5": {"inputTokens": 2, "outputTokens": 74, "cacheCreationInputTokens": 5086},
    },
    "total_cost_usd": 0.053,
}


# --- schema validation ------------------------------------------------------

def test_schema_accepts_valid_and_reports_each_defect():
    assert validate_against_schema({"answer": "a", "n": 1}, SCHEMA) == []
    problems = validate_against_schema({"answer": 3, "extra": 1}, SCHEMA)
    assert any("answer" in p and "expected string" in p for p in problems)
    assert any("n: missing" in p for p in problems)
    assert any("extra: unexpected" in p for p in problems)


def test_schema_checks_nested_arrays_enums_and_rejects_bool_as_number():
    schema = {"type": "object", "properties": {
        "items": {"type": "array", "items": {"type": "object", "properties": {"k": {"type": "string", "enum": ["a"]}},
                                              "required": ["k"], "additionalProperties": False}},
        "n": {"type": "number"}}, "required": ["items", "n"], "additionalProperties": False}
    assert validate_against_schema({"items": [{"k": "a"}], "n": 1.5}, schema) == []
    bad = validate_against_schema({"items": [{"k": "b"}, {}], "n": True}, schema)
    assert len(bad) >= 3


# --- payload preparation ------------------------------------------------------

def test_prepare_call_writes_frames_and_never_embeds_base64(tmp_path):
    content = [{"type": "text", "text": "Frame at 1.0 seconds:"},
               {"type": "image_url", "image_url": {"url": data_url()}},
               {"type": "image_url", "image_url": {"url": data_url("image/png")}}]
    call = prepare_call(payload(content), str(tmp_path), "claude-cli")
    assert [os.path.basename(p) for p in call.images] == ["frame_001.jpg", "frame_002.png"]
    assert all(os.path.isfile(p) for p in call.images)
    assert "base64" not in call.prompt and "frame_001.jpg" in call.prompt and "Read tool" in call.prompt
    assert call.system == "You are a planner."


def test_prepare_call_codex_references_attachments_instead_of_paths(tmp_path):
    content = [{"type": "image_url", "image_url": {"url": data_url()}}]
    call = prepare_call(payload(content), str(tmp_path), "codex-cli")
    assert "[attached image 1]" in call.prompt and "Read tool" not in call.prompt


def test_prepare_call_refuses_remote_images(tmp_path):
    content = [{"type": "image_url", "image_url": {"url": "https://example.com/a.jpg"}}]
    with pytest.raises(CliLlmError):
        prepare_call(payload(content), str(tmp_path), "claude-cli")


# --- command construction ---------------------------------------------------

def test_claude_command_without_images_has_no_tools():
    cmd = build_claude_command("/bin/claude", "opus", SCHEMA, "/w/system.txt", None, "medium")
    assert cmd[:3] == ["/bin/claude", "-p", "--output-format"]
    assert cmd[cmd.index("--tools") + 1] == "" and "--allowedTools" not in cmd
    assert cmd[cmd.index("--model") + 1] == "opus" and cmd[cmd.index("--effort") + 1] == "medium"
    assert json.loads(cmd[cmd.index("--json-schema") + 1]) == SCHEMA
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert "--no-session-persistence" in cmd and cmd[cmd.index("--setting-sources") + 1] == ""


def test_claude_command_scopes_read_to_the_image_directory_only():
    cmd = build_claude_command("claude", "opus", None, None, "/tmp/job/frames", None)
    assert cmd[cmd.index("--tools") + 1] == "Read"
    assert cmd[cmd.index("--allowedTools") + 1] == "Read(//tmp/job/frames/**)"


def test_claude_effort_mapping_and_haiku_exclusion():
    assert "--effort" not in build_claude_command("claude", "haiku", None, None, None, "medium")
    cmd = build_claude_command("claude", "sonnet", None, None, None, "none")
    assert cmd[cmd.index("--effort") + 1] == "low"
    assert "--model" not in build_claude_command("claude", "", None, None, None, None)


def test_codex_command_is_read_only_ephemeral_and_reads_prompt_from_stdin():
    cmd = build_codex_command("codex", "gpt-x", "/w/schema.json", "/w/last.txt", "/w", ["/w/frames/a.jpg"], "xhigh")
    assert cmd[:2] == ["codex", "exec"] and cmd[-1] == "-"
    assert cmd[cmd.index("-s") + 1] == "read-only" and "--ephemeral" in cmd
    assert cmd[cmd.index("-m") + 1] == "gpt-x" and cmd[cmd.index("-i") + 1] == "/w/frames/a.jpg"
    assert cmd[cmd.index("-c") + 1] == 'model_reasoning_effort="high"'
    assert cmd[cmd.index("--output-schema") + 1] == "/w/schema.json"
    assert "--dangerously-bypass-approvals-and-sandbox" not in cmd


# --- output parsing -----------------------------------------------------------

def test_parse_claude_success_follows_the_chat_completion_contract():
    body, usage = parse_claude_output(json.dumps(CLAUDE_OK).encode(), 0, SCHEMA, "opus")
    choice = body["choices"][0]
    assert json.loads(choice["message"]["content"]) == {"answer": "ok", "n": 2}
    assert choice["finish_reason"] == "stop" and body["model"] == "claude-opus-5"
    assert usage == {"prompt_tokens": 5098, "completion_tokens": 74, "total_tokens": 5172,
                     "cost": 0.0, "billing": "subscription"}


def test_parse_claude_reports_length_when_output_was_cut():
    data = {**CLAUDE_OK, "stop_reason": "max_tokens"}
    body, _ = parse_claude_output(json.dumps(data).encode(), 0, SCHEMA, "opus")
    assert body["choices"][0]["finish_reason"] == "length"


def test_parse_claude_rejects_schema_violations_as_retryable():
    data = {**CLAUDE_OK, "structured_output": {"answer": 1}}
    with pytest.raises(CliLlmError) as info:
        parse_claude_output(json.dumps(data).encode(), 0, SCHEMA, "opus")
    assert info.value.retryable and info.value.reason == "cli_invalid_output"


@pytest.mark.parametrize("status,text,reason,retryable", [
    (429, "Claude AI usage limit reached|1799", "cli_usage_limit", False),
    (401, "Please run /login", "cli_auth", False),
    (404, "There's an issue with the selected model (x). It may not exist", "cli_model", False),
    (529, "Overloaded", "cli_transient", True),
    (500, "boom", "cli_transient", True),
    (None, "something odd", "cli_failed", False),
])
def test_parse_claude_errors_are_classified_without_echoing_output(status, text, reason, retryable):
    data = {"is_error": True, "api_error_status": status, "result": text}
    with pytest.raises(OpenRouterError) as info:
        parse_claude_output(json.dumps(data).encode(), 1, SCHEMA, "opus")
    assert info.value.reason == reason and info.value.retryable is retryable
    assert text not in str(info.value)


def test_parse_claude_garbage_is_retryable_only_on_clean_exit():
    with pytest.raises(CliLlmError) as ok_exit:
        parse_claude_output(b"not json", 0, SCHEMA, "opus")
    assert ok_exit.value.retryable
    with pytest.raises(CliLlmError) as bad_exit:
        parse_claude_output(b"not json", 2, SCHEMA, "opus")
    assert not bad_exit.value.retryable


@pytest.mark.parametrize("stderr, reason, retryable", [
    (b"Error: Not logged in. Please run /login", "cli_auth", False),
    (b"API Error: 529 Overloaded, try again later", "cli_transient", True),
    (b"Claude AI usage limit reached", "cli_usage_limit", False),
    (b"segfault in module xyz", "cli_failed", False),
])
def test_claude_failure_without_stdout_detail_is_classified_from_stderr(stderr, reason, retryable):
    with pytest.raises(CliLlmError) as info:
        parse_claude_output(b"", 1, SCHEMA, "opus", stderr)
    assert info.value.reason == reason and info.value.retryable is retryable
    assert stderr.decode() not in str(info.value)  # only the fixed message is surfaced


OUTPUT_CAP_TEXT = (
    "API Error: Claude's response exceeded the 200 output token maximum. "
    "To configure this behavior, set the CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable.")


def test_output_cap_is_its_own_plain_non_retryable_error():
    # The CLI's real wording: is_error true, exit 1, no api_error_status.
    data = {"is_error": True, "result": OUTPUT_CAP_TEXT}
    with pytest.raises(CliLlmError) as info:
        parse_claude_output(json.dumps(data).encode(), 1, SCHEMA, "opus")
    assert info.value.reason == "cli_output_limit" and not info.value.retryable
    assert "200-token output limit" in str(info.value)
    assert "CLAUDE_CODE_MAX_OUTPUT_TOKENS" not in str(info.value)  # the CLI's text is not echoed


def test_output_cap_is_recognised_from_stderr_too():
    with pytest.raises(CliLlmError) as info:
        parse_claude_output(b"", 1, SCHEMA, "opus", OUTPUT_CAP_TEXT.encode())
    assert info.value.reason == "cli_output_limit" and not info.value.retryable


def test_claude_stdout_detail_wins_over_stderr():
    data = {"is_error": True, "api_error_status": 529, "result": "Overloaded"}
    with pytest.raises(CliLlmError) as info:
        parse_claude_output(json.dumps(data).encode(), 1, SCHEMA, "opus", b"Not logged in")
    assert info.value.reason == "cli_transient"


def test_claude_error_envelope_with_empty_result_falls_back_to_stderr():
    data = {"is_error": True, "result": ""}
    with pytest.raises(CliLlmError) as info:
        parse_claude_output(json.dumps(data).encode(), 1, SCHEMA, "opus", b"please run /login")
    assert info.value.reason == "cli_auth"


def test_only_the_stderr_tail_reaches_the_classifier():
    noise = b"x" * cli_llm.STDERR_CLASSIFY_BYTES
    with pytest.raises(CliLlmError) as old_text:
        parse_claude_output(b"", 1, SCHEMA, "opus", b"Not logged in\n" + noise)
    assert old_text.value.reason == "cli_failed"
    with pytest.raises(CliLlmError) as recent_text:
        parse_claude_output(b"", 1, SCHEMA, "opus", noise + b"\nNot logged in")
    assert recent_text.value.reason == "cli_auth"


@pytest.mark.parametrize("stderr, reason, retryable", [
    (b"ERROR: unauthorized - please log in again", "cli_auth", False),
    (b"503 Service Unavailable, temporarily", "cli_transient", True),
])
def test_codex_failure_without_events_is_classified_from_stderr(stderr, reason, retryable):
    with pytest.raises(CliLlmError) as info:
        parse_codex_output(b"", None, 1, SCHEMA, "x", stderr)
    assert info.value.reason == reason and info.value.retryable is retryable
    assert stderr.decode() not in str(info.value)


CODEX_OK = "\n".join(json.dumps(e) for e in [
    {"type": "thread.started", "thread_id": "t"},
    {"type": "item.completed", "item": {"type": "error", "message": "Model metadata not found"}},
    {"type": "turn.started"},
    {"type": "item.completed", "item": {"id": "i", "type": "agent_message", "text": '{"answer":"ok","n":1}'}},
    {"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 20, "reasoning_output_tokens": 5}},
]).encode()


def test_parse_codex_success_prefers_last_message_file():
    body, usage = parse_codex_output(CODEX_OK, '{"answer":"file","n":3}', 0, SCHEMA, "gpt-x")
    assert json.loads(body["choices"][0]["message"]["content"])["answer"] == "file"
    assert usage["prompt_tokens"] == 100 and usage["completion_tokens"] == 25 and usage["cost"] == 0.0
    body, _ = parse_codex_output(CODEX_OK, None, 0, SCHEMA, "gpt-x")
    assert json.loads(body["choices"][0]["message"]["content"])["answer"] == "ok"


def test_parse_codex_warning_event_alone_is_not_a_failure():
    events = CODEX_OK + b"\n" + json.dumps({"type": "error", "message": "just a warning"}).encode()
    body, _ = parse_codex_output(events, None, 0, SCHEMA, "")
    assert body["choices"][0]["finish_reason"] == "stop"


def test_parse_codex_failed_turn_maps_the_nested_status():
    inner = json.dumps({"type": "error", "status": 400, "error": {"message": "model is not supported", "code": "model_not_found"}})
    events = "\n".join(json.dumps(e) for e in [
        {"type": "turn.started"}, {"type": "turn.failed", "error": {"message": inner}}]).encode()
    with pytest.raises(CliLlmError) as info:
        parse_codex_output(events, None, 1, SCHEMA, "x")
    assert info.value.reason == "cli_model" and not info.value.retryable


def codex_events(*events):
    return "\n".join(json.dumps(e) for e in events).encode()


# A failed turn or error event can arrive with no usable message (missing, empty, null, whitespace,
# not a string, or the whole error payload null/absent). The failure must still be a failure, and the
# bounded stderr tail must then classify it instead of the literal word "failed".
EMPTY_TURN_FAILED = [
    {"type": "turn.failed"},
    {"type": "turn.failed", "error": None},
    {"type": "turn.failed", "error": {}},
    {"type": "turn.failed", "error": {"message": ""}},
    {"type": "turn.failed", "error": {"message": "   "}},
    {"type": "turn.failed", "error": {"message": None}},
    {"type": "turn.failed", "error": {"message": 42}},
    {"type": "turn.failed", "error": ""},
]
EMPTY_ERROR_EVENT = [
    {"type": "error"},
    {"type": "error", "message": ""},
    {"type": "error", "message": None},
    {"type": "error", "message": "  "},
]
STDERR_CASES = [
    (b"ERROR: unauthorized - please log in again", "cli_auth", False),
    (b"503 Service Unavailable, temporarily", "cli_transient", True),
]


@pytest.mark.parametrize("failed_event", EMPTY_TURN_FAILED)
@pytest.mark.parametrize("stderr, reason, retryable", STDERR_CASES)
def test_codex_turn_failed_without_a_message_falls_back_to_stderr(failed_event, stderr, reason, retryable):
    events = codex_events({"type": "turn.started"}, failed_event)
    with pytest.raises(CliLlmError) as info:
        parse_codex_output(events, None, 1, SCHEMA, "x", stderr)
    assert info.value.reason == reason and info.value.retryable is retryable
    assert stderr.decode() not in str(info.value)


@pytest.mark.parametrize("error_event", EMPTY_ERROR_EVENT)
@pytest.mark.parametrize("stderr, reason, retryable", STDERR_CASES)
def test_codex_error_event_without_a_message_falls_back_to_stderr(error_event, stderr, reason, retryable):
    events = codex_events({"type": "turn.started"}, error_event)
    with pytest.raises(CliLlmError) as info:
        parse_codex_output(events, None, 1, SCHEMA, "x", stderr)
    assert info.value.reason == reason and info.value.retryable is retryable


def test_codex_failed_turn_without_any_detail_is_generic_not_a_crash():
    with pytest.raises(CliLlmError) as info:
        parse_codex_output(codex_events({"type": "turn.failed"}), None, 1, SCHEMA, "x", b"")
    assert info.value.reason == "cli_failed" and not info.value.retryable
    # An empty failed turn is a failure even when the process exited 0 and wrote a message file.
    with pytest.raises(CliLlmError):
        parse_codex_output(codex_events({"type": "turn.failed"}), '{"answer":"x","n":1}', 0, SCHEMA, "x", b"")


def test_codex_failure_message_beats_stderr_and_empty_turn_uses_the_error_event():
    events = codex_events({"type": "error", "message": "model is not supported"}, {"type": "turn.failed"})
    with pytest.raises(CliLlmError) as info:
        parse_codex_output(events, None, 1, SCHEMA, "x", b"not signed in")
    assert info.value.reason == "cli_model"  # the error event, not stderr's auth text
    events = codex_events({"type": "turn.failed", "error": {"message": "rate limit"}})
    with pytest.raises(CliLlmError) as info:
        parse_codex_output(events, None, 1, SCHEMA, "x", b"not signed in")
    assert info.value.reason == "cli_transient"


def test_codex_empty_error_event_alone_is_still_just_a_warning():
    events = CODEX_OK + b"\n" + codex_events({"type": "error", "message": ""})
    body, _ = parse_codex_output(events, None, 0, SCHEMA, "", b"noise on stderr")
    assert body["choices"][0]["finish_reason"] == "stop"


# --- real child processes -------------------------------------------------------

def run(coro):
    return asyncio.run(coro)


def test_claude_end_to_end_with_images_scopes_read_and_hides_api_keys(tmp_path, monkeypatch):
    log = tmp_path / "invocation.txt"
    script = fake_cli(tmp_path, "claude", f"""
{{ echo "ARGS: $*"; echo "ENV_ANTHROPIC=${{ANTHROPIC_API_KEY:-unset}} OPENAI=${{OPENAI_API_KEY:-unset}} OR=${{OPENROUTER_API_KEY:-unset}}";
  echo "MAXTOK=$CLAUDE_CODE_MAX_OUTPUT_TOKENS"; echo "CWD=$(pwd)"; ls; cat; }} > "{log}"
cat <<'EOF'
{json.dumps(CLAUDE_OK)}
EOF
""")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("THE_CLIPPER_WORK_ROOT", str(tmp_path))
    content = [{"type": "text", "text": "Frame at 2.0 seconds:"}, {"type": "image_url", "image_url": {"url": data_url()}}]
    body, usage = run(cli_chat_completion(settings("claude-cli", claude_cli_path=script), payload(content)))
    assert json.loads(body["choices"][0]["message"]["content"])["answer"] == "ok"
    assert usage["billing"] == "subscription" and usage["cost"] == 0.0
    text = log.read_text()
    assert "sk-should-not-leak" not in text
    assert "ENV_ANTHROPIC=unset OPENAI=unset OR=unset" in text
    assert "MAXTOK=4000" in text
    assert "--model opus" in text and "Read(//" in text and "frames/**)" in text
    assert "frame_001.jpg" in text and "Frame at 2.0 seconds" in text
    # The per-call directory is removed afterwards, frames included.
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("the-clipper-cli-")]


def test_output_budget_is_passed_up_to_the_opus_ceiling_and_no_further(tmp_path, monkeypatch):
    log = tmp_path / "maxtok.txt"
    script = fake_cli(tmp_path, "claude", f"""
echo "MAXTOK=$CLAUDE_CODE_MAX_OUTPUT_TOKENS" > "{log}"
cat >/dev/null
cat <<'EOF'
{json.dumps(CLAUDE_OK)}
EOF
""")
    monkeypatch.setenv("THE_CLIPPER_WORK_ROOT", str(tmp_path))
    for asked, sent in ((100000, "100000"), (1000000, "128000")):
        run(cli_chat_completion(
            settings("claude-cli", claude_cli_path=script), {**payload(), "max_tokens": asked}))
        assert log.read_text().strip() == f"MAXTOK={sent}"


def test_codex_end_to_end_attaches_images_and_writes_schema(tmp_path, monkeypatch):
    log = tmp_path / "codex_invocation.txt"
    script = fake_cli(tmp_path, "codex", f"""
{{ echo "ARGS: $*"; cat; }} > "{log}"
out=""
while [ $# -gt 0 ]; do if [ "$1" = "-o" ]; then out="$2"; fi; shift; done
printf '%s' '{{"answer":"codex","n":9}}' > "$out"
cat <<'EOF'
{CODEX_OK.decode()}
EOF
""")
    monkeypatch.setenv("THE_CLIPPER_WORK_ROOT", str(tmp_path))
    content = [{"type": "image_url", "image_url": {"url": data_url()}}]
    body, _ = run(cli_chat_completion(settings("codex-cli", codex_cli_path=script), payload(content)))
    assert json.loads(body["choices"][0]["message"]["content"])["answer"] == "codex"
    text = log.read_text()
    assert "exec" in text and "-s read-only" in text and "--output-schema" in text and "-i " in text
    assert "You are a planner." in text and "[attached image 1]" in text


def test_stderr_only_failure_from_a_real_child_maps_to_cli_auth(tmp_path):
    script = fake_cli(tmp_path, "claude", "echo 'Not logged in - please run /login' >&2\nexit 1\n")
    with pytest.raises(CliLlmError) as info:
        run(cli_chat_completion(settings("claude-cli", claude_cli_path=script), payload()))
    assert info.value.reason == "cli_auth" and not info.value.retryable
    assert "please run" not in str(info.value)


def test_missing_binary_is_a_clear_non_retryable_error(tmp_path):
    with pytest.raises(CliLlmError) as info:
        run(cli_chat_completion(settings("claude-cli", claude_cli_path=str(tmp_path / "nope")), payload()))
    assert info.value.reason == "cli_not_found" and not info.value.retryable


def test_timeout_stops_the_cli_and_is_retryable(tmp_path):
    script = fake_cli(tmp_path, "claude", "exec sleep 30\n")
    started = time.monotonic()
    with pytest.raises(CliLlmError) as info:
        run(cli_chat_completion(
            settings("claude-cli", claude_cli_path=script, llm_cli_timeout_seconds=1), payload()))
    assert info.value.retryable and info.value.reason == "cli_timeout"
    assert time.monotonic() - started < 15


def test_cancellation_stops_the_cli(tmp_path):
    pidfile = tmp_path / "pid"
    script = fake_cli(tmp_path, "claude", f"echo $$ > '{pidfile}'\nsleep 30\n")

    async def scenario():
        task = asyncio.ensure_future(cli_chat_completion(settings("claude-cli", claude_cli_path=script), payload()))
        for _ in range(50):
            if pidfile.exists() and pidfile.read_text().strip():
                break
            await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run(scenario())
        gc.collect()  # an unclosed subprocess transport is only reported when it is collected
    assert [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)] == []
    pid = int(pidfile.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_concurrency_is_bounded(tmp_path):
    counter = tmp_path / "running"
    peak = tmp_path / "peak"
    script = fake_cli(tmp_path, "claude", f"""
echo x >> '{counter}'
n=$(wc -l < '{counter}')
if [ "$n" -gt "$(cat '{peak}' 2>/dev/null || echo 0)" ]; then echo $n > '{peak}'; fi
sleep 0.4
sed -i '$d' '{counter}'
cat <<'EOF'
{json.dumps(CLAUDE_OK)}
EOF
""")
    cfg = settings("claude-cli", claude_cli_path=script, llm_cli_max_concurrency=1)

    async def scenario():
        await asyncio.gather(*[cli_chat_completion(cfg, payload()) for _ in range(3)])

    cli_llm._semaphore = None
    run(scenario())
    assert int(peak.read_text()) == 1


def test_settings_default_to_openrouter_and_expose_cli_models():
    assert Settings(_env_file=None).llm_backend == "openrouter"
    assert Settings(_env_file=None).uses_cli_backend is False
    claude, codex = settings("claude-cli"), settings("codex-cli")
    assert claude.cli_planner_model == "opus" and claude.cli_vision_model == "opus"
    assert codex.cli_planner_model == "" and settings("codex-cli", llm_cli_model="gpt-x").cli_planner_model == "gpt-x"
    assert settings("claude-cli", llm_cli_vision_model="sonnet").cli_vision_model == "sonnet"
