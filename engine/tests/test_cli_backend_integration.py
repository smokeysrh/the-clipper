"""Planner and layout vision running on a (fake) subscription CLI instead of OpenRouter."""
import asyncio
import json
import stat
from types import SimpleNamespace

import pytest

from clip_engine.config import Settings
from clip_engine.error_policy import safe_failure_code, safe_processing_error
from clip_engine.services.intelligence_planner import (
    IntelligencePlannerService, IntelligencePlanningError, clip_plan_schema,
)
from clip_engine.services.cli_llm import validate_against_schema
from clip_engine.services.layout_analyzer import VISION_SCHEMA, LayoutAnalyzer, ShotLayout, LayoutType
from tests.test_planner import make_transcript


def clip(start, end):
    return {
        "start_time": start, "end_time": end, "summary": "Great Title Here",
        "scores": {k: 8 for k in ("hook", "standalone", "arc", "quotability", "ending")},
        "tags": ["tag"], "emphasis": ["word"],
    }


def claude_reply(structured, is_error=False, status=None, result=None):
    return json.dumps({
        "is_error": is_error, "api_error_status": status, "subtype": "success", "stop_reason": "tool_use",
        "result": result if result is not None else json.dumps(structured),
        **({} if is_error else {"structured_output": structured}),
        "usage": {"input_tokens": 3, "cache_creation_input_tokens": 900, "output_tokens": 120},
        "modelUsage": {"claude-opus-5": {"inputTokens": 3, "outputTokens": 120, "cacheCreationInputTokens": 900}},
        "total_cost_usd": 0.42,
    })


def fake_claude(tmp_path, replies):
    """A claude stand-in that serves `replies` in order (one per call) and records each stdin prompt."""
    replies_dir = tmp_path / "replies"
    replies_dir.mkdir()
    for index, reply in enumerate(replies):
        (replies_dir / str(index)).write_text(reply)
    state = tmp_path / "calls"
    state.write_text("0")
    script = tmp_path / "claude"
    script.write_text(f"""#!/bin/sh
n=$(cat '{state}')
echo $((n + 1)) > '{state}'
cat > '{tmp_path}/prompt_'$n.txt
cat '{replies_dir}'/$n
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script), state


def planner(script, **overrides):
    service = IntelligencePlannerService()
    service.settings = Settings(_env_file=None, llm_backend="claude-cli", claude_cli_path=script,
                                openrouter_api_key=None, **overrides)
    return service


def plan(service):
    return asyncio.run(service.plan_clips(
        transcript_result=make_transcript(300), video_metadata=SimpleNamespace(duration_seconds=300),
        max_clips=3, auto_clip_count=False, min_duration_seconds=15, max_duration_seconds=60))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    async def instant(_):
        return None
    monkeypatch.setattr("clip_engine.services.intelligence_planner.asyncio.sleep", instant)


def test_planner_runs_on_the_claude_cli_without_an_openrouter_key(tmp_path):
    script, calls = fake_claude(tmp_path, [claude_reply({"insights": "talk", "clips": [clip(10, 40)]})])
    result = plan(planner(script))
    assert result.total_clips == 1 and result.segments[0].start_time_ms == 10000
    assert result.segments[0].end_time_ms >= 40000  # the end snaps to a sentence boundary
    costs = result.api_costs
    assert costs.provider == "claude-cli" and costs.billing == "subscription"
    assert costs.model == "claude-opus-5" and costs.estimated_cost_usd == 0.0 and not costs.cost_incomplete
    assert costs.prompt_tokens == 903 and costs.completion_tokens == 120
    prompt = (tmp_path / "prompt_0.txt").read_text()
    assert "word0 end." in prompt and "Reply with only the JSON" in prompt  # transcript reached the CLI
    assert calls.read_text().strip() == "1"


def test_planner_retries_schema_violations_then_succeeds(tmp_path):
    bad = claude_reply({"insights": "x", "clips": [{"start_time": 1}]})
    good = claude_reply({"insights": "talk", "clips": [clip(10, 40)]})
    script, calls = fake_claude(tmp_path, [bad, good])
    result = plan(planner(script))
    assert result.total_clips == 1 and result.api_costs.attempts == 2
    assert calls.read_text().strip() == "2"


def test_planner_retries_overload_but_not_a_usage_limit(tmp_path):
    overloaded = claude_reply(None, is_error=True, status=529, result="Overloaded")
    good = claude_reply({"insights": "talk", "clips": [clip(10, 40)]})
    script, _ = fake_claude(tmp_path, [overloaded, good])
    assert plan(planner(script)).api_costs.attempts == 2

    limited = claude_reply(None, is_error=True, status=429, result="Claude AI usage limit reached|1799999999")
    second = tmp_path / "second"
    second.mkdir()
    script, calls = fake_claude(second, [limited])
    with pytest.raises(IntelligencePlanningError) as failure:
        plan(planner(script))
    assert calls.read_text().strip() == "1"          # no retry burns more quota
    assert safe_processing_error(failure.value) == "Planning CLI usage limit reached"
    assert safe_failure_code(failure.value) == "planning.cli_usage_limit"


def test_planner_asks_the_cli_for_the_full_output_ceiling_but_openrouter_keeps_its_own_limit():
    cli = planner("claude")
    payload = cli._build_request_payload("claude-opus-5-5", [], [])
    assert payload["max_tokens"] == 128000
    openrouter = IntelligencePlannerService()
    openrouter.settings = Settings(_env_file=None, llm_backend="openrouter", openrouter_api_key="k")
    assert openrouter._build_request_payload("a/b", [], [])["max_tokens"] == 32000


def test_planner_output_cap_fails_plainly_and_is_not_retried(tmp_path):
    capped = claude_reply(None, is_error=True, result=(
        "API Error: Claude's response exceeded the 32000 output token maximum. "
        "To configure this behavior, set the CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable."))
    script, calls = fake_claude(tmp_path, [capped])
    with pytest.raises(IntelligencePlanningError) as failure:
        plan(planner(script))
    assert calls.read_text().strip() == "1"          # the same call would hit the same cap
    assert safe_processing_error(failure.value) == "Planning answer was longer than the output token limit"
    assert safe_failure_code(failure.value) == "planning.cli_output_limit"
    assert "32000-token output limit" in str(failure.value)


def test_missing_cli_fails_with_a_safe_actionable_error(tmp_path):
    service = IntelligencePlannerService()
    service.settings = Settings(_env_file=None, llm_backend="codex-cli", codex_cli_path=str(tmp_path / "gone"))
    with pytest.raises(IntelligencePlanningError) as failure:
        plan(service)
    assert safe_processing_error(failure.value) == "Planning CLI not found"


def test_planner_and_vision_schemas_are_strict_enough_for_codex():
    """Codex requires every property listed as required and no extra properties, at every object level."""
    def check(schema, path="$"):
        if schema.get("type") == "object":
            assert schema.get("additionalProperties") is False, path
            assert sorted(schema.get("required", [])) == sorted(schema["properties"]), path
            for name, child in schema["properties"].items():
                check(child, f"{path}.{name}")
        if schema.get("type") == "array":
            check(schema["items"], path + "[]")
    for schema in (clip_plan_schema(False), clip_plan_schema(True), VISION_SCHEMA):
        check(schema)
    assert validate_against_schema({"insights": "x", "clips": [clip(1, 2)]}, clip_plan_schema(False)) == []


def test_layout_vision_uses_the_cli_with_a_scoped_frame(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    vision = {"layout": "talking_head", "cam_box": [], "screen_box": [], "screen_focus": [], "people": [[100, 300, 600, 700]]}
    script, calls = fake_claude(tmp_path, [claude_reply(vision)])
    analyzer = LayoutAnalyzer()
    analyzer.settings = Settings(_env_file=None, llm_backend="claude-cli", claude_cli_path=script, openrouter_api_key=None)
    assert analyzer._vision_enabled()
    ok, encoded = cv2.imencode(".jpg", np.full((90, 160, 3), 128, np.uint8))
    assert ok
    heuristic = ShotLayout(0, 1000, LayoutType.TALKING_HEAD)
    result, cost = asyncio.run(analyzer._vision_classify(encoded.tobytes(), [], heuristic))
    assert result == vision and cost == 0.0
    assert "frame_001.jpg" in (tmp_path / "prompt_0.txt").read_text()


def test_layout_vision_falls_back_to_heuristics_when_the_cli_fails(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    script, _ = fake_claude(tmp_path, [claude_reply(None, is_error=True, status=401, result="Please run /login")])
    analyzer = LayoutAnalyzer()
    analyzer.settings = Settings(_env_file=None, llm_backend="claude-cli", claude_cli_path=script, openrouter_api_key=None)
    _, encoded = cv2.imencode(".jpg", np.full((90, 160, 3), 128, np.uint8))
    result, cost = asyncio.run(analyzer._vision_classify(encoded.tobytes(), [], ShotLayout(0, 1000, LayoutType.TALKING_HEAD)))
    assert result is None and cost == 0.0
