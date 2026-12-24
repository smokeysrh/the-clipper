"""The layout vision call's output limit.

At max reasoning effort the Claude CLI counts its thinking against the call's output limit, and the old 4000 ran out on
real stream clips: the answer was refused, the shot fell back to the heuristic layout (screen only, no webcam, no pause
cuts) and the same clip rendered differently from one run to the next. The call now asks for a limit that thinking fits in.
"""

import asyncio

import cv2
import numpy as np

from clip_engine.services import layout_analyzer
from clip_engine.services.layout_analyzer import LAYOUT_VISION_MAX_TOKENS, LayoutAnalyzer, LayoutType, ShotLayout


def test_the_vision_call_asks_for_room_to_think(monkeypatch):
    seen = {}

    async def fake_cli_chat_completion(settings, payload, vision=False):
        seen["payload"], seen["vision"] = payload, vision
        return {"choices": [{"message": {"content": "{\"layout\": \"screen\"}"}, "finish_reason": "stop"}]}, {}

    monkeypatch.setattr(layout_analyzer, "cli_chat_completion", fake_cli_chat_completion)
    analyzer = LayoutAnalyzer()
    monkeypatch.setattr(type(analyzer.settings), "uses_cli_backend", property(lambda self: True))
    ok, jpeg = cv2.imencode(".jpg", np.zeros((90, 160, 3), dtype=np.uint8))
    assert ok
    result, _cost = asyncio.run(analyzer._vision_classify(jpeg.tobytes(), [], ShotLayout(0, 1000, LayoutType.SCREEN)))
    assert result == {"layout": "screen"}
    assert seen["vision"] is True
    assert seen["payload"]["max_tokens"] == LAYOUT_VISION_MAX_TOKENS >= 16_000
