"""Test probe for test_model_calls.py. Runs inside the engine's venv.

It calls the engine's own bridge_runner.run() with the job config on stdin, so the bridge sets up
the environment, settings and network guard exactly as in a real clip job. Only the pipeline's
process_video is replaced: instead of downloading and rendering, it makes one clip-planning call
and one layout-vision call through the engine's IntelligencePlannerService and LayoutAnalyzer,
which reach the Claude CLI through cli_llm. The fake CLI records what it was asked.

    <engine checkout>/engine/.venv/bin/python probe_bridge_calls.py <engine checkout>/bridge < job-config.json
"""

import asyncio
import json
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])

import bridge_runner  # noqa: E402  (the engine bridge folder, from argv)
from clip_engine.services import ai_clipping_pipeline as pipeline  # noqa: E402


async def probe_process(self, request):
    import cv2
    import numpy as np
    from clip_engine.services.intelligence_planner import IntelligencePlannerService
    from clip_engine.services.layout_analyzer import LayoutAnalyzer, ShotLayout

    planner = IntelligencePlannerService()
    try:
        await planner._call_openrouter(planner.settings.cli_planner_model, [{"role": "user", "content": "probe transcript"}])
    except Exception as error:  # the fake CLI's empty plan fails the engine's schema check; only the call matters
        print(f"probe: planner call ended with {type(error).__name__}", file=sys.stderr)
    _ok, frame = cv2.imencode(".jpg", np.zeros((90, 160, 3), np.uint8))
    await LayoutAnalyzer()._vision_classify(frame.tobytes(), [], ShotLayout(start_ms=0, end_ms=1000, layout="talking_head"))
    return pipeline.ClippingJobResult(job_id=request.job_id, status=pipeline.JobStatus.FAILED, error="probe")


pipeline.AIClippingPipeline.process_video = probe_process
asyncio.run(bridge_runner.run(json.load(sys.stdin)))
