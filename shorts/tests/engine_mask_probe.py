"""Probe for test_caption_rules.py: run the engine's real caption masking (engine venv) on timed tokens.

stdin: {"engine": <engine dir>, "words": [...], "tokens": [...]}. stdout: the masked words and text, and the input
words after masking (they must be unchanged: the engine masks a copy).
"""

import json
import sys

request = json.load(sys.stdin)
sys.path.insert(0, request["engine"])

from clip_engine.services.caption_masking import mask_caption_words  # noqa: E402
from clip_engine.services.transcription_service import TranscriptSegment, TranscriptWord  # noqa: E402

tokens = request["tokens"]
words = [TranscriptWord(word=token, start_time_ms=index * 300, end_time_ms=index * 300 + 250) for index, token in enumerate(tokens)]
segment = TranscriptSegment(start_time_ms=0, end_time_ms=len(tokens) * 300, text=" ".join(tokens), words=words)
(masked,) = mask_caption_words([segment], request["words"])
print(json.dumps({"words": [word.word for word in masked.words], "text": masked.text, "untouched": [word.word for word in words]}))
