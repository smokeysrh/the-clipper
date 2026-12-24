#!/usr/bin/env bash
# Creates the local Whisper environment The Clipper uses for speech-to-text.
# faster-whisper, CTranslate2 and the CUDA libraries live here,
# outside the app, so the packaged engine stays small and a driver or CUDA
# change never touches it.
#
#   scripts/setup-local-whisper.sh [model]        default model: large-v3-turbo
#
# Environment:
#   THE_CLIPPER_WHISPER_HOME  install root (default ~/.local/share/the-clipper)
#
# Safe to re-run: it reuses the existing environment and only fills gaps.
set -euo pipefail

MODEL="${1:-large-v3-turbo}"
HOME_DIR="${THE_CLIPPER_WHISPER_HOME:-$HOME/.local/share/the-clipper}"
VENV="$HOME_DIR/whisper-venv"
PYTHON_VERSION="3.12"

mkdir -p "$HOME_DIR"

if [[ ! -x "$VENV/bin/python" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python "$PYTHON_VERSION" "$VENV"
  else
    "python$PYTHON_VERSION" -m venv "$VENV"
  fi
fi

install() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV/bin/python" "$@"
  else
    "$VENV/bin/python" -m pip install "$@"
  fi
}

# faster-whisper 1.2.x decodes audio through PyAV; PyAV 19 dropped an argument
# it passes, so keep PyAV below 17.
install "faster-whisper==1.2.1" "av>=14,<17"

# CTranslate2 loads cuBLAS 12 and cuDNN 9 by soname. The pip wheels carry them
# so no system CUDA toolkit is required; the engine puts them on the loader
# path when it starts the worker.
if command -v nvidia-smi >/dev/null 2>&1; then
  install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
else
  echo "No NVIDIA driver found: transcription will run on the CPU (slower)." >&2
fi

# Fetch the model now so the first clip job does not pay for the download.
LIBS="$(ls -d "$VENV"/lib/python3*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':' || true)"
LD_LIBRARY_PATH="${LIBS}${LD_LIBRARY_PATH:-}" "$VENV/bin/python" - "$MODEL" <<'PY'
import sys
from faster_whisper import WhisperModel

model = sys.argv[1]
print(f"Downloading Whisper model {model} (cached for later runs)...")
# CPU construction is enough to populate the cache; the GPU is used at run time.
WhisperModel(model, device="cpu", compute_type="int8")
print("Model ready.")
PY

echo "Local Whisper is ready: $VENV/bin/python"
