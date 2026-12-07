#!/bin/bash
# venv and CUDA lib path are set up by ensure_environment() in whisper_stream.py
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/whisper_stream.py" --toggle "$@"
