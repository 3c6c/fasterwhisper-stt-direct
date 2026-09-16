#!/bin/bash
# Toggle script for continuous headless Whisper voice dictation

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="$SCRIPT_DIR/venv/bin/activate"

if [ -f "$VENV_PATH" ]; then
    source "$VENV_PATH"
fi

export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.14/site-packages/nvidia/cublas/lib:$VIRTUAL_ENV/lib/python3.14/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH"

# Run with --toggle so subsequent hotkey presses start / stop dictation
python3 "$SCRIPT_DIR/whisper_stream.py" --toggle "$@"
