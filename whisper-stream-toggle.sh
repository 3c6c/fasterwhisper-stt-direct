#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -f "$SCRIPT_DIR/venv/bin/activate" ]; then
    source "$SCRIPT_DIR/venv/bin/activate"
fi

CUBLAS_LIB=$(find "$SCRIPT_DIR/venv/lib" -type d -path "*/nvidia/cublas/lib" 2>/dev/null | head -n 1)
CUDNN_LIB=$(find "$SCRIPT_DIR/venv/lib" -type d -path "*/nvidia/cudnn/lib" 2>/dev/null | head -n 1)

if [ -n "$CUBLAS_LIB" ] && [ -n "$CUDNN_LIB" ]; then
    export LD_LIBRARY_PATH="$CUBLAS_LIB:$CUDNN_LIB:$LD_LIBRARY_PATH"
fi

exec python3 "$SCRIPT_DIR/whisper_stream.py" --toggle "$@"
