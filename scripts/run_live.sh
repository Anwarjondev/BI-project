#!/bin/bash
# Real vaqt label ko'rish (to'g'ri iCloud yo'l)
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"
export PYTHONPATH=.
if [ -x "$ROOT/.venv/bin/python" ]; then
	PYTHON_BIN="$ROOT/.venv/bin/python"
elif [ -x "$ROOT/vehicle_counter/bin/python" ]; then
	PYTHON_BIN="$ROOT/vehicle_counter/bin/python"
else
	PYTHON_BIN="python3"
fi
exec "$PYTHON_BIN" counting/demo_live.py "$@"
