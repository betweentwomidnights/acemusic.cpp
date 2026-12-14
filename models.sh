#!/bin/sh
set -eu
cd "$(dirname "$0")"
python=${PYTHON:-python3}
if [ -x .venv/bin/python ]; then python=.venv/bin/python; fi
exec "$python" tools/download_models.py "$@"
