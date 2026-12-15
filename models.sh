#!/bin/sh
set -eu
cd "$(dirname "$0")"
for downloader in bin/acemusic-download-models native/target/release/acemusic-download-models; do
    if [ -x "$downloader" ]; then exec "./$downloader" "$@"; fi
done
python=${PYTHON:-python3}
if [ -x .venv/bin/python ]; then python=.venv/bin/python; fi
exec "$python" tools/download_models.py "$@"
