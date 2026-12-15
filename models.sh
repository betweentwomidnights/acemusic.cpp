#!/usr/bin/env bash
# Download the pinned ACE Music V1 Flash GGUFs with curl and verify their SHA-256. Use models.cmd on
# Windows without Git Bash.
# Usage: ./models.sh [--stage lm|dit|decoder]... [--namespace HF_USER] [--out DIR] [--replace] [--dry-run]
set -eu

REVISION="65bc2dedd29d98cb30d7158778360ad40d2d3f55"
MANIFEST_SHA256="e4b839b71cd8f5b78bfc80f80f0e3bf682be0b9809c52ded3c5de2c96c4c1678"
NAMESPACE="thepatch"
OUT="models"
STAGES=""
REPLACE=0
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --stage)
      case "${2:-}" in lm|dit|decoder) STAGES="$STAGES $2" ;; *) echo "unknown stage: ${2:-} (lm|dit|decoder)" >&2; exit 2 ;; esac
      shift ;;
    --namespace) NAMESPACE="${2:-}"; shift ;;
    --out) OUT="${2:-}"; shift ;;
    --replace) REPLACE=1 ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,4p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
  shift
done
case "$NAMESPACE" in ''|*[!A-Za-z0-9_-]*) echo "invalid Hugging Face namespace: $NAMESPACE" >&2; exit 2 ;; esac
case "$OUT" in
  [A-Za-z]:/*) if command -v wslpath >/dev/null 2>&1; then OUT=$(wslpath -u "$OUT"); fi ;;
esac

REPO="$NAMESPACE/ACE-Music-V1-Flash-GGUF"
URL="https://huggingface.co/$REPO/resolve/$REVISION"
want() { [ -z "$STAGES" ] || case " $STAGES " in *" $1 "*) true ;; *) false ;; esac; }
FILES="LICENSE LICENSE-APACHE-2.0.txt NOTICE"
if want lm; then FILES="$FILES lm-int8.gguf lm-int8/tokenizer.json"; fi
if want dit; then FILES="$FILES dit.gguf dit/tokenizer/tokenizer.json"; fi
if want decoder; then FILES="$FILES decoder.gguf"; fi

echo "$REPO@$REVISION"
echo "License: https://huggingface.co/$REPO/blob/$REVISION/LICENSE"
if [ "$DRY_RUN" -eq 1 ]; then
  for file in $FILES; do echo "[plan] $URL/$file -> $OUT/$file"; done
  exit 0
fi

if command -v sha256sum >/dev/null 2>&1; then sha256() { sha256sum "$1" | cut -d' ' -f1; }
elif command -v shasum >/dev/null 2>&1; then sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
else echo "sha256sum or shasum is required" >&2; exit 1; fi

mkdir -p "$OUT"
# The manifest is pinned by hash, and it pins every file. Its lines end in CRLF.
manifest="$OUT/SHA256SUMS.part"
curl -fsSL --retry 3 -o "$manifest" "$URL/SHA256SUMS"
if [ "$(sha256 "$manifest")" != "$MANIFEST_SHA256" ]; then
  rm -f "$manifest"; echo "unexpected checksum manifest" >&2; exit 1
fi
expected() { tr -d '\r' < "$manifest" | awk -v f="$1" '$2 == f { print $1 }'; }

for file in $FILES; do
  dst="$OUT/$file" part="$OUT/$file.part" sum=$(expected "$file")
  if [ -z "$sum" ]; then echo "missing checksum for $file" >&2; exit 1; fi
  if [ -f "$dst" ]; then
    if [ "$(sha256 "$dst")" = "$sum" ]; then echo "[verified] $file"; continue; fi
    if [ "$REPLACE" -ne 1 ]; then
      echo "$dst differs from this release; use --replace or a separate --out" >&2; exit 1
    fi
  fi
  mkdir -p "$(dirname "$dst")"
  if [ -f "$part" ]; then echo "[resume] $file"; else echo "[download] $REPO/$file"; fi
  curl -fL --retry 3 --continue-at - -o "$part" "$URL/$file"
  if [ "$(sha256 "$part")" != "$sum" ]; then
    rm -f "$part"; echo "checksum mismatch for $file" >&2; exit 1
  fi
  mv -f "$part" "$dst"
done
mv -f "$manifest" "$OUT/SHA256SUMS"
echo "[done] ACE Music V1 Flash -> $OUT/"
