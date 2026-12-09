#!/usr/bin/env bash
# Resumable download of the Qwen4-35B-A3B weights + the DFlash2 drafter into this folder,
# mirroring SmallTide's scripts/download_qwen4.sh but with --repo swapped to the uncensored
# checkpoint. Auto-install is disabled in the image, so this is the explicit first step.
#
#   ./download.sh                     # defaults below
#   MODEL_DIR=models/foo ./download.sh
set -uo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_REPO="${MODEL_REPO:-kitaniai/Qwen4-35B-A3B-Uncensored-NVFP4}"
DRAFT_REPO="${DRAFT_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
# Must match SMALLTIDE_MODEL_DIR / SMALLTIDE_DFLASH2_DIR in .env (relative to /data).
OUT="$BASE/${MODEL_DIR:-models/Qwen4-35B-A3B-Unbound-NVFP4}"
DOUT="$BASE/${DRAFT_DIR:-models/Qwen4-35B-A3B-Dflash2}"
CURL=(curl -fL -C - --retry 5 --retry-delay 3 --continue-at -)

fetch() { # fetch <url> <dest>
  local url="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [[ -s "$dest" ]]; then
    echo "[skip] $(basename "$dest") already present ($(stat -c%s "$dest") bytes)"
    return 0
  fi
  echo "[get ] $url"
  "${CURL[@]}" "$url" -o "$dest" || { echo "[FAIL] $url"; return 1; }
}

FILES=(
  config.json
  generation_config.json
  hf_quant_config.json
  model.safetensors.index.json
  preprocessor_config.json
  processor_config.json
  video_preprocessor_config.json
  tokenizer_config.json
  tiktoken.model
  tokenizer-compat/tokenizer.json
  model-00001-of-00011.safetensors
  model-00002-of-00011.safetensors
  model-00003-of-00011.safetensors
  model-00004-of-00011.safetensors
  model-00005-of-00011.safetensors
  model-00006-of-00011.safetensors
  model-00007-of-00011.safetensors
  model-00008-of-00011.safetensors
  model-00009-of-00011.safetensors
  model-00010-of-00011.safetensors
  model-00011-of-00011.safetensors
)

echo "=== Qwen4 weights: $MODEL_REPO -> $OUT ==="
for f in "${FILES[@]}"; do
  fetch "https://huggingface.co/$MODEL_REPO/resolve/main/$f" "$OUT/$f" || exit 1
done

echo "=== DFlash2 drafter: $DRAFT_REPO -> $DOUT ==="
for f in config.json model.safetensors; do
  fetch "https://huggingface.co/$DRAFT_REPO/resolve/main/$f" "$DOUT/$f" || exit 1
done

echo "=== done ==="
du -sh "$OUT" "$DOUT"