#!/bin/zsh
# Download Bonsai-27B (1-bit MLX) from Hugging Face and produce the text-only
# copy that gets bundled into the app at Model/Bonsai-27B-1bit/.
#
#   scripts/fetch_model.sh            # download + strip, keep the download
#   scripts/fetch_model.sh --clean    # ...and delete the 5 GB download after
set -euo pipefail

REPO="prism-ml/Bonsai-27B-mlx-1bit"
ROOT="${0:A:h:h}"
DL="$ROOT/.model-download/Bonsai-27B-mlx-1bit"
OUT="$ROOT/Model/Bonsai-27B-1bit"

FILES=(LICENSE.txt NOTICE.txt chat_template.jinja config.json
       tokenizer.json tokenizer_config.json model.safetensors)

mkdir -p "$DL"
for f in $FILES; do
  echo "fetching $f"
  curl -fL --retry 5 -C - -o "$DL/$f" "https://huggingface.co/$REPO/resolve/main/$f"
done

python3 -I "$ROOT/scripts/strip_vision.py" "$DL" "$OUT"

if [[ "${1:-}" == "--clean" ]]; then
  rm -rf "$ROOT/.model-download"
fi
echo "model ready at $OUT"
