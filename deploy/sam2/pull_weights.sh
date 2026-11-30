#!/usr/bin/env bash
# 从 ModelScope 拉 SAM 2 权重（本机 HF/github 不可达，ModelScope 可达已实测）
set -euo pipefail
DEST=${1:-./weights}
BASE="https://www.modelscope.cn/AI-ModelScope/sam2-hiera-base-plus/resolve/master"
mkdir -p "$DEST"
for f in sam2_hiera_base_plus.pt sam2_hiera_b+.yaml; do
  echo "==> $f"
  curl -fL --retry 3 --connect-timeout 15 -o "$DEST/$f" "$BASE/$f"
done
echo "==> sha256"
( cd "$DEST" && sha256sum sam2_hiera_base_plus.pt )
ls -l "$DEST"
