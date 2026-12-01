#!/usr/bin/env bash
# 在 153 上执行：准备双塔离线加载所需的目录结构。
# 三个坑全部在这里落地（详见 embed_service.py 文件头）：
#   1) DINOv2 的 HF config.json 里 image_size 必须 518（pos_embed 1370 = 37*37 + cls/register）
#   2) safetensors 用**硬链** ln，不用 ln -s —— transformers 不跟随软链
#   3) cn_clip 按文件名找权重：download_root 下必须存在 clip_cn_vit-h-14.pt
set -euo pipefail
SRC=/root/sw/spectra-sam/weights_all
HUB=/root/sw/weights_hub/dinov2-large
DL=/root/sw/weights_dl

mkdir -p "$HUB" "$DL"

# --- DINOv2 ---
[ -f "$SRC/dinov2_large.safetensors" ] || { echo "缺少 $SRC/dinov2_large.safetensors"; exit 1; }
ln -f "$SRC/dinov2_large.safetensors" "$HUB/model.safetensors"
cat > "$HUB/config.json" <<'JSON'
{
  "model_type": "dinov2",
  "architectures": ["Dinov2Model"],
  "hidden_size": 1024,
  "num_hidden_layers": 24,
  "num_attention_heads": 16,
  "intermediate_size": 4096,
  "patch_size": 14,
  "image_size": 518,
  "hidden_act": "gelu",
  "layer_norm_eps": 1e-06,
  "num_register_tokens": 4
}
JSON
echo "[ok] $HUB  (image_size=518, 硬链 safetensors)"

# --- Chinese-CLIP ---
[ -f "$SRC/clip_cn_vit-h-14.pt" ] || { echo "缺少 $SRC/clip_cn_vit-h-14.pt"; exit 1; }
ln -f "$SRC/clip_cn_vit-h-14.pt" "$DL/clip_cn_vit-h-14.pt"
echo "[ok] $DL/clip_cn_vit-h-14.pt  (硬链)"

ls -li "$HUB/model.safetensors" "$DL/clip_cn_vit-h-14.pt"
