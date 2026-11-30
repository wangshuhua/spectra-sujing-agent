# spectra-sam —— SAM 2 真实分割服务
#
# 基座选择理由（现场实测，不是猜的）：
#   机器 10.0.40.153 上已有 yolo26-ultralytics:latest = Python 3.11.10 + torch 2.8.0+cu128
#   + torchvision 0.23.0 + opencv + numpy + pillow，且 --gpus 下 A100 可用。
#   复用它能跳过"装 torch"（本机无法访问 pypi.org / huggingface.co，只有清华源可达）。
# 外网可达性实测（容器内 --network host）：
#   pypi.tuna.tsinghua.edu.cn  OK 0.98s
#   www.modelscope.cn          OK（权重走 ModelScope，不走 HF）
#   pypi.org / huggingface.co / github.com   FAIL
#   → 所以 pip 必须锁清华源，权重必须走 ModelScope，禁止在 Dockerfile 里 curl HF。
ARG BASE=yolo26-ultralytics:latest
FROM ${BASE}

ENV PYTHONUNBUFFERED=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app

# SAM 2 官方包（PyPI 上有 sam2；hydra 依赖链一并带上）
RUN pip install --no-cache-dir "hydra-core>=1.3.2" "iopath>=0.1.10" "setuptools>=68" "wheel" \
 && pip install --no-cache-dir --no-build-isolation "sam2>=1.1.0" \
 && pip install --no-cache-dir "fastapi>=0.110" "uvicorn>=0.29" "python-multipart>=0.0.9" \
 && python -c "import sam2, torch; print('sam2 import ok / torch', torch.__version__)"

COPY app/ /app/app/
RUN mkdir -p /app/weights /app/out /app/public

ENV SAM2_CKPT=/app/weights/sam2_hiera_base_plus.pt \
    SAM2_CFG=sam2_hiera_b+.yaml \
    DEVICE=cuda \
    PORT=8090 \
    OUT_DIR=/app/out \
    PUBLIC_DIR=/app/public

EXPOSE 8090
# 先确保权重就位再服务；缺权重时显式失败（不静默退化）
CMD ["bash", "-lc", "test -f \"$SAM2_CKPT\" || { echo \"[spectra-sam] 缺权重 $SAM2_CKPT，先跑 pull_weights.sh\"; exit 3; }; exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
