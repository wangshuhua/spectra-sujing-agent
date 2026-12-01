# spectra-embed —— 双塔表征服务镜像
#
# 基镜像选择说明：spectra-gdino:with-embed 是在 GPU 基础镜像上**已固化**了
# cn_clip==1.6.0 / ftfy / lmdb(cp311 wheel) 的派生层。重装 cn_clip 会触发 lmdb
# 源码编译，而容器内无 gcc/patch，apt 装 build-essential 在本机 15 分钟+ 未返回。
# 因此默认直接 FROM 这个派生镜像；若需从零重建，用 --build-arg BASE=<gpu基础镜像>
# 并解开下面的 pip 段（务必用 pip download wheel 的方式装 lmdb，别让它编译 sdist）。
ARG BASE=spectra-gdino:with-embed
FROM ${BASE}

WORKDIR /app
COPY embed_service.py /app/embed_service.py

# DINO_DIR=/weights_hub/dinov2-large（HF 目录，config.json 的 image_size 必须 518）
# CLIP_ROOT=/weights_dl（必须含**硬链**的 clip_cn_vit-h-14.pt，cn_clip 按文件名找权重）
ENV PORT=8092 \
    DEVICE=cuda \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    DINO_DIR=/weights_hub/dinov2-large \
    DINO_INPUT=518 \
    CLIP_ROOT=/weights_dl \
    VECTOR_DIM=1024

EXPOSE 8092
# 基镜像 spectra-gdino:with-embed 的 ENTRYPOINT 是 sleep（当初为 docker commit 固化依赖而设），
# 只写 CMD 会被解释成 `sleep -c ...` → "sleep: invalid option -- 'c'" 无限重启。
# 必须显式覆盖 ENTRYPOINT。
ENTRYPOINT ["/usr/local/bin/python", "-m", "uvicorn", "embed_service:app", "--host", "0.0.0.0", "--port", "8092"]
