# spectra-gdino —— 开放词汇检测（GroundingDINO Swin-T OGC 官方实现）
#
# 基座：复用 spectra-sam:sam2-real（已含 torch2.8+cu128 / sam2 / opencv / supervision），
#       不在已验证的 SAM 镜像上原地叠依赖，避免把 ①②④ 的既成结果置于风险。
# 依赖来源：pip 只走清华源（外网 pypi.org 不可达）。
# 权重来源：ModelScope（HF 直连不通；hf-mirror 可用但权重是官方 ogc 格式，HF 实现读不了）。
ARG BASE=spectra-sam:sam2-real
FROM ${BASE}

ENV PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    WORK_DIR=/work \
    GD_PORT=8091

# ⚠ spectra-sam:sam2-real 镜像里【没有】transformers —— 之前 sessions 里那些
#   transformers/timm/kornia/... 全是 docker exec 临时 pip 装的，只活在容器层，
#   compose 重建就没了。这里必须把 GD 的依赖真正烤进镜像。
# yapf / pycocotools 是官方包 slconfig.py、visualizer.py 的硬 import（不为它们就得改源码）
# ms_deform_attn 的自定义 C++/CUDA 扩展编译不了 → 官方包自带纯 PyTorch 回退路径（慢但正确）
# 官方包 import 链的完整第三方依赖（逐个撞出来的清单，一次锁全）：
#   addict/termcolor → util/slconfig.py, util/logger.py
#   yapf             → util/slconfig.py（格式化 config 用）
#   pycocotools      → util/visualizer.py
#   matplotlib       → util/visualizer.py
#   timm / supervision / opencv → 基础镜像已有，这里用 >= 保底不降级
# ipdb 只在 breakpoint 分支里 import，不在模块级 → 不装
RUN pip install --no-cache-dir \
      "transformers>=4.49,<5" "addict" "termcolor" "yapf" "pycocotools" \
      "matplotlib" "opencv-python-headless>=4.8" "supervision>=0.20" "timm>=1.0" \
 && python -c "import transformers; print('transformers', transformers.__version__)"

# ⚠ 顺序敏感：mkdir 必须在 COPY 之前。
#   先 COPY 再 mkdir -p /work/weights 会把已复制进来的内容"盖"成空目录
#   （2026-11-30 实测踩过：镜像里 /work/weights 是空的，容器无限重启）。
# 权重不烤进镜像层：694MB + 420MB 让镜像体积失控，改为 compose 只读挂载。
RUN mkdir -p /work/out
COPY official/groundingdino/ /work/groundingdino/
COPY official/bert-base-uncased/config.json \
     official/bert-base-uncased/vocab.txt \
     official/bert-base-uncased/tokenizer_config.json \
     /work/bert-base-uncased/
COPY gd_service.py gd_deform_fallback.py /work/
COPY gd_verify.py /work/gd_verify.py
RUN mkdir -p /work/bert-base-uncased \
 && test -f /work/groundingdino/models/GroundingDINO/groundingdino.py \
 && test -f /work/bert-base-uncased/vocab.txt

# import 链在构建期就验掉（必须在 COPY official/ 之后，否则源码还没进来）
COPY import_chain_check.py /work/import_chain_check.py
RUN python /work/import_chain_check.py \
 && python -c "import sys; sys.path.insert(0,'/work'); import gd_deform_fallback as f; print(f.install())"

EXPOSE 8091
# WORKDIR 必须是 /work：uvicorn 按 cwd 解析 gd_service 模块
WORKDIR /work
CMD ["bash", "-lc", "test -f /work/weights/groundingdino_swint_ogc.pth || { echo '[spectra-gdino] 缺权重 groundingdino_swint_ogc.pth（compose 需挂载 ./weights）'; exit 3; }; exec python -m uvicorn gd_service:app --host 0.0.0.0 --port ${GD_PORT}"]
