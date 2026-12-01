# 多模态模型接入说明（本轮为伪代码）

用户约定：**本轮不下载模型权重**，`core/models/stub_*.py` 以伪代码替代，
保证全链路（ZIP→分解→入库→检索→证据→CSV）可在无 GPU / 无公网环境下跑通冒烟。

## 协议
所有实现满足 `core/models/base.py` 的 Protocol：`Detector` / `Segmenter` / `OcrEngine`
/ `BodyParser` / `Embedder` / `Matcher`。换实现只改 `registry.py`，上下游零改动。

## 接入真实权重的步骤
1. 安装依赖（按节点分开装，见根目录 `requirements-models.txt`）：
   ```bash
   .venv/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple/ -r requirements-models.txt
   ```
2. 在同目录新增 `real_<name>.py`，实现同一 Protocol（各 stub 文件头部已写明真实调用姿势）。
3. 在 `registry.py` 的 getter 里按 `MODELS_STUB` 分支返回真实实现。
4. `.env` 设 `MODELS_STUB=false`、`DEVICE=cuda`。
5. 跑 `scripts/03_check_models.py` 校验维度契约（必须 1024、COSINE）：
   `assert_dim_contract()` 会在启动时拦截维度漂移（R8）。

## 能力位对照（技术方案 §2 组件总表）
| 能力位 | stub 文件 | 真实模型 | 服务节点 |
|---|---|---|---|
| 开放词汇检测 | `stub_grounding_dino.py` | Grounding DINO 1.5（备选 OWLv2 / YOLO-World） | spectra-decompose |
| 分割掩膜 | `stub_sam2.py` | SAM 2 hiera-base-plus（CPU 兜底 MobileSAM/FastSAM） | spectra-decompose |
| OCR/水印 | `stub_ocr.py` | PaddleOCR PP-OCRv5（CPU 兜底 RapidOCR） | spectra-decompose |
| 人体定位 | `stub_people.py` | PeopleSerif（**不做身份识别**） | spectra-decompose |
| 全局表征 | `stub_dinov2.py` | DINOv2 ViT-L/14 reg · 1024d | spectra-embed |
| 跨模态表征 | `stub_chinese_clip.py` | Chinese-CLIP ViT-H-14 · 1024d | spectra-embed |
| 文本表征 | `stub_bge_m3.py` | bge-m3 · 1024d（网关或本地） | spectra-embed |
| 几何校验 | `stub_loftr.py` | EfficientLoFTR（备选 SuperPoint+SuperGlue） | spectra-loftr |

## 伪代码的确定性约定（重要）
伪 embedding 由 `(STUB_SEED, 输入指纹)` 决定（sha256 播种，**跨进程可复现**，不用受
`PYTHONHASHSEED` 随机化的内置 `hash()`），且**共享指纹前缀越长 → 向量越近**
（实测：自相似度 1.0；8 字符公共前缀 ≈0.33；无前缀 ≈−0.04）。这是**同源**信号而非语义信号。
另外伪向量长度是 `VECTOR_DIM+1`：多出的一维是**来源标记**，检索侧据此
（`can_reuse_stub_query()`）判断库里那条向量是不是伪的 —— 真/伪向量相似度恒 ~0，
混用会表现为"换了真模型后全员不命中"，被误判成模型召回差。
这样冒烟测试可以真的验证"同源元素召回排名靠前""灰色带元素进 Agent"等语义，
而不是拿随机噪声自欺。`STUB_SEED` 改值即可换一批可复现的伪特征。
