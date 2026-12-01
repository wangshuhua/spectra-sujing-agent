"""多模态模型统一协议 + 确定性伪 embedding 工具。

本轮约定（用户要求）：**不下载权重**，全部由 stub_*.py 伪代码替代。
接真实权重时：把 stub 换成实现、`MODELS_STUB=false`，协议不变、上下游零改动。

关键纪律：
- 维度锁 1024（§3.2 / R8），且**归一化后输出**（配合 Milvus COSINE）。
- 伪 embedding 必须由 (seed, 输入指纹) 确定，不能每次随机——否则检索冒烟测试结果不可复现，
  也做不到"同一元素重复入库幂等"。
"""
from __future__ import annotations

import hashlib
from typing import List, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from config import DEVICE, MODELS_STUB, STUB_SEED, VECTOR_DIM


@runtime_checkable
class Detector(Protocol):
    """开放词汇检测（Grounding DINO 1.5）：文本 prompt 指哪找哪，出 bbox。"""

    name: str

    def detect(self, image_path: str, prompts: Sequence[str]) -> List[dict]:
        ...


@runtime_checkable
class Segmenter(Protocol):
    """分割出掩膜（SAM 2）：bbox/point prompt → mask。"""

    name: str

    def segment(self, image_path: str, prompts: Sequence[dict]) -> List[dict]:
        ...


@runtime_checkable
class OcrEngine(Protocol):
    """OCR + 水印文字（PaddleOCR PP-OCRv5）。"""

    name: str

    def read(self, image_path: str) -> List[dict]:
        ...


@runtime_checkable
class BodyParser(Protocol):
    """人体/肖像定位（PeopleSerif）。**只做定位，不做身份识别。**"""

    name: str

    def parse(self, image_path: str) -> List[dict]:
        ...


@runtime_checkable
class Embedder(Protocol):
    """表征模型：图像/文本 → 1024d 归一化向量。"""

    name: str
    dim: int

    def embed_image(self, image_path: str, bbox: Tuple[float, float, float, float] | None = None) -> List[float]:
        ...

    def embed_text(self, text: str) -> List[float]:
        ...


@runtime_checkable
class Matcher(Protocol):
    """局部特征几何校验（EfficientLoFTR）：产出内点率 + 匹配对数。"""

    name: str

    def match(self, path_a: str, path_b: str) -> dict:
        ...


# ---------------------------------------------------------------------------
# 确定性伪 embedding
# ---------------------------------------------------------------------------
# 伪向量来源标记：占用**第 dim+1 维**（契约维度之外）并把该维从随机/偏置生成里排除。
#   为什么不能占前 dim 维里的某一维：标记是个常数值，点积里恒定贡献 0.9²=0.81 的地板，
#   实测任意两条伪向量相似度都被顶到 ~0.81，前缀信号完全被淹掉（第一版错在此）；
#   而单独赋 0.9 又会被后面的前缀偏置循环命中同一维而覆盖掉。
#   放到 dim+1 之后：向量长度本身就是标记，相似度比较仍只用前 dim 维，互不干扰。
#
# ★ 作用域边界（第二轮踩到的坑）：这个标记只在**进程内**有效。
#   入库时 `upsert()` 只写前 dim 维（索引 schema 锁死 1024，R8），标记维落库即被丢弃，
#   所以从向量库读回来的向量**恒为 dim 维、恒判不出真伪**。
#   检索侧必须改用 `VectorGateway.stored_vector_is_pseudo()`（判源位在入库时就地记账），
#   直接把 `can_reuse_stub_query(peek(...))` 当判据 = 永远判成"真向量"。
#   为什么必须做到这个程度：调用方跨 4 处（retrieval/graph/agent/tools + embed），
#   任何一处只看调用时的配置开关都会漏 —— 库里躺着的可能是上一次 stub 运行留下的伪向量，
#   拿真向量去查它，相似度恒为 ~0，看起来像"模型召回差"，实际是数据串味。
PSEUDO_MARKER_VALUE = 0.9


# 伪向量内部构造参数：只在"确定性 + 单位化 + 可测前缀单调"这三条契约下取值，
# 改动任一项都要重跑 test/test_vector_provenance.py 的实测数字。
RANDOM_BASE_GAIN = 0.05        # 随机基底缩放。作用不是"制造相似差"，而是**消符号碰撞噪声**：
                               #  基底归 0 时向量退化成 32 维符号串，无关指纹因随机同号碰撞
                               #  虚高到均值 −0.01 但**标准差 0.18**（p99 ≈ +0.36），
                               #  和 L=8 档（+0.24）完全重叠 —— 无关串会冒充同源。
                               #  实测 sd：g=0.02→0.184，0.05→0.173，0.08→0.156，0.15→0.11。
                               #  0.05 是"自匹配天花板(0.93)"与"碰撞噪声(0.17)"的折中。
PSEUDO_PREFIX_BIAS = 1.0       # 每个前缀字符的偏置幅度（L 个公共前缀 → 点积贡献 ∝ L）
PREFIX_BIAS_SLOTS = 32         # 参与前缀偏置的最大字符数；同时决定自相似度天花板。
                               #  上限是 dim/4（1024 → 256）：见 _prefix_slot() 的二次同余推导。


def pseudo_vector_vtag(dim: int = VECTOR_DIM) -> int:
    """标记维度下标 = 契约维度**之后**那一维。

    为什么不能占前 dim 维（第一版错在此）：标记是个常数值，点积里恒定贡献
    0.9²=0.81 的地板，实测任意两向量相似度都被顶到 ~0.81，
    前缀信号（±0.05）完全被淹掉 —— 相似性语义直接失效。
    放 dim+1 后：相似度比较天然只用前 dim 维，地板消失；
    而向量长度本身（dim+1）就是来源标记，不丢信息。
    """
    return dim


def can_reuse_stub_query(vector) -> bool:
    """**进程内**这条向量是否由伪代码生成（长度 dim+1 且末维带标记）。真模型向量返回 False。

    ⚠ 别拿它判"库里那条向量"：入库只保留前 dim 维，判源位不落索引，
    从库里读回来的向量对它恒返回 False。库内判源请用
    `core.storage.VectorGateway.stored_vector_is_pseudo()`。
    """
    v = np.asarray(vector, dtype="float32")
    if v.ndim != 1:
        return False
    if v.shape[0] == VECTOR_DIM:
        return False                       # 长度正好等于契约维度 → 真模型输出
    if v.shape[0] < VECTOR_DIM:
        return False
    if v.shape[0] == VECTOR_DIM + 1:
        return bool(abs(float(v[VECTOR_DIM])) >= PSEUDO_MARKER_VALUE * 0.5)
    return False                           # 其它长度交给维度校验去报错


def _prefix_slot(k: int, dim: int) -> int:
    """第 k 个前缀字符的槽位。

    用 `step·k² (mod dim)`（step 取奇数，此处 step=1）：
    1. 与线性映射 `step·k` 的区别 —— 线性式在 k 超过 dim/step 时**必然二次撞车**
       （step=1、dim=1024 时 k=1 与 k=33 都落在 0）；二次式差分为
       `(k+1)²−k² = 2k+1`（恒奇数），在 2 的幂维度下不回到 0，
       故 k < dim/4 时槽位两两不同（实测 step∈{1,3,5,…,47} 在 K≤32 时全部 32/32 不撞）。
    2. 原实现 `7919·k % 1024` 恰好因为 7919 是奇数、且只取到 k=24（< 1024/7919 的
       同余周期）才没出事，属于"参数走运"；换成偶数步进立刻撞车。
    槽位撞车的后果不是理论洁癖：撞到同一维的两个前缀字符同号相加/异号相消，
    "公共前缀越长越相似"会非单调地抖动，跨批次冒烟结果就没法比对。
    """
    return (k * k) % dim


def pseudo_vector(fingerprint: str, dim: int = VECTOR_DIM, seed: int = STUB_SEED) -> List[float]:
    """由 (seed, 指纹) 生成**确定性**向量，用于骨架冒烟（**不是**语义表征）。

    三条契约，都有对应的回归测试：

    1. **跨进程可复现**：种子来自 sha256，**不用内置 hash()**。
       Python 对 str 的 hash() 受 PYTHONHASHSEED 随机化，同一指纹在每个新进程里都会变
       → 进程 A 入库、进程 B 检索时向量完全对不上，跨天重跑与多副本部署必然串味
       （原实现正是这样，实测同指纹两次运行相似度 ~0.00）。
    2. **前 dim 维单位化**，来源标记单独放第 dim+1 维：既保证前 dim 维的点积就是
       余弦（不会被标记维的常量地板污染），又让"向量长度 = dim+1"本身成为来源标记。
    3. **同源前缀单调**（构造性，非语义）：见下方"前缀偏置用固定投影"的推导与实测曲线。

    ⚠ 别把它当语义相似度用于判级 —— 语义相似度的真值验证走 UC-07/UC-08（真双塔），
    伪向量的作用边界止于"链路通不通 + 同源是否排前面"。
    """
    fp_bytes = fingerprint.encode("utf-8")
    seed_int = int.from_bytes(hashlib.sha256(f"{seed}|{fp_bytes!r}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed_int)
    out_dim = dim + 1                       # 前 dim 维是表征，最后一维是来源标记
    m = pseudo_vector_vtag(dim)

    base = rng.standard_normal(out_dim).astype("float32")
    base[m] = 0.0                           # 标记维不参与随机分量
    base[:m] *= RANDOM_BASE_GAIN            # 随机基底整体压小，给前缀偏置让出量级

    # 前缀偏置用**固定投影**：第 k 个字符的落点只由 k 决定（与内容无关），内容只决定符号。
    # 于是两条指纹的**公共前缀**逐字符贡献完全相同的分量，点积里严格按公共前缀长度单调增长；
    # 分岔之后的字符落点与符号都不同，只做噪声抵消。
    #   分子 = PBIAS²·L(公共前缀长度) − RANDOM_BASE_GAIN²·(dim−K)
    #   分母 = PBIAS²·K + RANDOM_BASE_GAIN²·(dim−K)
    #   → L=K 时 ≈1（同指纹必自匹配），L=0 时由随机基底主导（实测均值 ~−0.02）。
    #   注意随机项只落在 dim−K 个"非槽位"维上，所以基底不能压到 0，
    #   否则无关串之间会因槽位符号随机碰撞而虚高（实测 gain=0.02 时 p99 ~0.2）。
    # 对比反例（两版都实测过）：落点取 sha256(前缀) 时每个前缀散到不同维度，
    # 24 字符公共前缀只把相似度从 0.034 抬到 0.083；
    # 另一版把归一化后的 body 又乘了 sqrt(1−标记²)=0.4359，
    # 于是同指纹自相似度被压成 0.4359²=0.19，链路冒烟直接不命中。
    max_k = min(len(fp_bytes), PREFIX_BIAS_SLOTS)
    for k in range(1, max_k + 1):
        idx = _prefix_slot(k, m)
        sign = 1.0 if fp_bytes[k - 1] % 2 else -1.0
        base[idx] += sign * PSEUDO_PREFIX_BIAS

    # 归一化**只作用在前 dim 维**，再把标记维拼回去。
    # 反例（第一版就是这么写错的）：整向量一起归一化会把标记值从 0.9 缩到 ~0.028，
    # 检测阈值永远打不中，标记形同不存在。
    body = base[:m]
    norm = float(np.linalg.norm(body))
    if norm == 0:
        norm = 1.0
    out = np.empty(out_dim, dtype="float32")
    # 前 dim 维单位化。**只归一化，不再乘任何系数**
    # 反例（第二版错在此）：写成 body/norm*sqrt(1−0.9²)=0.4359，
    # 同指纹自相似度被压成 0.4359²=0.19，冒烟链路自查直接不命中。
    out[:m] = body / norm
    out[m] = PSEUDO_MARKER_VALUE
    return out.tolist()


def fingerprint(*parts) -> str:
    joined = "|".join(str(p) for p in parts if p not in (None, ""))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:32]


def stub_active() -> bool:
    """当前是否处于伪代码模型模式。"""
    return MODELS_STUB


def require_real_model(feature: str) -> None:
    """真实权重缺失时的显式失败点（而不是静默出假结果冒充真模型）。"""
    if MODELS_STUB:
        raise NotImplementedError(
            f"{feature} 目前为伪代码 stub。接入真实权重后设 MODELS_STUB=false，"
            f"参见 core/models/README.md 与 requirements-models.txt。"
        )


__all__ = [
    "Detector", "Segmenter", "OcrEngine", "BodyParser", "Embedder", "Matcher",
    "pseudo_vector", "fingerprint", "stub_active", "require_real_model",
    "can_reuse_stub_query", "PSEUDO_MARKER_VALUE", "pseudo_vector_vtag",
    "RANDOM_BASE_GAIN", "PSEUDO_PREFIX_BIAS", "PREFIX_BIAS_SLOTS",
    "DEVICE", "VECTOR_DIM",
]
