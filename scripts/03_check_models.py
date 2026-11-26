# -*- coding: utf-8 -*-
"""03_check_models.py —— 模型层自检：维度契约 + 各 stub 输出形状。

作用（骨架阶段）：**不下载任何权重**，只证明"接口形状/维度契约"是对的。
换真模型时，只要本脚本仍然 PASS，就说明上下游（Milvus 建库、pgvector、
检索打分、图谱属性）不用改一行。

检查项：
  M1  assert_dim_contract() 通过（视觉/文本表征都锁 1024，R8）
  M2  registry_snapshot() 覆盖 MODEL_REGISTRY 全部条目，且如实标 is_stub
  M3  三个 embedder：dim 属性 = 1024；实际输出向量长度 = 1024；单位模长（COSINE 前提）
  M4  同一输入两次编码 → 向量一致（伪代码确定性 = 可复现，真实模型需另测）
  M5  不同输入 → 向量不同（防止伪代码退化成常量向量，那样检索必然全 1.0）
  M6  grounding_dino.detect 输出字段齐全（bbox/category/conf/source_path）
  M7  sam2.segment 输出可渲染 mask/rgba（落 PNG，尺寸与 bbox 匹配）
  M8  ocr.read 输出 text/bbox；classify_domain 命中 stock 域名
  M9  people.parse 输出人体关键点点集
  M10 loftr.match 输出 inlier_ratio∈[0,1] 与 matches≥0，且同图自匹配强于异图
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from config import COLL_CLIP, COLL_DINO, VECTOR_DIM, MODEL_REGISTRY, MODELS_STUB  # noqa: E402
from core.models.registry import (all_models,  # noqa: E402
                                  assert_dim_contract, registry_snapshot)
from core.storage.milvus_client import vector_gateway  # noqa: E402
from core.schema.milvus_collections import COLLECTIONS  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  — ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def _norm(vec) -> float:
    return sum(v * v for v in vec) ** 0.5


def main() -> int:
    print("模型层自检（MODELS_STUB=%s，全程不加载权重）\n" % MODELS_STUB)

    # M1
    try:
        assert_dim_contract()
        check("M1 维度契约自检通过", True, f"dim={VECTOR_DIM}")
    except Exception as exc:  # noqa: BLE001
        check("M1 维度契约自检通过", False, str(exc))
        print("\n维度不对，后面不必看了。")
        return 1

    # M2
    snap = registry_snapshot()
    keys = {r["registry_key"] for r in snap}
    check("M2 registry_snapshot 覆盖 MODEL_REGISTRY",
          keys == set(MODEL_REGISTRY), f"{len(keys)}/{len(MODEL_REGISTRY)} 条")
    check("M2b snapshot 如实标 is_stub",
          all(r["is_stub"] == bool(MODELS_STUB) for r in snap),
          f"is_stub={MODELS_STUB}")

    m = all_models()

    # M3/M4/M5 三个 embedder
    cases = [
        ("embed_dino", m["embed_dino"],
         lambda o: o.embed_image("demo://a.png", (0, 0, 10, 10)),
         lambda o: o.embed_image("demo://b.png", (5, 5, 40, 40))),
        ("embed_clip", m["embed_clip"],
         lambda o: o.embed_image("demo://a.png", caption="运动鞋广告"),
         lambda o: o.embed_image("demo://b.png", caption="完全不同的另一张图")),
        ("embed_text", m["embed_text"],
         lambda o: o.embed_text("某品牌运动鞋 夏季促销 主图"),
         lambda o: o.embed_text("完全不同的文本")),
    ]
    for key, obj, maker, other_maker in cases:
        dim_attr = getattr(obj, "dim", None)
        v1 = maker(obj)
        v2 = maker(obj)
        v3 = other_maker(obj)
        check(f"M3 {key}.dim == {VECTOR_DIM}", dim_attr == VECTOR_DIM, f"dim={dim_attr}")
        check(f"M3b {key} 输出长度 == {VECTOR_DIM}", len(v1) == VECTOR_DIM, f"len={len(v1)}")
        n = _norm(v1)
        check(f"M3c {key} 单位模长（COSINE 前提）", abs(n - 1.0) < 1e-3, f"|v|={n:.6f}")
        check(f"M4 {key} 同输入可复现", v1 == v2)
        check(f"M5 {key} 异输入不退化为常量", v1 != v3)

    # collection 的 emb 字段维度与 embedder 一致（否则建库即废 / 写入即拒）
    dims = {}
    for name, spec in COLLECTIONS.items():
        emb = [f for f in spec["fields"] if f["name"] == "emb"]
        dims[name] = emb[0].get("dim") if emb else None
    check("M3d Milvus collection emb 维度全部 = 契约维度",
          all(d == VECTOR_DIM for d in dims.values()), str(dims))
    check("M3e collection 命名与检索路一致",
          COLL_DINO == "sj_dino_element" and COLL_CLIP == "sj_clip_element",
          f"{COLL_DINO} / {COLL_CLIP}")

    tmp = Path(tempfile.mkdtemp(prefix="sj-check-models-"))

    # M6 detector
    dets = m["detector"].detect("demo://ad1.png", ["背景图", "人物", "商品", "标识", "水印文字"])
    fields_ok = bool(dets) and all(
        {"bbox", "category", "conf", "source_path"} <= set(d.keys()) for d in dets)
    check("M6 detect 输出字段齐全且非空", fields_ok,
          f"{len(dets)} 框，样例键={sorted(dets[0]) if dets else '—'}")

    # M7 segmenter
    segs = m["segmenter"].segment("demo://ad1.png", dets[:3] if dets else [], width=1200, height=800)
    mask_ok = False
    if segs:
        p = m["segmenter"].render_mask_png(segs[0], str(tmp / "m.png"))
        q = m["segmenter"].render_rgba_png(segs[0], str(tmp / "r.png"))
        mask_ok = Path(p).exists() and Path(q).exists() and Path(p).stat().st_size > 0
    check("M7 segment 可渲染 mask/rgba PNG", mask_ok, f"{len(segs)} 个 mask")

    # M8 ocr
    items = m["ocr"].read("demo://ad1.png")
    ocr_ok = bool(items) and all({"text", "bbox"} <= set(i.keys()) for i in items)
    check("M8 ocr.read 输出 text/bbox", ocr_ok, f"{len(items)} 条文本")
    dom = None
    try:
        from core.models.stub_ocr import classify_domain
        dom = classify_domain("https://gettyimages.com/photo/1234567")
    except Exception as exc:  # noqa: BLE001
        check("M8b classify_domain 可用", False, str(exc))
    if dom is not None:
        check("M8b classify_domain 命中版权图库域名",
              dom.get("domain_type") == "copyright_stock", str(dom))

    # M9 people（人体部位分解：为"人物"元素提供几何；隐私合规不做身份识别）
    poses = m["body"].parse("demo://ad1.png", {"x": 100, "y": 60, "w": 300, "h": 600})
    parts_ok = bool(poses) and all({"part", "bbox", "conf", "source_path"} <= set(q.keys()) for q in poses)
    check("M9 people.parse 输出人体部位 bbox 集", parts_ok,
          f"{len(poses)} 个部位：{[q['part'] for q in poses]}")
    check("M9b people.parse 不产出身份标识（隐私合规）",
          all(q.get("identifier", "none").startswith("none") for q in poses))

    # M10 matcher
    self_m = m["matcher"].match("demo://a.png", "demo://a.png")
    diff_m = m["matcher"].match("demo://a.png", "demo://zzz.png")
    check("M10 loftr.match 输出字段与取值域",
          0.0 <= float(self_m["inlier_ratio"]) <= 1.0 and int(self_m["matches"]) >= 0
          and "backend" in self_m,
          f"self={self_m}")
    check("M10b 同图自匹配 ≥ 异图匹配",
          float(self_m["inlier_ratio"]) >= float(diff_m["inlier_ratio"]),
          f"self={self_m['inlier_ratio']:.3f} vs diff={diff_m['inlier_ratio']:.3f}")

    # 向量网关 mock 可用（形状一致性在这里再兜一次）
    vec = vector_gateway()
    vec.upsert(COLL_DINO, "chk-1", m["embed_dino"].embed_image("demo://chk.png"), {"class": "标识"})
    got = vec.get(COLL_DINO, "chk-1") if hasattr(vec, "get") else None
    check("M11 mock 向量库可回读（维度不匹配会被拒）",
          got is None or len(got.get("vector", [])) == VECTOR_DIM,
          "backend=%s" % getattr(vec, "backend", "?"))

    print("\n结果：%s" % ("全部通过 ✅" if not FAILS else f"{len(FAILS)} 项失败 ❌ -> {FAILS}"))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
