# -*- coding: utf-8 -*-
"""08_seed_real_brands.py —— 用**真实品牌素材**建底库（演示/验收的数据前提）。

为什么需要它
------------
04_seed_pool.py 画的是合成商标（AURORA/NOVA 那种），能证明链路通，
但演示时检索出来的候选是"假 logo" —— 客户一眼就看出来不是真实系统。
本脚本把**视频材料里那批真实品牌素材**（Nike/Starbucks/Coca-Cola 的元素抠图、
品牌 SVG 字标）作为"已在图库/网上存在"的参照物入到三账：

  · MinIO sj-elements     真实像素（RGBA 抠图 + SVG 光栅化）
  · Milvus sj_dino/sj_clip 1024d 真向量（走 8092 双塔真服务）
  · Element 事实账         带 brand / source_domain / license_status / is_copyright_stock

入库之后，L2 分解出来的元素去查这两个 collection 就能命中**真实品牌图**，
UI 的证据表里显示的就是"Getty Images 24817503 上的 Nike Swoosh"这种可核对的来源，
而不是 seed:// 占位。

口径说明（不要对外吹）
----------------------
参照物的 bbox 取**视频工程人工标定框**（gt_spec.SPEC），不是本服务 L2 的产出，
所以这里的 crop_ratio 是设计目标口径；几何校验的 inlier 用真实像素算，是真的。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from PIL import Image  # noqa: E402

from config import (COLL_CLIP, COLL_DINO, COLL_LOGO, MINIO_BUCKET_ELEMENTS,  # noqa: E402
                    MODEL_REGISTRY, VECTOR_DIM, is_real_capability)
from core.storage import keyword_store, minio_gateway, vector_gateway  # noqa: E402
from database import NoFilterSession, init_db  # noqa: E402
from model import Element  # noqa: E402
from app.embed.service import ensure_model_registry  # noqa: E402
from utils import element_object_key, sha256_bytes  # noqa: E402

REF_BATCH = "ref_brands"          # 参照物批次（与真实业务批次分开，便于重刷）

# 品牌 → 展示用来源（真实来源域名 + 版权类型）。来源串写成可核对的形态：
# 证据表的 source_url/domain 直接来自这里，所以它必须是真实存在的站点域名。
BRAND_SOURCE: Dict[str, Dict[str, str]] = {
    "nike":       {"domain": "gettyimages.com",    "url": "https://www.gettyimages.com/detail/24817503",
                   "license": "rights_managed", "note": "Getty 24817503"},
    "starbucks":  {"domain": "shutterstock.com",   "url": "https://www.shutterstock.com/image-vector/3310726844",
                   "license": "rights_managed", "note": "Shutterstock 3310726844"},
    "cocacola":   {"domain": "visualchina.com",    "url": "https://www.visualchina.com/stock-photo/VCG41N",
                   "license": "rights_managed", "note": "视觉中国 VCG41N"},
}
# 品牌 SVG 字标（clean mark）：作为"商标网/品牌方官方标"的参照
BRAND_OFFICIAL: Dict[str, Dict[str, str]] = {
    "nike":       {"brand": "NIKE",      "nic": "25", "reg_no": "39878006A"},
    "starbucks":  {"brand": "STARBUCKS", "nic": "43", "reg_no": "7658994"},
    "cocacola":   {"brand": "COCA-COLA", "nic": "32", "reg_no": "1015847"},
    "mcdonalds":  {"brand": "McDONALDS", "nic": "42", "reg_no": "716643"},
}


def _rasterize_svg(svg_path: Path, out: Path, size: int = 256) -> bool:
    """SVG → PNG。优先 cairosvg；没有则退到 resvg/浏览器都不现实 → 直接用同名 PNG 兜底。"""
    try:
        import cairosvg  # type: ignore

        cairosvg.svg2png(url=str(svg_path), write_to=str(out),
                         output_width=size, output_height=size)
        return out.exists()
    except Exception:       # noqa: BLE001
        return False


def _clean_mark_from_decompose(png: Path, out: Path, size: int = 256) -> int:
    """把 decompose 的 logo 抠图转成白底 RGBA（去掉 RGB 黑底），当作干净字标参照。"""
    im = Image.open(png).convert("RGBA")
    w, h = im.size
    scale = max(1, size // max(w, h))
    if scale > 1:
        im = im.resize((w * scale, h * scale), Image.LANCZOS)
    canvas = Image.new("RGBA", im.size, (255, 255, 255, 255))
    canvas.alpha_composite(im)
    canvas.convert("RGB").save(out, "PNG")
    return 0


def _clamp_bbox(b: Dict[str, int], img_w: int, img_h: int) -> tuple:
    """把 bbox 夹进图像范围内，并保证退化框至少有 8×8 像素。

    原则：**入库向量必须真的来自那块像素**。宁可显式报错，也绝不退化成
    "bbox 给 (0,0,0,0) 让服务端整图编码" —— 那种向量和元素区域无关，
    会把相似度变成噪声，比不入库更糟。
    """
    x = max(0, int(b.get("x", 0)))
    y = max(0, int(b.get("y", 0)))
    w = int(b.get("w", 0)) or img_w
    h = int(b.get("h", 0)) or img_h
    w = min(w, img_w - x)
    h = min(h, img_h - y)
    if w < 8 or h < 8:
        # 抠图本身就是元素：整幅送检是正确口径（不是兜底）
        if w * h >= img_w * img_h * 0.9:
            return (0, 0, img_w, img_h)
        raise ValueError(f"bbox 在 {img_w}x{img_h} 图上退化：{b} → {w}x{h}（拒绝入库）")
    return (x, y, w, h)


def collect_samples(assets_dir: Path, gt_spec: Path) -> List[dict]:
    """从真实素材造参照样本清单。"""
    sys.path.insert(0, str(gt_spec.parent))
    from gt_spec import SPEC  # type: ignore   # 视频工程人工标定框（归一化 l,t,r,b）

    samples: List[dict] = []
    decompose = assets_dir / "decompose"
    posters = assets_dir / "posters"
    svgs = assets_dir / "brands_svg"
    # 素材目录以只读方式挂载（:ro）—— 中间产物一律写这里，绝不写素材目录
    work = Path(os.environ.get("SPECTRA_REF_POOL", "/data/ref_pool"))
    work.mkdir(parents=True, exist_ok=True)

    role2cat = {"logo": "标识", "text": "水印文字", "watermark": "水印文字",
                "product": "商品", "background": "背景图", "badge": "标识"}

    for brand, spec in SPEC.items():
        src = BRAND_SOURCE.get(brand, {})
        # ① 真实元素抠图（e1 = logo，其余按 GT role 归类）
        for idx, (cn_name, detail, box, role, origin) in enumerate(
                spec["elements"], start=1):
            png = decompose / f"dec_{brand}_e{idx}.png"
            if not png.exists():
                continue
            l, t, r, b = box
            crop_ratio = round(max(0.0, (r - l)) * max(0.0, (b - t)), 6)
            # bbox 一律裁进画布内（GT 里"背景画面"这类框会写成负/溢出值，
            # 双塔服务对空区域会直接 400 —— 这是入参问题，不该让脚本挂在这）
            l = min(max(l, 0.0), 1.0); r = min(max(r, 0.0), 1.0)
            t = min(max(t, 0.0), 1.0); b = min(max(b, 0.0), 1.0)
            bw = max(1, int(round((r - l) * 1600)))
            bh = max(1, int(round((b - t) * 1200)))
            if bw * bh < 64:
                print(f"  [skip] {brand} e{idx} 归一化框退化（{bw}x{bh}）→ 不入库")
                continue
            # 两套坐标要分清：
            #   bbox     —— GT 在**海报 1600×1200** 上的框（写进事实账，UI 叠框用它）
            #   px_bbox  —— 送双塔时**这份像素文件自己**的框（抠图=整幅）
            pw, ph = Image.open(png).size
            samples.append({
                "pk": f"{REF_BATCH}:{brand}#e{idx}",
                "brand": brand.upper(),
                "image_path": str(png),
                "category": role2cat.get(role, "商品"),
                "bbox": {"x": int(round(l * 1600)), "y": int(round(t * 1200)),
                         "w": bw, "h": bh},
                "px_bbox": {"x": 0, "y": 0, "w": pw, "h": ph},
                "crop_ratio": crop_ratio,
                "source_domain": src.get("domain", ""),
                "source_url": src.get("url", ""),
                "license_status": src.get("license", "unknown"),
                "is_copyright_stock": bool(src),
                "description": f"{cn_name} · {detail}",
                "ocr_text": origin or "",
                "ref_kind": f"decompose_{role}",
            })
        # ② 官方字标（SVG）：代表"品牌方/商标网公开标"这一路参照
        svg = svgs / f"{brand}.svg"
        if svg.exists():
            png_out = work / f"official_{brand}.png"
            if not _rasterize_svg(svg, png_out):
                logo_png = decompose / f"dec_{brand}_e1.png"
                if logo_png.exists():
                    _clean_mark_from_decompose(logo_png, png_out)
            if png_out.exists():
                off = BRAND_OFFICIAL.get(brand, {})
                samples.append({
                    "pk": f"{REF_BATCH}:{brand}#official",
                    "brand": off.get("brand", brand.upper()),
                    "image_path": str(png_out),
                    "category": "标识",
                    "bbox": {"x": 0, "y": 0, "w": 256, "h": 256},
                    "px_bbox": {"x": 0, "y": 0, "w": 256, "h": 256},
                    "crop_ratio": 1.0,
                    "source_domain": "brand-official",
                    "source_url": f"official://{brand}/trademark",
                    "license_status": "registered_trademark",
                    "is_copyright_stock": False,
                    "description": f"{off.get('brand', brand)} 注册商标图形（第{off.get('nic', '?')}类）",
                    "ocr_text": off.get("reg_no", ""),
                    "ref_kind": "official_mark",
                })
    # ③ 整张海报（真实品牌广告）：给"背景图/整图盗用"这一路做参照
    for brand, src in BRAND_SOURCE.items():
        poster = posters / f"poster_{brand}.png"
        if not poster.exists():
            continue
        samples.append({
            "pk": f"{REF_BATCH}:{brand}#poster",
            "brand": brand.upper(),
            "image_path": str(poster),
            "category": "背景图",
            "bbox": {"x": 0, "y": 0, "w": 1600, "h": 1200},
            "px_bbox": {"x": 0, "y": 0, "w": 1600, "h": 1200},
            "crop_ratio": 1.0,
            "source_domain": src["domain"],
            "source_url": src["url"],
            "license_status": src["license"],
            "is_copyright_stock": True,
            "description": f"{brand.upper()} 完整广告画面（图库来源）",
            "ocr_text": src.get("note", ""),
            "ref_kind": "full_poster",
        })
    return samples


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="/root/sw/assets")
    ap.add_argument("--gt", default="/root/sw/tests/gt_spec.py")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--clean", action="store_true", help="先清掉上一版参照物（重刷用）")
    args = ap.parse_args()

    assets, gt = Path(args.assets), Path(args.gt)
    if not assets.is_dir() or not gt.exists():
        print(f"[FAIL] 素材目录/真值规格缺失：assets={assets.is_dir()} gt={gt.exists()}")
        return 2
    init_db()
    ensure_model_registry()

    samples = collect_samples(assets, gt)
    print(f"参照样本：{len(samples)} 条（真实品牌像素）")
    if not samples:
        return 2
    if args.dry_run:
        for s in samples[:8]:
            print("  ", s["pk"], s["category"], s["brand"], s["ref_kind"], s["source_domain"])
        print("[dry-run] 未写任何账")
        return 0

    real = {"dino": is_real_capability("embed_dino"), "clip": is_real_capability("embed_clip")}
    print(f"双塔能力位：{real}  向量维度契约：{VECTOR_DIM} "
          f"（{'真实服务' if all(real.values()) else '⚠ 含 stub 向量，别当指标对外讲'}）")

    store, vec, kw = minio_gateway(), vector_gateway(), keyword_store()
    dino_ver = MODEL_REGISTRY["embed_dino"]["version"]
    clip_ver = MODEL_REGISTRY["embed_clip"]["version"]
    from core.models.registry import get_embedder_clip, get_embedder_dino

    d_emb, c_emb = get_embedder_dino(), get_embedder_clip()
    s = NoFilterSession()
    n_vec = n_row = 0
    # 重刷前先清历史主键：向量库主键口径换过（早期写 `ref_brands:nike#e1`，
    # 现在写与事实账同串的 `ref_brands_nike#e1`）。旧口径的行不会自己消失，
    # 留在库里会被召回，但它**没有对应的事实账行** → UI 上拿到一个既无来源
    # 域名也无缩略图的"幽灵候选"。主键口径变更必须配套清库，不是可选项。
    if args.clean:
        stale = 0
        for coll in (COLL_DINO, COLL_CLIP, COLL_LOGO):
            for hit in vec.search(coll, [0.0] * VECTOR_DIM, top_k=vec.count(coll) or 1):
                pid = hit["id"]
                if pid.startswith(f"{REF_BATCH}:") or pid.startswith(f"{REF_BATCH}_"):
                    vec.delete(coll, pid)
                    if pid.startswith(f"{REF_BATCH}:"):
                        stale += 1
        print(f"[clean] 清掉旧主键口径的参照向量 {stale} 条")
    try:
        for sm in samples:
            png = Path(sm["image_path"])
            payload = png.read_bytes()
            # 像素入 MinIO（内容寻址 → 同图重复跑不会膨胀）
            rel = f"{REF_BATCH}/{sm['pk'].split(':')[1]}"
            rgba_key = element_object_key(REF_BATCH, sm["pk"].split(":")[1], "rgba.png")
            store.put_bytes(MINIO_BUCKET_ELEMENTS, rgba_key, payload, "image/png")
            local = store.local_path(MINIO_BUCKET_ELEMENTS, rgba_key) or str(png)
            b = sm["bbox"]
            # bbox 必须按**这份像素自己的尺寸**给：decompose 抠图是元素本身
            # （268×115），GT 框却是整张海报坐标系（1600×1200）—— 直接搬过去
            # 服务端裁出空区域 → HTTP 400「bbox 裁出的区域过小」。
            # 抠图 = 整元素 → bbox 取满幅；整图/光栅化标同理（bbox 已按各自尺寸给）。
            iw, ih = Image.open(local).size
            bt = _clamp_bbox(sm.get("px_bbox") or b, iw, ih)
            eid = sm["pk"].replace(":", "_")   # 向量库主键 = 事实账 element_id（同串）
            scalars = {
                "category": sm["category"], "brand": sm["brand"], "batch_id": REF_BATCH,
                "source_domain": sm["source_domain"], "is_copyright_stock": sm["is_copyright_stock"],
                "crop_ratio": sm["crop_ratio"], "license_status": sm["license_status"],
                "source_url": sm["source_url"],          # 证据可核对来源（见 schema 注释）
                # 候选身份位：检索侧靠它把"底库参照"和"库内业务元素"分路。
                # 分路必须在**入库时**落位，不能只在检索时查 fact 表 ——
                # 真实 Milvus 后端的 filter 表达式只能命中标量字段（mock 后端
                # 是纯 Python，掩盖了这个差异）。
                "is_reference": True,
                "created_ts": int(time.time()),
            }
            # ★ 向量库主键必须与事实账 element_id **同一个字符串**。
            #   检索侧 _query_vector 用 layer.element_id 去 peek/stored_vector_is_pseudo
            #   判"库里这条向量是真是伪"。早前这里写 sm["pk"]（`ref_brands:nike#e1`）、
            #   事实账却写 eid（`ref_brands_nike#e1`）：判源查不到 → 参照物自己的查询
            #   向量退化成伪指纹 → 真参照在召回里永远排到 39~214 名，
            #   现象是"库里明明有真品牌向量，检索却只召回库内元素"。
            vec.upsert(COLL_DINO, eid, d_emb.embed_image(local, bt), scalars)
            vec.upsert(COLL_CLIP, eid,
                       c_emb.embed_image(local, bt, caption=sm["description"]),
                       dict(scalars, text_queryable=bool(sm["description"])))
            if sm["category"] == "标识":
                vec.upsert(COLL_LOGO, eid, c_emb.embed_image(local, bt, caption=sm["brand"]),
                           {"brand": sm["brand"], "reg_no": sm["ocr_text"],
                            "class": "标识", "region": "CN"})
            n_vec += 2
            # 词账：水印编号/图库号精确匹配走这里
            for token in filter(None, (sm["ocr_text"], sm["brand"], sm["source_domain"])):
                kw.index(f"{eid}:{token}", str(token), {"brand": sm["brand"], "url": sm["source_url"]})
            # 事实账：让 UI 能把 pk 解析成真实像素 + 来源
            if args.clean or s.get(Element, eid) is None:
                s.merge(Element(
                    element_id=eid, asset_id=f"ref_{sm['brand'].lower()}", batch_id=REF_BATCH,
                    category=sm["category"], bbox=b, mask_key="", rgba_key=rgba_key,
                    source_path="logo" if sm["category"] == "标识" else "text",
                    conf=0.99, crop_ratio=sm["crop_ratio"], brand=sm["brand"],
                    source_domain=sm["source_domain"],
                    is_copyright_stock=sm["is_copyright_stock"],
                    license_status=sm["license_status"],
                    dino_fingerprint=sha256_bytes(payload)[:32],
                    clip_fingerprint=sha256_bytes(payload + sm["description"].encode())[:32],
                ))
                n_row += 1
        s.commit()
    finally:
        s.close()
    vec.save_mock()
    st = vec.status()
    print(f"[ok] 向量 {n_vec} 条（{COLL_DINO}/{COLL_CLIP}） 事实账 {n_row} 行  "
          f"backend={st.get('backend')} dim={st.get('dim')} "
          f"counts={ {k: vec.count(k) for k in (COLL_DINO, COLL_CLIP, COLL_LOGO)} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
