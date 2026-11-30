# -*- coding: utf-8 -*-
"""生成带**真值 mask** 的合成测试图 + 真值 JSON。

为什么自己造图：现场没有已标注的广告素材，而分割这一步要的是
可量化的 IoU，不是"看着像"。合成图能给出像素级 GT，
于是 SAM2 切得对不对变成一个数字（IoU），而不是一句观感。

场景刻意贴住业务：广告合成图里最难切的就是
  ① 小尺寸 logo（占比 <1%，正是"整图查不到、拆开能查到"的那类元素）
  ② 带圆角/透明的大背景（切多了会把背景也切进来 → 污染向量）
  ③ 半透明水印文字（和背景像素混色，边界不干净）
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "images"
GT = Path(__file__).resolve().parent / "data"
OUT.mkdir(parents=True, exist_ok=True)
GT.mkdir(parents=True, exist_ok=True)

W, H = 1200, 800


def _font(size: int):
    for p in ("/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def circle(mask_draw, cx, cy, r, fill=255):
    mask_draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)


def rrect(draw, box, radius, **kw):
    draw.rounded_rectangle(box, radius=radius, **kw)


def build_case_1() -> dict:
    """运动鞋广告：商品(鞋) + logo + 背景 + 水印。"""
    img = Image.new("RGB", (W, H), (236, 238, 242))
    msk = Image.new("L", (W, H), 0)
    di, dm = ImageDraw.Draw(img), ImageDraw.Draw(msk)

    # --- 背景层：斜向渐变色块（占 ~52%）
    for y in range(H):
        t = y / H
        di.line([(0, y), (W, y)], fill=(int(200 + 40 * t), int(210 - 30 * t), int(235 - 60 * t)))
    dm.rectangle([0, 0, W, int(H * 0.62)], fill=255)
    bg_mask = np.array(msk) > 0

    # --- 商品：鞋形（圆角矩形 + 两个椭圆，模拟轮廓复杂的主体）
    msk = Image.new("L", (W, H), 0)
    dm = ImageDraw.Draw(msk)
    di = ImageDraw.Draw(img)
    sx, sy, sw, sh = 300, 380, 560, 230
    rrect(di, [sx, sy, sx + sw, sy + sh], 60, fill=(28, 32, 44))
    di.ellipse([sx + 40, sy - 90, sx + 250, sy + 90], fill=(40, 46, 60))
    di.rectangle([sx, sy + sh - 40, sx + sw, sy + sh], fill=(228, 60, 48))
    dm.rounded_rectangle([sx, sy, sx + sw, sy + sh], 60, fill=255)
    dm.ellipse([sx + 40, sy - 90, sx + 250, sy + 90], fill=255)
    prod_mask = np.array(msk) > 0

    # --- logo：小尺寸（占比 ~0.6%，就是要切得出来的那种）
    msk = Image.new("L", (W, H), 0)
    dm = ImageDraw.Draw(msk)
    di = ImageDraw.Draw(img)
    lx, ly, lr = 90, 96, 46
    di.ellipse([lx - lr, ly - lr, lx + lr, ly + lr], outline=(10, 10, 10), width=14)
    di.line([lx - 22, ly + 6, lx, ly - 18], fill=(10, 10, 10), width=12)
    di.line([lx, ly - 18, lx + 26, ly + 14], fill=(10, 10, 10), width=12)
    dm.ellipse([lx - lr, ly - lr, lx + lr, ly + lr], fill=255)
    logo_mask = np.array(msk) > 0

    # --- 水印：半透明文字条（与背景混色，边界天然不干净）
    msk = Image.new("L", (W, H), 0)
    dm = ImageDraw.Draw(msk)
    di = ImageDraw.Draw(img)
    txt, tb = "GETTY-10882371", [72, 700, 430, 744]
    f = _font(34)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(ov).rectangle(tb, fill=(255, 255, 255, 120))
    ImageDraw.Draw(ov).text((tb[0] + 8, tb[1] + 2), txt, font=f, fill=(250, 250, 250, 215))
    img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    dm.rectangle(tb, fill=255)
    wm_mask = np.array(msk) > 0

    elements = [
        {"name": "背景图", "mask": bg_mask, "path": "text", "category": "背景图"},
        {"name": "商品", "mask": prod_mask, "path": "text", "category": "商品"},
        {"name": "标识", "mask": logo_mask, "path": "text", "category": "标识"},
        {"name": "水印文字", "mask": wm_mask, "path": "ocr", "category": "水印文字"},
    ]
    return {"id": "case1_sneaker_ad", "image": img, "elements": elements}


def build_case_2() -> dict:
    """人物海报：人物主体 + 持物商品 + 角标 logo。"""
    img = Image.new("RGB", (W, H), (246, 244, 240))
    di = ImageDraw.Draw(img)
    di.rectangle([0, 0, W, H], fill=(246, 244, 240))
    di.rectangle([0, 0, W, 210], fill=(18, 18, 22))
    ImageDraw.Draw(img).text((60, 70), "NEW ARRIVAL", font=_font(72), fill=(250, 250, 250))

    elements = []
    # 人物：头 + 躯干 + 双腿
    msk = Image.new("L", (W, H), 0)
    dm = ImageDraw.Draw(msk)
    cx = 520
    circle(dm, cx, 330, 78)
    dm.polygon([(cx - 130, 430), (cx + 130, 430), (cx + 96, 690), (cx - 96, 690)], fill=255)
    dm.rectangle([cx - 84, 690, cx - 24, 790], fill=255)
    dm.rectangle([cx + 24, 690, cx + 84, 790], fill=255)
    di.ellipse([cx - 78, 252, cx + 78, 408], fill=(214, 168, 140))
    di.polygon([(cx - 130, 430), (cx + 130, 430), (cx + 96, 690), (cx - 96, 690)], fill=(58, 78, 140))
    di.rectangle([cx - 84, 690, cx - 24, 790], fill=(30, 32, 40))
    di.rectangle([cx + 24, 690, cx + 84, 790], fill=(30, 32, 40))
    elements.append({"name": "人物", "mask": np.array(msk) > 0, "path": "text", "category": "人物"})

    # 持物商品：手臂位置的一个瓶子（与人体重叠 → 检验是否会误并）
    msk = Image.new("L", (W, H), 0)
    dm = ImageDraw.Draw(msk)
    bx, by = cx + 150, 520
    di.rounded_rectangle([bx, by, bx + 64, by + 170], 22, fill=(198, 40, 66))
    di.rectangle([bx + 20, by - 44, bx + 44, by], fill=(150, 30, 50))
    dm.rounded_rectangle([bx, by, bx + 64, by + 170], 22, fill=255)
    dm.rectangle([bx + 20, by - 44, bx + 44, by], fill=255)
    elements.append({"name": "商品瓶", "mask": np.array(msk) > 0, "path": "text", "category": "商品"})

    # 角标 logo：右下小方块（占比 ~0.35%）
    msk = Image.new("L", (W, H), 0)
    dm = ImageDraw.Draw(msk)
    di.rounded_rectangle([1024, 690, 1150, 762], 16, fill=(250, 200, 30))
    di.text((1040, 706), "RF", font=_font(34), fill=(20, 20, 20))
    dm.rounded_rectangle([1024, 690, 1150, 762], 16, fill=255)
    elements.append({"name": "角标标识", "mask": np.array(msk) > 0, "path": "text", "category": "标识"})

    return {"id": "case2_person_poster", "image": img, "elements": elements}


def build_case_3() -> dict:
    """复合标志按部件切：验证"同一标识内的独立笔画/条纹能否被分开实例化"。

    用例设计说明（2026-11-30 重造，原用例是无效用例）：
      原版本三条勾形条纹按 dy=0/40/80 平铺，而单条厚度约 52px，相邻条纹
      存在约 12px 的重叠带 —— 三条在像素上真的连成了一块（实测整体 GT
      是 1 个连通域，腐蚀 10 次仍是 1 个连通域）。这种情况下"标识单条"
      在像素层面根本不存在可分离的独立部件，任何分割模型 + 任何后处理
      （连通域/分水岭/形态学）都拿不到它，用它给 SAM 打分会把"用例定义
      矛盾"误读成"模型能力不足"。
      真实商标取证里的复合标志（多笔画字标、多条纹图形标）部件之间是有
      可见间隙的，所以这里把间距拉开到严格大于厚度，让部件真的断开。
    """
    img = Image.new("RGB", (W, H), (250, 250, 250))
    di = ImageDraw.Draw(img)
    # 三条勾形条纹（仿运动品牌图形的通用形态，不指向真实商标）
    # THICK=44 < STEP=64 → 相邻条纹之间留 20px 空白，部件在像素上真正可分
    THICK = 44
    STEP = 64
    offsets = (0, STEP, 2 * STEP)
    whole = np.zeros((H, W), dtype=bool)
    parts = []
    for dy in offsets:
        pts = [(180, 420 + dy), (430, 300 + dy), (470, 330 + dy), (215, 452 + dy)]
        di.polygon(pts, fill=(12, 12, 12))
        msk = Image.new("L", (W, H), 0)
        ImageDraw.Draw(msk).polygon(pts, fill=255)
        m = np.array(msk) > 0
        whole |= m
        parts.append(m)
    return {"id": "case3_logo_closeup", "image": img, "elements": [
        {"name": "标识整体", "mask": whole, "path": "text", "category": "标识"},
        {"name": "标识单条", "mask": parts[0], "path": "text", "category": "标识"},
    ]}


def bbox_of(m: np.ndarray):
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def main() -> None:
    catalog = {"images": [], "note": "GT mask 为像素级真值；IoU = |SAM2 ∩ GT| / |SAM2 ∪ GT|"}
    for builder in (build_case_1, build_case_2, build_case_3):
        case = builder()
        cid = case["id"]
        png = OUT / f"{cid}.png"
        case["image"].save(png)
        entry = {"id": cid, "image": f"images/{cid}.png", "width": W, "height": H,
                 "elements": []}
        for e in case["elements"]:
            m = e["mask"].astype(np.uint8) * 255
            mp = GT / f"{cid}__{e['name']}.png"
            Image.fromarray(m, mode="L").save(mp)
            bb = bbox_of(e["mask"])
            entry["elements"].append({
                "name": e["name"], "category": e["category"],
                "gt_mask": f"data/{mp.name}",
                "gt_bbox_xyxy": [round(v, 1) for v in bb],
                "gt_area_ratio": round(float(e["mask"].sum()) / e["mask"].size, 6),
                "sam_prompt_box": [round(v, 1) for v in bb],
            })
        catalog["images"].append(entry)
        print(f"{cid}: {png}  elements={len(entry['elements'])}")
    (GT / "ground_truth.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    print("GT ->", GT / "ground_truth.json")


if __name__ == "__main__":
    main()
