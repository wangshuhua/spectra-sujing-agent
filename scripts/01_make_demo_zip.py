# -*- coding: utf-8 -*-
"""01_make_demo_zip.py —— 造一批**合成**广告图并打成 ZIP（零外部素材依赖）。

为什么自己画图而不下图
--------------------
1. 内网环境拉不到公开图库样本（外部图库反查现网 403/TLS，已实测不可用）；
2. 冒烟要可复现：合成图的 sha256 固定 → 分解结果、检索命中、CSV 行数都稳定，
   回归对比才有意义（换真图每次分数都抖，改坏了也看不出来）。

刻意埋进去的"可验证特征"（不是随便画几张图）
--------------------------------------------
  · 文件名带 `getty-1234567` 之类 stock-id     → 命中 EXIF/stock 抽取（L1 `_probe_exif`）
  · 画面里有高对比圆形/矩形"logo 区"          → 给 detector 的 `brand logo trademark` prompt
  · 半透明斜排"水印"文字条                    → 给 OCR 的 `watermark text overlay` 路
  · 一张图与另一张有**相同色块布局**           → 让 SAME_ORIGIN / 高相似命中真的能出现
  · 一张纯背景图（无 logo 无水印）             → 保证 low 风险路径也被覆盖，
                                                  否则冒烟只看得到"全都命中"，验不出分类逻辑

用法：
    .venv/bin/python scripts/01_make_demo_zip.py            # → files/demo_batch.zip
    .venv/bin/python scripts/01_make_demo_zip.py --count 12
"""
from __future__ import annotations

import argparse
import io
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

BASE_DIR = Path(__file__).resolve().parents[1]
STOCK_HINTS = ["getty", "shutterstock", "visual", "adobestock", "istock"]
BRANDS = ["AURORA", "NOVA", "HELIX", "VERTEX", "LUMEN"]


def _font(size: int):
    """找一个能渲染中文的字体；找不到退回默认点阵（OCR 路仍有文字可抓）。"""
    for p in ("/System/Library/Fonts/PingFang.ttc",
              "/System/Library/Fonts/Helvetica.ttc",
              "/Library/Fonts/Arial Unicode.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _gradient(w: int, h: int, c1, c2) -> Image.Image:
    base = Image.new("RGB", (w, h), c1)
    dr = ImageDraw.Draw(base)
    for y in range(h):
        t = y / max(1, h - 1)
        dr.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(c1, c2)))
    return base


def draw_ad(rng: random.Random, *, with_logo: bool, with_watermark: bool,
            with_person: bool, with_product: bool, twin: bool = False) -> bytes:
    """画一张合成广告图。twin=True 时布局与"主图"完全一致（制造同源相似）。"""
    w, h = 1200, 800
    base = 1 if twin else rng.random()
    c1 = (30, 60 + int(120 * base), 120) if not twin else (28, 130, 200)
    c2 = (240, 200 - int(90 * base), 150) if not twin else (235, 130, 120)
    im = _gradient(w, h, c1, c2)
    dr = ImageDraw.Draw(im, "RGBA")

    # 背景纹理块（给"背景图"这一类元素一点几何内容）
    for i in range(6):
        x0 = (60 + i * 190) if not twin else 60 + i * 190
        y0 = int(h * (0.12 + 0.1 * (i % 3))) if not twin else int(h * (0.12 + 0.1 * (i % 3)))
        dr.rounded_rectangle([x0, y0, x0 + 130, y0 + 90], radius=14,
                             fill=(255, 255, 255, 34), outline=(255, 255, 255, 70))

    if with_product:
        dr.rounded_rectangle([430, 300, 780, 610], radius=28,
                             fill=(250, 250, 252, 235), outline=(20, 30, 60, 220), width=4)
        dr.ellipse([520, 350, 690, 520], fill=(210, 60, 70, 235))
        dr.text((500, 540), "PRODUCT 新品上市", font=_font(30), fill=(20, 30, 60, 240))

    if with_person:
        dr.ellipse([860, 260, 980, 380], fill=(255, 214, 170, 240))          # 头
        dr.polygon([(840, 640), (1000, 640), (960, 390), (880, 390)],
                   fill=(70, 90, 150, 235))                                   # 身体

    if with_logo:
        brand = BRANDS[0] if twin else BRANDS[rng.randrange(len(BRANDS))]
        dr.rounded_rectangle([60, 60, 300, 150], radius=18, fill=(255, 255, 255, 240))
        dr.ellipse([78, 76, 134, 132], outline=(180, 40, 50, 250), width=6)
        dr.text((148, 90), brand, font=_font(34), fill=(18, 24, 40, 245))
        dr.text((64, 156), "注册商标 BRAND 标识", font=_font(18), fill=(18, 24, 40, 200))

    if with_watermark:
        wm = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        wd = ImageDraw.Draw(wm)
        for row in range(4):
            for col in range(4):
                wd.text((120 + col * 300, 120 + row * 190), "Getty Images 1234567",
                        font=_font(26), fill=(255, 255, 255, 96))
        wm = wm.rotate(-18, expand=False)
        im = Image.alpha_composite(im.convert("RGBA"), wm).convert("RGB")

    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=6, help="图片张数（≥4 才能覆盖各风险路径）")
    ap.add_argument("--out", default=str(BASE_DIR / "files" / "demo_batch.zip"))
    ap.add_argument("--seed", type=int, default=20261126, help="固定随机种子：产物 sha256 可复现")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # 前 4 张是**设计好的用例**，其余随机填充
    recipes = [
        dict(with_logo=True, with_watermark=True, with_person=True, with_product=True),
        dict(with_logo=True, with_watermark=False, with_person=False, with_product=True),
        dict(with_logo=False, with_watermark=False, with_person=False, with_product=False),
        dict(with_logo=True, with_watermark=True, with_person=False, with_product=False, twin=True),
    ]
    twin_of_first = draw_ad(rng, with_logo=True, with_watermark=True, with_person=True,
                            with_product=True, twin=False)

    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for i in range(max(4, args.count)):
            if i < len(recipes):
                r = recipes[i]
                # twin 那张：用第一张的布局但换 seed → 同源相似可验证
                raw = twin_of_first if r.get("twin") else draw_ad(rng, **{k: v for k, v in r.items() if k != "twin"})
            else:
                raw = draw_ad(rng, with_logo=rng.random() > .4, with_watermark=rng.random() > .5,
                              with_person=rng.random() > .5, with_product=rng.random() > .3)
            # 文件名带 stock-id：让 EXIF/stock 抽取（_probe_exif 的正则）真的命中
            hint = STOCK_HINTS[i % len(STOCK_HINTS)]
            zf.writestr(f"ads/{hint}-{1000000 + i * 7919}.jpg", raw)
            n += 1
    size_kb = out.stat().st_size / 1024
    print(f"已生成 {out}（{n} 张，{size_kb:.1f} KB）")
    print("下一步：.venv/bin/python scripts/02_smoke_end_to_end.py")


if __name__ == "__main__":
    main()
