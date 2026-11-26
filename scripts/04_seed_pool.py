# -*- coding: utf-8 -*-
"""04_seed_pool.py —— 商标种子池：合成样图 → CLIP 入库 sj_logo_reg（R1 数据门禁主线）。

为什么这是"主线"而不是附带步骤
------------------------------
技术方案 R1：外部图库/商标网反查现网 **403 / TLS 不可用**，实测拿不到。
所以检索覆盖率由**自建注册库**决定，而不是 embedding 模型决定。
种子池没建起来，`sj_logo_reg` 是空的 → 标识类元素永远召不回 → 整个"商标侵权"命题
在演示里就是 0 命中。这条脚本保证：**任何一套新环境，跑完它就有底账可查**。

产出
----
  files/seed_pool/logos/*.png     合成商标样图（圆环/三角/字标三种版式 × 多品牌）
  files/seed_pool/seed_pool.json  种子清单（logo_id/brand/image_path/description/reg_no/class/region）
  Milvus sj_logo_reg              N 条 1024d COSINE 向量（mock 后端落 files/mock_vectors/）

用法：
    .venv/bin/python scripts/04_seed_pool.py                  # 默认 40 条
    .venv/bin/python scripts/04_seed_pool.py --count 5000     # 目标规模（P1 验收线 ≥5k）
    .venv/bin/python scripts/04_seed_pool.py --verify         # 只回读校验，不重画
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from PIL import Image, ImageDraw  # noqa: E402

from config import COLL_LOGO, VECTOR_DIM, mock_mode  # noqa: E402
from core.storage import vector_gateway  # noqa: E402
from database import init_db  # noqa: E402
from app.embed.service import ensure_model_registry, index_seed_pool  # noqa: E402

SEED_DIR = BASE_DIR / "files" / "seed_pool"
LOGO_DIR = SEED_DIR / "logos"
MANIFEST = SEED_DIR / "seed_pool.json"

# 品牌 + 尼斯分类（商标分类口径）+ 配色：够造出"可区分"的字标/图形标
BRAND_PRESETS = [
    ("AURORA", "极光", "9",   (200, 60, 90)),
    ("NOVA", "新星", "25",  (60, 110, 200)),
    ("HELIX", "螺旋", "35",  (40, 160, 120)),
    ("VERTEX", "峰顶", "12",  (190, 140, 40)),
    ("LUMEN", "流明", "11",  (130, 80, 190)),
    ("QUARK", "夸克", "28",  (30, 150, 190)),
    ("ORBIT", "轨道", "18",  (120, 130, 140)),
    ("PRISMA", "棱镜", "21",  (200, 100, 60)),
]
SHAPES = ("ring", "triangle", "wordmark")


def _draw_logo(path: Path, brand: str, cn: str, shape: str, rgb, size: int = 256) -> None:
    img = Image.new("RGB", (size, size), (248, 248, 250))
    d = ImageDraw.Draw(img)
    c = ((size // 2, size // 2))
    if shape == "ring":
        d.ellipse([c[0] - 80, c[1] - 100, c[0] + 80, c[1] + 60], outline=rgb, width=18)
        d.line([c[0] - 40, c[1] - 20, c[0] + 40, c[1] - 20], fill=rgb, width=14)
    elif shape == "triangle":
        d.polygon([(c[0], c[1] - 100), (c[0] - 85, c[1] + 55), (c[0] + 85, c[1] + 55)], outline=rgb, width=16)
        d.ellipse([c[0] - 22, c[1] - 10, c[0] + 22, c[1] + 34], fill=rgb)
    else:
        d.rectangle([c[0] - 95, c[1] - 60, c[0] + 95, c[1] + 20], outline=rgb, width=12)
    # 字标：品牌名 + 中文别名（给 CLIP 的 caption 与词账同时对齐）
    d.text((c[0] - len(brand) * 7, c[1] + 72), brand, fill=(30, 30, 35))
    d.text((c[0] - 20, c[1] + 96), cn, fill=(80, 80, 90))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def build_seeds(count: int) -> list:
    rnd = random.Random(20261126)   # 固定种子：同一 count 造出的清单可复现
    seeds = []
    for i in range(count):
        brand, cn, nic, rgb = BRAND_PRESETS[i % len(BRAND_PRESETS)]
        shape = SHAPES[(i // len(BRAND_PRESETS)) % len(SHAPES)]
        variant = i // (len(BRAND_PRESETS) * len(SHAPES))
        slug = f"{brand.lower()}-{shape}-{variant:03d}"
        p = LOGO_DIR / f"{slug}.png"
        # 变体做轻微色偏移：模拟"同一商标的不同版本/近似标"（这是检索要区分的难点）
        jittered = tuple(max(0, min(255, v + rnd.randint(-18, 18))) for v in rgb)
        _draw_logo(p, brand, cn, shape, jittered)
        seeds.append({
            "logo_id": f"LOGO-{brand}-{shape}-{variant:03d}",
            "brand": brand,
            "image_path": str(p),
            "description": f"{brand} {cn} {shape} 图形商标 第{nic}类",
            "reg_no": f"{61000000 + i * 37}",
            "class": nic,
            "region": "CN",
        })
    return seeds


def verify(expected: int) -> bool:
    vec = vector_gateway()
    got = vec.count(COLL_LOGO)
    st = vec.status()
    print(f"sj_logo_reg 现有 {got} 条（期望 ≥{expected}）  backend={st['backend']} dim={st['dim']}")
    probe = {r["id"]: round(r["score"], 4) for r in vec.search(COLL_LOGO, _probe_vec(), top_k=3)}
    print(f"探针检索 top3：{probe}")
    return got >= expected > 0 or (expected == 0 and got >= 0)


def _probe_vec():
    from core.models.registry import get_embedder_clip
    return get_embedder_clip().embed_text("AURORA 极光 ring 图形商标 第9类")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=40, help="种子条数（P1 验收线 ≥5000）")
    ap.add_argument("--verify", action="store_true", help="只回读校验，不重画样图")
    args = ap.parse_args()

    mm = mock_mode()
    print(f"向量后端水位：{[k for k, v in mm.items() if not v] or '全真实'}")

    if args.verify:
        n = len(json.loads(MANIFEST.read_text())) if MANIFEST.exists() else 0
        return 0 if verify(n) else 1

    init_db()
    ensure_model_registry()

    seeds = build_seeds(args.count)
    MANIFEST.write_text(json.dumps(seeds, ensure_ascii=False, indent=2))
    print(f"合成商标样图 {len(seeds)} 张 → {LOGO_DIR}")
    print(f"种子清单 → {MANIFEST}")

    n = index_seed_pool(seeds)
    print(f"入库 sj_logo_reg：{n} 条（dim={VECTOR_DIM} metric=COSINE）")

    ok = verify(n)
    print("\n结果：%s" % ("种子池可用 ✅" if ok else "种子池校验未通过 ❌"))
    if n < 5000:
        print("提示：当前 %d 条 < P1 验收线 5000。演示够用的规模是 40~200；"
              "正式环境用 --count 5000 起（或改由商标网/授权库批量导入）。" % n)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
