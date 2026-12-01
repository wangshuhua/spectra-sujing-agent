# -*- coding: utf-8 -*-
"""在 Hermes 8787（三段式 WebUI BFF）上落地 spectra 的智能体与 skill。

全部走 8787 自己的 HTTP API（不碰容器内部文件），因此同一份脚本
对 46 / 153 任意 Hermes 节点都可复用：

  1) POST /api/profile/create   建 profile（已存在就当幂等成功）
  2) POST /api/skills/save      逐个写 SKILL.md（category=spectra）
  3) GET  /api/profiles         校准：确认 profile 可见 + skill_count 正确
  4) 三段式跑一轮 /api/chat/*   真实对话探活（session/new → chat/start → chat/stream SSE）

⚠ 红线：任何图像都**不内联 base64**（上游网关有 nginx 体积上限，曾因此 413
  打断整条会话），skill 里只出现 element_id / object_key / URL 引用。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import httpx

DEFAULT_BASE = os.environ.get("HERMES_API_BASE", "http://10.0.40.153:8787")
PROFILE = os.environ.get("SPECTRA_HERMES_PROFILE", "spectra-retrieval-agent")
# ★ skill 里写的基址必须是 **Hermes 容器可达** 的地址，不是宿主机回环。
#   Hermes 跑在 bridge 网络（hermes-spectra_hermes-net），容器里的 127.0.0.1:8080
#   是它自己的网络命名空间 —— spectra-app 是 host 网络，容器根本看不到它的 8080。
#   实测（153 / 2026-12-01）：智能体按 127.0.0.1 调 curl 会得到
#     curl: (7) Failed to connect to 127.0.0.1 port 8080
#   然后**如实报告"后端没起"**（护栏生效，没编数据），但链路等于没验。
#   docker0 网关 172.17.0.1 与 bridge 网关 192.168.48.1 都能命中宿主 host 网络服务，
#   这里取 docker0 网关（跨 compose 网络重建也不变）。
#   判定口径：从容器内 curl /healthz 出 200 才算可达，不能只看宿主机 curl 通。
SPECTRA_API = os.environ.get("SPECTRA_API_BASE", "http://172.17.0.1:8080")
MODEL = os.environ.get("SPECTRA_HERMES_MODEL", "agent-vl")
CATEGORY = "spectra"
TIMEOUT = 60.0


def _cookies() -> dict:
    # profile 才是智能体：两次 POST 与 SSE 都必须带这个 cookie，否则会话不可见
    return {"hermes_profile": PROFILE}


def _die(msg: str, detail: str = "") -> None:
    print(f"[FAIL] {msg}\n       {detail[:600]}", file=sys.stderr)
    sys.exit(1)


# ------------------------------------------------------------------ profile
def create_profile(base: str, dry: bool) -> dict:
    payload = {
        "name": PROFILE,
        "clone_from": "default",      # 复用 default 的模型/供应商配置
        "clone_config": True,
        "default_model": MODEL,
    }
    if dry:
        print(f"[dry-run] POST {base}/api/profile/create {json.dumps(payload, ensure_ascii=False)}")
        return {}
    r = httpx.post(f"{base}/api/profile/create", json=payload, timeout=TIMEOUT)
    if r.status_code == 200:
        print(f"[ok] profile 已创建：{PROFILE}")
        return r.json()
    # 幂等：已存在不算失败（重复部署是常态）
    if "exist" in r.text.lower() or "already" in r.text.lower():
        print(f"[ok] profile 已存在，跳过创建：{PROFILE}")
        return {"ok": True, "existing": True}
    _die("创建 profile 失败", f"HTTP {r.status_code}: {r.text}")


def list_profiles(base: str) -> dict:
    r = httpx.get(f"{base}/api/profiles", cookies=_cookies(), timeout=TIMEOUT)
    if r.status_code != 200:
        _die("读取 profile 列表失败", f"HTTP {r.status_code}: {r.text}")
    return r.json()


# ------------------------------------------------------------------- skills
SKILL_COMMON = """\
# 触发时机
{when}

# 后端契约（真实服务，不要臆造返回值）
- 业务 API 基址：`{api}`
- 调用方式：`curl -s -X POST {api}/agent/tools/{name} -H 'Content-Type: application/json' -d '<JSON>'`
- 统一请求体：`{{"element_id": "<元素 id>", "engine": "hermes", "params": {{...}}}}`
  · `element_id` 必填，形如 `el_xxxx`，来自 `/decompose/elements?asset_id=...`
  · `params` 按下面的入参填，未知字段会被服务端拒绝
- 统一响应外壳：`{{"isSuccess": true, "data": {{...}}}}`；`isSuccess=false` 时读 `errorMessage`，
  **不要**把失败当观测结果继续往下推。

# 入参
```json
{schema}
```

# 输出怎么读
{read}

# 纪律
- 工具只做「取信息 / 变换图像」，**不做定级**：风险等级由服务端确定性规则给出，
  你不得在回复里自行宣布"侵权成立/不成立"。
- **禁止**把图片 base64 塞进任何请求或回复（网关有体积上限，会 413 打断会话）。
  需要看图时引用 `element_id` 或返回体里的 `object_key`/`url`。
- 每个元素的工具调用**不超过 3 轮**、单张累计不超过 15s；预算用尽就明确说
  「转人工复核」，不要硬撑出一个结论。
- 每次调用后在回复里交代：用了哪个工具 → 观测到什么 → 因此改变判断了吗。
  这套序列会被服务端写进 `agent_trace` 表并回放。
"""

SKILLS = [
    ("image_search",
     "候选相似度落在灰色带（0.55–0.85）、需要换查法重新召回时。",
     "入参可选 `scope`：`reference` 只看底库品牌参照（回答\"比中了权利方哪张图\"，"
     "带 `brand` / `source_url` / `source_domain` / `thumbnail_key`）、"
     "`library` 只看库内与外部素材、`all`（默认）两路都给并各自标 `candidate_kind`。\n"
     "     `self_excluded` 是被排除的自查命中数（刚入库的元素必然 cos=1.0 命中自己，"
     "     那是\"入库成功\"的自检，**不是证据**）；"
     "     `count` / `reference_hits` / `library_hits` 如实给出各路条数。\n"
     "     读法：先看 reference 有没有命中、再看分差；"
     "     **Top-K 一片 1.0 且 `crop_ratio` 全同 = 同源重复副本互撞，没有区分度**，"
     "     此时应改 `scope=reference` 或换其它工具补信息，不要拿这个 1.0 当证据。"),
    ("crop_element",
     "怀疑裁得太紧丢了上下文、或裁得太松混进背景时（`crop_ratio` 异常是信号）。",
     "返回新 `bbox` 与 `crop_key`。重裁后需再跑一次 image_search 才有新分数。"),
    ("upscale",
     "小尺寸 logo/水印导致特征点不足、几何校验 inlier 过低时。",
     "返回放大后的 `bbox` 与 `upscale_key`。"),
    ("rectify",
     "匹配失配且伴随明显倾斜/透视（这是**可修复失配**，与「确实无来源」是两回事）。",
     "返回 `angle_deg` 与 `rectify_key`，`expected_gain` 说明预期改善方向。"),
    ("ocr_watermark",
     "水印/编号可能是图片来源线索时。",
     "返回 `watermark_no` 等文本项。编号一旦命中 → 走词账精确匹配，属于强证据，"
     "但它只提高召回线索，不等于定级。"),
    ("domain_classify",
     "已有候选来源 URL，需要判断商用风险先验（版权图库/社媒/新闻）时。",
     "返回域名归类结果，作为风险先验参考，不可单独作为定级依据。"),
]


def save_skills(base: str, schemas: dict, dry: bool) -> int:
    ok = 0
    for name, when, read in SKILLS:
        schema = schemas.get(name)
        if schema is None:
            print(f"[skip] 后端未提供工具 {name} 的 schema（闭集以服务端为准）")
            continue
        content = SKILL_COMMON.format(when=when, api=SPECTRA_API.rstrip("/"), name=name,
                                      schema=json.dumps(schema, ensure_ascii=False, indent=2),
                                      read=read)
        payload = {"name": name, "category": CATEGORY, "content": content}
        if dry:
            print(f"[dry-run] POST {base}/api/skills/save name={name}")
            continue
        r = httpx.post(f"{base}/api/skills/save", json=payload, cookies=_cookies(), timeout=TIMEOUT)
        if r.status_code == 200:
            print(f"[ok] skill 已写入：{CATEGORY}/{name}")
            ok += 1
        else:
            print(f"[FAIL] skill {name} 写入失败 HTTP {r.status_code}: {r.text[:300]}")
    return ok


def spectra_tool_schemas() -> dict:
    """从业务 API 取六个工具的 schema 闭集（服务端为准，本脚本不硬编码）。"""
    url = f"{SPECTRA_API.rstrip('/')}/agent/tools"
    try:
        r = httpx.get(url, timeout=15.0)
        data = (r.json() or {}).get("data") or {}
        return data.get("schemas") or {}
    except Exception as exc:      # noqa: BLE001
        print(f"[warn] 拉取 {url} 失败（{exc}）→ 用内置最小 schema")
    return {name: {"description": d, "parameters": {"type": "object", "properties": {}, "required": []}}
            for name, d in (("image_search", "重新检索"), ("crop_element", "重裁"),
                            ("upscale", "放大"), ("rectify", "透视拉正"),
                            ("ocr_watermark", "抓水印编号"), ("domain_classify", "域名归类"))}


# -------------------------------------------------------------- chat probe
def chat_once(base: str, message: str) -> str:
    """三段式跑一轮，返回完整回复文本（与 app/agent/hermes_task_client.py 同契约）。"""
    r = httpx.post(f"{base}/api/session/new", json={"profile": PROFILE},
                   cookies=_cookies(), timeout=30.0)
    if r.status_code != 200:
        _die("session/new 失败", f"HTTP {r.status_code}: {r.text}")
    sid = ((r.json() or {}).get("session") or {}).get("session_id")
    if not sid:
        _die("session/new 响应缺少 session_id", r.text)
    print(f"[ok] session_id={sid}")

    r = httpx.post(f"{base}/api/chat/start", json={"session_id": sid, "message": message},
                   cookies=_cookies(), timeout=30.0)
    if r.status_code != 200:
        _die("chat/start 失败", f"HTTP {r.status_code}: {r.text}")
    stream_id = (r.json() or {}).get("stream_id")
    if not stream_id:
        _die("chat/start 响应缺少 stream_id", r.text)
    print(f"[ok] stream_id={stream_id}")

    parts, full, got_full = [], "", False
    with httpx.stream("GET", f"{base}/api/chat/stream", params={"stream_id": stream_id},
                      headers={"Accept": "text/event-stream"}, cookies=_cookies(),
                      timeout=httpx.Timeout(300.0, read=180.0)) as sresp:
        if sresp.status_code != 200:
            _die("chat/stream 失败", f"HTTP {sresp.status_code}")
        event = ""
        for line in sresp.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                raw = line.split(":", 1)[1].strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if event == "error" or obj.get("error"):
                    _die("对话中出现 error 事件", raw)
                if event in ("token", "message.delta"):
                    parts.append(obj.get("text") or obj.get("delta") or "")
                elif event == "message":
                    cand = obj.get("output") or obj.get("content") or ""
                    if len(cand) > len(full):
                        full = cand
                    got_full = True
                elif event in ("done", "stream_end"):
                    break
    reply = full if got_full and len(full) >= len("".join(parts)) else "".join(parts)
    print(f"[info] 回复字符数={len(reply)}（full={got_full}）")
    return reply


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-chat", action="store_true", help="只建 profile+skill，不跑对话探活")
    ap.add_argument("--chat", default="你有哪些工具可用？只列工具名和一句话用途，不要调用它们。")
    args = ap.parse_args()

    base = args.base.rstrip("/")
    print(f"=== Hermes 节点：{base}  profile：{PROFILE}  业务 API：{SPECTRA_API}")

    schemas = spectra_tool_schemas()
    print(f"[info] 后端工具 schema 数量：{len(schemas)}")

    if not args.dry_run:
        create_profile(base, args.dry_run)
    n = save_skills(base, schemas, args.dry_run)
    if not args.dry_run:
        got = list_profiles(base)
        row = next((p for p in got.get("profiles", []) if p.get("name") == PROFILE), None)
        print("[check] profile 行：" + json.dumps(row, ensure_ascii=False) if row
              else "[FAIL] profile 列表里看不到它（skill_count 也会是空的）")
        print(f"[done] skill 写入成功 {n}/{len(SKILLS)}；active={got.get('active')}")
    else:
        print("[dry-run] 未发起任何写请求")

    if args.no_chat or args.dry_run:
        return
    print("\n=== 三段式对话探活 ===")
    t0 = time.time()
    reply = chat_once(base, args.chat)
    print(f"--- 回复（{time.time() - t0:.1f}s）---\n{reply[:2500]}")


if __name__ == "__main__":
    main()
