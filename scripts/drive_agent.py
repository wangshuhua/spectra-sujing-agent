# -*- coding: utf-8 -*-
"""驱动 153:8787 上的 spectra profile 智能体，跑一次真实的"分解→检索→处置"。

为什么从业务容器里跑： spectra-app 与 Hermes 在 153 同一网络栈（host 模式），
从容器内打 127.0.0.1:8787 / 8080 就是同机回环，最接近真实部署形态。

流程
  1) 打 spectra 业务 API：取一个批次的元素 + 一次真实检索（拿灰色带元素）
  2) 三段式对话：把这个 element_id 交给智能体，要求它按 skill 用 curl 真调后端工具
  3) 校验它的回复里是否出现了**真实观测值**（分数/候选数），而不是空谈
"""
from __future__ import annotations

import json
import os
import sys
import time

import httpx

# 脚本自己打业务 API（脚本跑在 spectra-app 容器里，host 网络 → 回环可达）
SPECTRA = os.environ.get("SPECTRA_API_BASE", "http://127.0.0.1:8080").rstrip("/")
# ★ 但**写进给智能体的消息里的地址**必须是智能体可达的那个。
#   Hermes 在 bridge 网络（hermes-spectra_hermes-net），127.0.0.1:8080 对它而言
#   是它自己的网络命名空间 → curl (7) 连接失败，整轮预算耗在排查端口上，
#   一个工具都没调到（实测 153）。与 app.agent.orchestrator.hermes_api_base 同口径。
SPECTRA_PUBLIC = os.environ.get("HERMES_API_BASE_PUBLIC", "http://172.17.0.1:8080").rstrip("/")
HERMES = os.environ.get("HERMES_API_BASE", "http://127.0.0.1:8787").rstrip("/")
PROFILE = os.environ.get("HERMES_PROFILE", "spectra-retrieval-agent")
COOKIES = {"hermes_profile": PROFILE}


def api_get(path):
    r = httpx.get(SPECTRA + path, timeout=60.0)
    j = r.json()
    if not j.get("isSuccess"):
        raise RuntimeError(f"{path} 失败：{j.get('errorMessage')}")
    return j["data"]


def api_post(path, body):
    r = httpx.post(SPECTRA + path, json=body, timeout=180.0)
    j = r.json()
    if not j.get("isSuccess"):
        raise RuntimeError(f"{path} 失败：{j.get('errorMessage')}")
    return j["data"]


def pick_target():
    """找一个'有检索证据'的元素当靶子：优先落在灰色带的那个。"""
    ov = api_get("/ui/overview")
    if not ov["recent_batches"]:
        raise RuntimeError("没有批次：先跑 scripts/02_smoke_end_to_end.py 造数据")
    bid = ov["recent_batches"][0]["batch_id"]
    view = api_get(f"/ui/batch/{bid}")
    hit_ids = [e["element_id"] for e in view["evidences"]]
    if not hit_ids:
        raise RuntimeError("该批次没有证据记录")
    eid = hit_ids[0]
    res = api_post("/retrieval/search", {"element_id": eid, "enable_agent": False})
    best = res["hits"][0] if res["hits"] else None
    return bid, eid, res, best


def chat(message, timeout=420.0):
    r = httpx.post(f"{HERMES}/api/session/new", json={"profile": PROFILE},
                   cookies=COOKIES, timeout=30.0)
    sid = ((r.json() or {}).get("session") or {}).get("session_id")
    if not sid:
        raise RuntimeError(f"session/new 无 session_id：{r.status_code} {r.text[:200]}")
    print(f"  session_id = {sid}")
    r = httpx.post(f"{HERMES}/api/chat/start", json={"session_id": sid, "message": message},
                   cookies=COOKIES, timeout=30.0)
    stream_id = (r.json() or {}).get("stream_id")
    if not stream_id:
        raise RuntimeError(f"chat/start 无 stream_id：{r.status_code} {r.text[:200]}")
    print(f"  stream_id  = {stream_id}")

    parts, full, got_full, events = [], "", False, {}
    tools = []
    with httpx.stream("GET", f"{HERMES}/api/chat/stream", params={"stream_id": stream_id},
                      headers={"Accept": "text/event-stream"}, cookies=COOKIES,
                      timeout=httpx.Timeout(timeout, read=min(timeout, 240.0))) as sresp:
        if sresp.status_code != 200:
            raise RuntimeError(f"chat/stream HTTP {sresp.status_code}")
        event = ""
        for line in sresp.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
                events[event] = events.get(event, 0) + 1
            elif not line.startswith("data:"):
                continue
            else:
                raw = line.split(":", 1)[1].strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if event == "error" or obj.get("error"):
                    raise RuntimeError(f"对话 error 事件：{raw[:400]}")
                if event in ("token", "message.delta"):
                    parts.append(obj.get("text") or obj.get("delta") or "")
                elif event == "tool_start" or obj.get("tool"):
                    tools.append(str(obj.get("tool") or obj.get("name")))
                elif event == "message":
                    cand = obj.get("output") or obj.get("content") or ""
                    if len(cand) > len(full):
                        full = cand
                    got_full = True
                elif event in ("done", "stream_end"):
                    break
    reply = full if got_full and len(full) >= len("".join(parts)) else "".join(parts)
    print(f"  事件分布    = {events}")
    if tools:
        print(f"  工具事件    = {tools[:12]}")
    return reply, sid


def main():
    print(f"spectra = {SPECTRA}（脚本自用） / {SPECTRA_PUBLIC}（交给智能体）   "
          f"hermes = {HERMES}   profile = {PROFILE}\n")
    bid, eid, res, best = pick_target()
    print(f"[靶子] batch={bid}")
    print(f"       element={eid}  比对次数={res['compare_count']}  灰色带={res['in_gray_band']}")
    if best:
        print(f"       Top1: sim={best['sim_global']} final={best['final_score']} "
              f"geo={best['geo_inlier_ratio']} risk={best['risk_level']}")

    msg = (
        f"你在素镜 SPECTRA 系统里负责灰色带元素的取证补搜。"
        f"后端业务 API 在 {SPECTRA_PUBLIC}（你在容器里，**不要用 127.0.0.1**）。\n"
        f"现在有一个元素 element_id={eid}，服务端检索结果：比对 {res['compare_count']} 条，"
        f"Top1 相似度 {best['sim_global'] if best else 'NA'}，"
        f"最终分 {best['final_score'] if best else 'NA'}，灰色带={res['in_gray_band']}。\n\n"
        "请用 terminal 工具**真实执行**下面两条 curl，然后把观测结果原文回报给我：\n"
        f"1) curl -s -X POST {SPECTRA_PUBLIC}/agent/tools/image_search "
        f'-H "Content-Type: application/json" '
        f"-d '{{\"element_id\":\"{eid}\",\"engine\":\"hermes\",\"params\":{{\"top_k\":5}}}}'\n"
        f"2) curl -s -X POST {SPECTRA_PUBLIC}/agent/tools/crop_element "
        f'-H "Content-Type: application/json" '
        f"-d '{{\"element_id\":\"{eid}\",\"engine\":\"hermes\",\"params\":{{\"expand\":1.25}}}}'\n\n"
        "要求：\n"
        "- 不要臆造返回体，只回报 curl 真实输出的 isSuccess 与 data 里的关键字段"
        "（候选数量、Top1 的 element_id 与 score、重裁后的 bbox）；\n"
        "- 不要输出任何图片 base64；\n"
        "- 最后用一句话说：这两个工具的观测是否改变了你的判断（改变/不改变，为什么）。\n"
        "- 不要自行给出侵权定级结论，定级由服务端规则负责。"
    )
    print("\n[对话] 发起三段式…")
    t0 = time.time()
    reply, sid = chat(msg)
    print(f"\n--- 智能体回复（{time.time() - t0:.1f}s / {len(reply)} 字符）---\n{reply[:3500]}")

    # ★ 判据要能区分"它真的调到了工具"和"它诚实报告调不通"。
    #   早前只查"提到了候选数量/出现了分数"，那两条对**失败回执**同样成立
    #   （它会写"候选数量无法获得""Top1 相似度 1.0"），于是全连接失败也打出 3 个 PASS
    #   —— 这正是把"链路没通"误报成"agent 验证通过"的原因。
    failed = any(k in reply for k in ("Failed to connect", "连接失败", "没有监听",
                                      "未取得数据", "无法获得", "http_code=000", "port 8080"))
    checks = {
        "工具真的调通了（拿到了非空返回体）": not failed,
        "提到了候选数量": ("candidates" in reply) or ("候选" in reply),
        "出现了真实分数": any(ch.isdigit() and "." in reply for ch in reply),
        "遵守了不臆造/不定级": ("不构成法律意见" in reply) or ("定级" in reply),
    }
    print("\n=== 校验 ===")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"\n[续聊] 可直接问：POST {HERMES}/api/chat/start  session_id={sid}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:      # noqa: BLE001
        print(f"\n[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
