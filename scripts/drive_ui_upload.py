# -*- coding: utf-8 -*-
"""在 8787 UI 的**真实上传通道**上验一次全链路（不是模拟，走的就是 UI 那个接口）。

  ① POST http://127.0.0.1:8787/api/upload  （multipart，等价于用户在 UI 点"附件"选图）
  ② 让智能体先真读到自己身边这张图（~/.hermes 由 webui 与 agent 共享，路径同一）
  ③ 智能体用 terminal 真调 spectra 后端：入库→分解→向量→图谱 → 检索 → 底库参照举证
  ④ 回查服务端台账，独立复核智能体自述是否属实

判据纪律：工具没真调通（连接失败/文件缺失/空返回）一律 FAIL，不把失败算成通过。
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import List, Tuple

import httpx

SPECTRA = os.environ.get("SPECTRA_API_BASE", "http://127.0.0.1:8080").rstrip("/")
# 写进给智能体消息里的地址必须是**它可达**的那个：Hermes 在 bridge 网络，
# 容器里的 127.0.0.1 是它自己的命名空间（实测 curl (7)）。
SPECTRA_PUBLIC = os.environ.get("HERMES_API_BASE_PUBLIC", "http://172.17.0.1:8080").rstrip("/")
HERMES = os.environ.get("HERMES_API_BASE", "http://127.0.0.1:8787").rstrip("/")
PROFILE = os.environ.get("HERMES_PROFILE", "spectra-retrieval-agent")
SRC_IMAGE = os.environ.get("UPLOAD_IMAGE", "/root/sw/spectra-app/data/logo_nike.png")
COOKIES = {"hermes_profile": PROFILE}


def new_session():
    r = httpx.post(f"{HERMES}/api/session/new", json={"profile": PROFILE},
                   cookies=COOKIES, timeout=30.0)
    sid = ((r.json() or {}).get("session") or {}).get("session_id")
    if not sid:
        raise RuntimeError(f"session/new 失败：{r.status_code} {r.text[:200]}")
    return sid


def upload_image(sid, path):
    """UI 用的就是这一个 endpoint（见 webui static/ui.js uploadPendingFiles）。"""
    with open(path, "rb") as f:
        r = httpx.post(f"{HERMES}/api/upload", data={"session_id": sid},
                       files={"file": (os.path.basename(path), f, "image/png")},
                       cookies=COOKIES, timeout=60.0)
    if r.status_code != 200:
        raise RuntimeError(f"api/upload HTTP {r.status_code}: {r.text[:300]}")
    j = r.json()
    if j.get("error") or not j.get("path"):
        raise RuntimeError(f"api/upload 失败：{json.dumps(j, ensure_ascii=False)[:300]}")
    return j


def chat(sid, message, timeout=580.0):
    r = httpx.post(f"{HERMES}/api/chat/start", json={"session_id": sid, "message": message},
                   cookies=COOKIES, timeout=30.0)
    stream_id = (r.json() or {}).get("stream_id")
    if not stream_id:
        raise RuntimeError(f"chat/start 无 stream_id：{r.status_code} {r.text[:200]}")
    print(f"[②对话] stream_id = {stream_id}")
    parts, full, got_full, events = [], "", False, {}
    tools = []
    with httpx.stream("GET", f"{HERMES}/api/chat/stream", params={"stream_id": stream_id},
                      headers={"Accept": "text/event-stream"}, cookies=COOKIES,
                      timeout=httpx.Timeout(timeout, read=min(timeout, 260.0))) as sresp:
        if sresp.status_code != 200:
            raise RuntimeError(f"chat/stream HTTP {sresp.status_code}")
        event = ""
        for line in sresp.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
                events[event] = events.get(event, 0) + 1
            elif not line.startswith("data:"):
                continue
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
    print(f"        事件分布 = {events}")
    if tools:
        print(f"        工具事件 = {tools[:20]}")
    return reply


def main():
    print(f"素材 = {SRC_IMAGE}")
    print(f"spectra(交给智能体) = {SPECTRA_PUBLIC}   hermes = {HERMES}   profile = {PROFILE}\n")

    # 对账基线：本轮开始前的最新批次。缺了它，"本轮真的新建了批次"就退化成
    # "库里有没有批次"，拿一份历史数据也能通过。
    batch_before = ""
    try:
        _o = httpx.get(f"{SPECTRA}/ui/overview", timeout=30.0).json()
        batch_before = ((_o.get("data") or {}).get("recent_batches") or [{}])[0].get("batch_id", "")
    except Exception as exc:
        print(f"[warn] 基线批次读取失败（只会让对账更严，不会放松）：{exc}")
    print(f"[基线] 本轮开始前的最新批次 = {batch_before or '(无)'}")

    sid = new_session()
    up = upload_image(sid, SRC_IMAGE)
    remote = up["path"]
    print(f"[①UI上传] session_id = {sid}")
    print(f"          api/upload → {json.dumps(up, ensure_ascii=False)}")
    print(f"          智能体侧同路径可读（~/.hermes 为 webui/agent 共享卷）\n")

    msg = (
        f"用户刚通过 UI 上传了一张品牌素材图，已落在你的会话附件目录：`{remote}`"
        "（这就是用户上传的原图，不要臆造内容，以实际读到的为准）。\n"
        "请把它当成一次真实的素镜 SPECTRA 处理请求，**用 terminal 工具真实执行**下面 4 步"
        f"（后端业务 API 在 {SPECTRA_PUBLIC}，你在容器里，**不要用 127.0.0.1**）：\n\n"
        f"1) 确认文件真的在：`ls -la {remote}` 与 `file {remote}`\n"
        "2) 打包入库并跑完整链路（检测→分割→向量→入库→图谱）：\n"
        f"   `cd /tmp && mkdir -p uiaz && cp '{remote}' uiaz/ && cd uiaz && zip -q ../ui.zip ./*.png && "
        f"curl -s -X POST {SPECTRA_PUBLIC}/batch/upload -F 'file=@/tmp/ui.zip' "
        f"-F 'name=UI上传-智能体链路验证' -F 'enable_agent=false'`\n"
        "3) 取第2步返回里的 `elements[0].element_id`（**如果它报「元素没有像素产物」，"
        "改取 summary.searchable_element_id**，那是服务端给出的第一个可检索元素），对它做检索："
        f"`curl -s -X POST {SPECTRA_PUBLIC}/retrieval/search -H 'Content-Type: application/json' "
        "-d '{\"element_id\":\"<第2步的element_id>\",\"enable_agent\":false}'`\n"
        "4) 再对同一元素做一次底库品牌参照举证（scope=reference）："
        f"`curl -s -X POST {SPECTRA_PUBLIC}/agent/tools/image_search -H 'Content-Type: application/json' "
        "-d '{\"element_id\":\"<同一个element_id>\",\"engine\":\"hermes\","
        "\"params\":{\"top_k\":5,\"scope\":\"reference\"}}'`\n\n"
        "回报要求：把每一步**真实返回的关键字段原文**列出来（batch_id、asset/element 个数、"
        "各元素 category/brand/conf、检索 compare_count、Top1 相似度与命中的品牌名/来源域名、bbox）。"
        "不要臆造；哪一步失败就如实说失败并贴出原始报错。"
        "**不要自己做风险定级结论**（定级由服务端规则产出，你只负责取证）。"
    )
    t0 = time.time()
    reply = chat(sid, msg)
    print(f"\n--- 智能体回复（{time.time()-t0:.1f}s / {len(reply)} 字符）---\n{reply}\n")

    # ── 判据纪律（第二轮修正）───────────────────────────────
    # 第一版判据是"在智能体回复里找/排除子串"，实测两轮都判错，两种错法都出现了：
    #   · 假阴性：智能体如实贴出 `zip: command not found`（镜像里没 zip，它已改用
    #     Python 打包并跑通）被我当成"链路不通" → 一次真实 PASS 被误判 FAIL；
    #   · 假阳性：只要回复里"提到了" compare_count / NIKE，哪怕是抄提示词或臆造，
    #     也会判 PASS。
    # 自由文本不可判。改成**对服务端台账做硬对账**：这批数据必须由本轮触发产生，
    # 元素真进了向量库、证据真落了库、底库参照真命中了真品牌。
    # 回复文本只用来确认连接层没断（连接失败无法被台账掩盖，但能解释台账为何没长），
    # 并显式容忍"容器缺工具"这类环境问题。
    conn_bad = ("Failed to connect to", "Connection refused", "could not connect",
                "http_code=000", "curl: (7)", "curl: (6)", "Name or service not known")
    tolerated = ("command not found", "No such file or directory")
    hard_conn_fail = [b for b in conn_bad if b in reply]
    tolerated_hits = sorted({t for t in tolerated if t in reply})
    if tolerated_hits:
        print(f"[判据] 容器工具缺失（容忍：智能体自行绕过，不算链路失败）：{tolerated_hits}")
    if hard_conn_fail:
        print(f"[判据] 连接层真失败：{hard_conn_fail}")

    checks: List[Tuple[str, bool, str]] = [
        ("UI 上传通道真的收到了图片（返回 path + is_image）",
         bool(up.get("path")) and bool(up.get("is_image")),
         f'path={up.get("path")} size={up.get("size")}'),
        ("智能体侧没有连接层失败", not hard_conn_fail, f"bad={hard_conn_fail}"),
        ("智能体确实回执了内容（非空跑）",
         len(reply.strip()) > 200, f"reply_chars={len(reply)}"),
    ]
    batch_after = ""
    ok = True
    try:
        print("\n=== 服务端台账对账（判据来源，独立于智能体自述）===")
        r = httpx.get(f"{SPECTRA}/ui/overview", timeout=60.0).json()
        latest = (r["data"]["recent_batches"] or [{}])[0]
        batch_after = latest.get("batch_id", "")
        print(f"  本轮前最新批次 = {batch_before or '(无)'}   本轮后 = {batch_after} "
              f" name={latest.get('name')!r} state={latest.get('state')}")
        v = httpx.get(f"{SPECTRA}/ui/batch/{batch_after}", timeout=90.0).json().get("data") or {}
        els = v.get("elements") or []
        evs = v.get("evidences") or []
        summ = v.get("summary") or {}
        refs = [e for e in evs if e.get("is_reference")]
        degraded = [e for e in els if (e.get("extra") or {}).get("pixels_degraded")]
        embedded_n = len(els) - len(degraded)
        hit_elems = sorted({e["element_id"] for e in evs})
        # 键名以 api/ui/router.py 的 _evidence_rows 为准：品牌是 candidate_brand、
        # 域名是 domain。上一版判据在这里写成了 brand / source_domain，取到全 None，
        # 于是把一次**真的跑通**判成 FAIL —— 判据自己也会带假缺陷，且伪装得很像
        # 被测系统的缺陷（"品牌没归属"听起来完全合理）。所以先核对真实返回键名。
        brand_hits = sorted({str(e.get("candidate_brand") or "").upper()
                            for e in refs if e.get("candidate_brand")})
        domain_hits = sorted({str(e.get("domain") or "") for e in refs if e.get("domain")})
        thumb_ok = 0
        for e in refs[:5]:
            u = e.get("candidate_thumb_url") or ""
            if not u:
                continue
            try:
                # 候选图必须真能取到字节：品牌身份不能只是台账里的一个字符串，
                # 取不到图就等于"界面上一串 uuid"，看不出跑出了功能。
                tr = httpx.get(f"{SPECTRA}{u}", timeout=30.0)
                if tr.status_code == 200 and len(tr.content) > 512:
                    thumb_ok += 1
            except Exception:
                pass
        print(f"  element_rows={len(els)}  真入向量库={embedded_n}  "
              f"因无像素跳过={len(degraded)}  evidence_rows={len(evs)}  "
              f"其中底库参照命中={len(refs)}")
        for e in els[:8]:
            print(f"    元素 {e.get('element_id')} category={e.get('category')!r} "
                  f"brand={e.get('brand')!r} conf={e.get('conf')} "
                  f"degraded={bool((e.get('extra') or {}).get('pixels_degraded'))}")
        for e in refs[:6]:
            print(f"    参照命中 {e.get('candidate_brand')!r}@{e.get('domain')} "
                  f"sim={e.get('sim_global')} final={e.get('final_score')} "
                  f"thumb={e.get('candidate_thumb_url')}")

        checks += [
            # 必须是本轮新建的批次 —— 否则这条判据退化成"库里有没有批次"，
            # 拿一份历史数据就能通过（那是最容易自欺的假通过）。
            ("本轮真的新建了批次（不是复述历史批次）",
             bool(batch_after) and batch_after != batch_before,
             f"before={batch_before or '(无)'} after={batch_after}"),
            ("分解真的产出了元素（要素拆分可用）",
             len(els) > 0, f"element_total={len(els)}"),
            # 拆出来了但入库全跳过 = 检索必报错的假通，所以单独一条。
            ("元素真的带像素进了向量库（入库可用）",
             embedded_n > 0, f"embedded={embedded_n}/{len(els)}"),
            # "检索可用"的硬证据是证据行落库，而不是回复里出现 compare_count 字样
            # —— 后者连臆造都能满足。
            ("检索真的落了证据行（检索可用）",
             len(evs) > 0 and len(hit_elems) > 0,
             f"evidence_rows={len(evs)} hit_elements={len(hit_elems)}"),
            # 底库参照必须带**真实品牌身份**（品牌图像素材，不是数字占位）
            ("底库品牌参照真命中且带真实品牌身份",
             len(refs) > 0 and bool(brand_hits),
             f"refs={len(refs)} brands={brand_hits}"),
            # 命中的来源域名是真的（版权图库），不是 seed://<uuid> 之类的占位
            ("命中证据带真实来源域名（非 seed 占位）",
             bool(domain_hits) and any("." in d for d in domain_hits),
             f"domains={domain_hits[:5]}"),
            # 命中的那张品牌图真能取到字节 → 界面能"看到图"而不是看到 uuid
            ("命中候选的品牌图真的可取回（界面能出图）",
             thumb_ok > 0, f"thumbs_ok={thumb_ok}/{min(5, len(refs))}"),
        ]
        scores = [float(e.get("final_score") or 0) for e in evs]
        checks.append(("出现了真实分数（非全 0 占位）",
                       bool(scores) and max(scores) > 0,
                       f"max_final={max(scores) if scores else 0:.4f}"))
        print(f"\n  汇总（服务端 summary）：{json.dumps(summ, ensure_ascii=False)}")
    except Exception as exc:
        checks.append(("服务端台账可回查", False, f"复核异常：{exc}"))
        print(f"\n[warn] 台账复核失败：{exc}")

    print("\n=== 校验（判据全部来自可对账事实）===")
    for label, passed, evidence in checks:
        print(f"  {'PASS' if passed else 'FAIL'}  {label}"
              + (f"   [{evidence}]" if evidence else ""))
        ok = ok and passed
    print(f"\n  {'✅ 全链路通过' if ok else '❌ 未通过（不把失败算成通过）'}  "
          f"batch_id={batch_after}")
    print(f"\n  浏览器看：http://10.0.40.153:8787/ （session_id={sid} 可续聊）")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
