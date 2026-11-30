# -*- coding: utf-8 -*-
"""06_smoke_hermes_live.py —— 对**真实** Hermes 节点做端到端冒烟（需要网络可达）。

覆盖：形态探测 / 同步对话出真回答 / 流式管道 / 多轮上下文 / 错误不被当成成功。
离线单测见 test/test_hermes_gateway_mode.py（这份补的是"真节点真的能答"）。

跑法：
    HERMES_LIVE_BASE=http://10.0.40.153:8642 \
    HERMES_LIVE_KEY=<API_SERVER_KEY> .venv/bin/python scripts/06_smoke_hermes_live.py

★ 密钥只从环境变量读，**不写进仓库**：默认值只留地址，方便本地手跑。
"""
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

os.environ["HERMES_API_BASE"] = os.environ.get("HERMES_LIVE_BASE", "http://10.0.40.153:8642")
os.environ["HERMES_MODE"] = os.environ.get("HERMES_LIVE_MODE", "auto")
os.environ["HERMES_PROFILE"] = os.environ.get("HERMES_LIVE_PROFILE", "hermes-agent")
if os.environ.get("HERMES_LIVE_KEY"):
    os.environ["HERMES_API_KEY"] = os.environ["HERMES_LIVE_KEY"]

from app.agent import hermes_task_client as htc  # noqa: E402

if not htc.HERMES_API_KEY:
    sys.exit("缺 HERMES_LIVE_KEY（= Hermes 部署侧 API_SERVER_KEY）：不注入密钥时拒绝跑，"
             "避免把 401 误报成链路故障")

fails = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + ("  | " + str(detail)[:220] if detail else ""))
    if not cond:
        fails.append(name)


base = htc._pick_base()
check("0. base 已配置", bool(base), base)

mode = htc.resolve_mode(base)
check("1. 形态探测 = gateway", mode == "gateway", mode)

profiles = htc.list_profiles(base)
check("2. /v1/models 列出身份", "hermes-agent" in profiles, profiles)

# 3) 同步 submit → wait（走后台线程 + 内存任务表）
sub = htc.submit_task("只回答两个字：连通")
ok, info, reply, sid, used_base = htc.wait_task(sub["task_id"], total_timeout=120, with_session=True)
res = (info or {}).get("result") or {}
check("3. 同步对话出真回答", bool(ok) and "连通" in (reply or ""), repr(reply))
check("4. 无错误泄漏进 reply", not res.get("error"), res.get("error"))
check("5. usage.prompt_tokens > 0", (res.get("usage") or {}).get("prompt_tokens", 0) > 0,
      res.get("usage"))
check("6. mode 记录为 gateway", res.get("mode") == "gateway", res.get("mode"))
print("      thread_id =", sid, " base =", used_base)

# 4) 流式直连（校验 SSE 增量拼接 + [DONE] 收尾不炸）
import httpx  # noqa: E402
text = ""
with httpx.Client(timeout=httpx.Timeout(connect=20, read=120, write=30, pool=30)) as c:
    with c.stream("POST", base + "/v1/chat/completions",
                  json={"model": "hermes-agent", "stream": True,
                        "messages": [{"role": "user", "content": "只回答两个字：连通"}]},
                  headers=htc._headers()) as r:
        check("7. 流式 HTTP 200", r.status_code == 200, r.status_code)
        for etype, data in htc._iter_sse_events(r.iter_lines()):
            if isinstance(data, dict) and data.get("error"):
                check("7b. 流内无 error", False, data)
            ch = ((data or {}).get("choices") or [{}])[0]
            text += ((ch.get("delta") or {}).get("content") or "")
# 注意：直连 /v1/chat/completions 打的是**裸 LLM 网关**（自称"电气大模型"），
# 不是 Hermes Agent 运行时 —— 所以这里不能拿"连通"当断言，只验流式管道本身。
check("8. 流式管道通(非空/无异常收尾)", len(text.strip()) > 0, repr(text))

# 5) 续聊：同一 thread 回放历史。
#    用 chat_in_session 走**同步**路径：submit_task 的 task_id 是随机生成的，
#    除非显式传 session_id，否则每次都是新会话（这是设计，不是 bug）。
sid2 = "smoke_thread_%d" % int(time.time())
r1 = htc.chat_in_session(sid2, "记住这个数字：4721。只回答两个字：记住", base=base, timeout=90)
check("9. 会话首轮出真回答", "记住" in (r1 or ""), repr(r1))
check("9a. 会话历史落在 _THREADS（不在会被回收的 _RESULTS）",
      len(htc._thread_messages(sid2)) == 2, htc._thread_messages(sid2))
r2 = htc.chat_in_session(sid2, "我刚才让你记住的数字是多少？只输出那四个数字，不要其他文字。",
                         base=base, timeout=90)
check("9b. 多轮上下文靠内存 history 回放生效", "4721" in (r2 or ""), repr(r2))

# 5b) submit_task 不传 session_id → 必须是独立会话（不能串台）
sub2 = htc.submit_task("我刚才让你记住的数字是多少？只回答四个字以内。")
ok2, info2, reply2 = htc.wait_task(sub2["task_id"], total_timeout=120)
check("9c. 未传 session_id 时不串会话（拿不到 4721）",
      bool(ok2) and "4721" not in (reply2 or ""), repr(reply2))

# 6) 错误不被当成成功：错 key 必须让 is_finished 且 error 非空、reply 不含假答案
os.environ["X"] = "1"
saved = htc.HERMES_API_KEY
htc.HERMES_API_KEY = "obviously-wrong-key"
sub3 = htc.submit_task("只回答两个字：连通")
ok3, info3, reply3 = htc.wait_task(sub3["task_id"], total_timeout=60)
err3 = ((info3 or {}).get("result") or {}).get("error") or ""
check("10. 错 key 不会伪装成成功", (not reply3) or "鉴权失败" in err3, err3[:160])
htc.HERMES_API_KEY = saved

# 7) engine_snapshot 如实上报
snap = htc.engine_snapshot()
check("11. snapshot 含 mode/auth", snap.get("modes", {}).get(base) == "gateway"
      and snap.get("auth") == "bearer", snap)

print()
print("=" * 60)
print("FAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
