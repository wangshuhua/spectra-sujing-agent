"""界面 JS 必须能被解析 —— 语法错误会让整页按钮静默失效。

踩过的坑（本轮实测）：`hitTr` 从 `renderHits` 里拆出来时留了一行
`}).join('')`，`<script>` 整体解析失败 → `boot()` 根本没跑，
上传/检索/图谱/推理**所有** onclick 都是死的。但页面 HTML 照常返回 200,
`/ui/*` 接口也全都正常 —— 于是"接口全通、界面点不动"被当成了通过。
判据用 Node 的 vm.Script（浏览器同款解析器），不引新依赖；
无 node 环境时跳过而不是放行假绿之外，另有一条**不依赖 node** 的结构判据兜底。
"""
from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HTML = ROOT / "static" / "index.html"


def _script_body() -> str:
    src = HTML.read_text(encoding="utf-8")
    m = re.search(r"<script>(.*?)</script>", src, re.S)
    assert m, "index.html 里没有 <script> 块"
    return m.group(1)


@pytest.mark.skipif(shutil.which("node") is None, reason="本机没有 node")
def test_ui_script_parses(tmp_path):
    js = _script_body()
    f = tmp_path / "ui.mjs"
    f.write_text(js, encoding="utf-8")
    r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
    if r.returncode != 0:
        line = re.search(r"ui\.mjs:(\d+)", r.stderr)
        where = ""
        if line:
            n = int(line.group(1))
            where = f"\n  第 {n} 行: {js.splitlines()[n - 1].strip()[:120]}"
        pytest.fail(f"界面 <script> 解析失败（整页 onclick 会静默失效）：{r.stderr.strip()[:400]}{where}")


def test_ui_has_no_dangling_join_after_template_return():
    """不依赖 node 的兜底判据：`return \`...\`;` 之后不能紧跟 `}).join(...)`。

    这正是本轮那个 bug 的形状：函数体已经 return 完并闭合，却留着上一次
    重构删剩的链式尾巴 —— 语法炸掉，但 grep 'renderHits' 之类看不出异常。
    """
    js = _script_body()
    # 合法形状：  return rows.map(r => `…`).join('');   —— 模板与 .join 在同一条 return 表达式里
    # 炸掉的形状：函数已经 `return \`…\`;` 结束，下一行才是 `}).join(...)` —— 尾巴无主
    bad = re.findall(r"return\s+`(?:[^`]|\\.)*`\s*;\s*\n\s*\}\)\s*\.\s*join", js)
    assert not bad, (
        "检测到函数 `return \`…\`;` 结束后残留 `}).join(...)`（重构删剩的尾巴，"
        "会让整段 <script> 解析失败、全部 onclick 静默失效）")


def test_ui_states_the_legal_disclaimer_prominently():
    """需求硬要求：工具显著位置须标注免责口径。

    写在每条证据的 rationale 文本里**不算**——那是逐行举证说明，法务要的是
    工具级的责任边界声明，必须在页头/页脚这类不随面板滚动消失的位置。
    """
    src = HTML.read_text(encoding="utf-8")
    body = re.search(r"<body>(.*)</body>", src, re.S).group(1)
    assert "本工具为风险筛查辅助，不构成法律意见，最终侵权认定需法务确认" in body
    # 至少两处：页头常驻横幅 + 页脚，任一被折叠/截断另一处仍在
    assert body.count("不构成法律意见") >= 2, "免责声明只出现一次，位置不够显著"


def test_ui_exposes_batch_report_export():
    """需求硬要求：支持批量上传并导出 CSV 风险清单 —— 后端通、界面无入口不算交付。"""
    src = HTML.read_text(encoding="utf-8")
    assert 'id="btn-csv"' in src, "界面上没有导出按钮"
    js = _script_body()
    assert "/risk/export" in js and "/risk/download" in js, "导出按钮没有对接后端契约"
    # kinds 是数组（ExportRequest.kinds）；写成单数 kind 会 422，按钮点了没反应
    assert re.search(r"kinds\s*:\s*\[", js), "调用 /risk/export 必须传 kinds 数组"
    assert "evidence_csv" in js
