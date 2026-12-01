# -*- coding: utf-8 -*-
'''钉住"真模型服务必须写在 compose 里"这条部署事实。

起因（153 实测）：detector/segmenter 的 BASE 只在临时 `docker exec` 的环境变量里
给过，没进 compose。`docker restart spectra-app` 之后配置蒸发，进程静默回落成
伪代码检测器：检测框落在空白处 → 元素子图纯白 → 真双塔把它们全编成同一类
"空白向量" → 真品牌参照一条都召不回。

现象是"某批次 13 元素 11 个纯白"，而接口全程 200、验证脚本判据全绿 ——
诚实面板虽然如实报了 detector:false，但没人会每个批次去盯面板。
所以这类问题不能只靠"人去看面板"，得有两道机械闸：

1. 部署声明层（本文件前半）：compose 的 environment 必须逐能力位声明真服务，
   改配置漏掉就直接失败；
2. 进程启动层（本文件后半）：配了 USE_REAL 却打不到 /readyz 就拒绝启动，
   绝不"配置说要用真的、实际偷偷用假的"。
'''
from __future__ import annotations

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "deploy" / "app" / "docker-compose.yml"

# 能力位 → (BASE 键, USE_REAL 键, 真服务端口)
REAL_CAPS = {
    "detector": ("DETECTOR_BASE", "DETECTOR_USE_REAL", "8091"),
    "segmenter": ("SEGMENTER_BASE", "SEGMENTER_USE_REAL", "8090"),
    "embed": ("EMBED_BASE", "EMBED_USE_REAL", "8092"),
}


@pytest.fixture(scope="module")
def app_env_block() -> str:
    # environment 块 = 从 "    environment:" 起，到下一个缩进 ≤4 空格的键为止
    lines = COMPOSE.read_text(encoding="utf-8").split("\n")
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == "environment:")
    except StopIteration:
        pytest.fail("compose 里找不到 spectra-app 的 environment 块（结构变了？同步改本判据）")
    block: list[str] = []
    for ln in lines[start + 1:]:
        if ln.strip() and not ln.startswith("      "):
            break
        block.append(ln)
    assert block, "environment 块是空的"
    return "\n".join(block)


@pytest.mark.parametrize("cap", sorted(REAL_CAPS))
def test_compose_declares_real_model_service(app_env_block, cap):
    keys, port = REAL_CAPS[cap][:2], REAL_CAPS[cap][2]
    base_key, use_key = keys
    base_line = re.search(rf"^\s*{base_key}:\s*(\S+)\s*$", app_env_block, re.M)
    use_line = re.search(rf"^\s*{use_key}:\s*\"?(\w+)\"?\s*$", app_env_block, re.M)
    assert base_line, f"{base_key} 未写进 compose：重启后 {cap} 会静默回落伪代码"
    assert use_line and use_line.group(1).lower() == "true", \
        f"{use_key} 未显式为 true：{cap} 会被当作伪代码"
    assert port in base_line.group(1), \
        f"{base_key}={base_line.group(1)} 不指向 {port}（153 上 {cap} 真服务的端口）"


def test_startup_refuses_to_boot_when_real_service_unreachable(monkeypatch):
    """配了 USE_REAL=true 但服务打不到 → 必须抛错，不能带着伪代码检测器上线。"""
    import main as main_mod

    class _FakeCfg:
        DETECTOR_USE_REAL = True
        DETECTOR_BASE = "http://127.0.0.1:1"      # 必然连接拒绝
        SEGMENTER_USE_REAL = False
        SEGMENTER_BASE = ""
        EMBED_USE_REAL = False
        EMBED_BASE = ""

    import config

    for name, val in _FakeCfg.__dict__.items():
        if not name.startswith("_"):
            monkeypatch.setattr(config, name, val)

    with pytest.raises(RuntimeError) as exc:
        main_mod._require_real_model_services()
    msg = str(exc.value)
    assert "detector" in msg and "拒绝启动" in msg
    # 报错必须给出可执行的处置路径，而不是只说"不行"
    assert "_USE_REAL" in msg


def test_startup_passes_when_no_capability_claims_real(monkeypatch):
    """一个真服务都没配 → 只警告不拦启动（全伪代码是明确选择，面板会如实标）。"""
    import main as main_mod
    import config

    for name in ("DETECTOR_USE_REAL", "SEGMENTER_USE_REAL", "EMBED_USE_REAL"):
        monkeypatch.setattr(config, name, False)
    for name in ("DETECTOR_BASE", "SEGMENTER_BASE", "EMBED_BASE"):
        monkeypatch.setattr(config, name, "")

    main_mod._require_real_model_services()      # 不抛即通过
