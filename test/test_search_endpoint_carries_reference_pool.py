# -*- coding: utf-8 -*-
"""钉住：/retrieval/search 必须带底库候选池，否则界面"底库命中"一栏恒空。

缺陷现场（153 实测，批次 b_1b71e8fa）：
  · 验证脚本读 pipeline 落库的证据行 → refs=99、brands=[NIKE,COCACOLA,...] → 11/11 PASS
  · 同一批次在 UI 上点「检索」（POST /retrieval/search）→ 27 条 hits，is_reference 全 False
两边都对，只是走的是两条路：pipeline 与 agent tools 各自调了 load_reference_pool，
唯独界面直接点的这个接口把 seed_pool 留空。而 retrieve_element 的
reference_recall 在池为空时**直接返回 ([], [])** —— 整条底库参照分路静默失效，
接口照样 200、照样落证据。

"脚本全绿但界面上没有"是最坏的一种通过：交付演示看的是界面。
"""
from __future__ import annotations

import inspect


def test_search_and_dry_run_pass_a_seed_pool():
    """源码级：两处 retrieve_element 调用都必须显式带 seed_pool。

    行为级判据要拉真向量库+真底库，不适合放进单测；而这条失效的形态
    恰好是"调用点少了一个参数"，源码检查比 mock 更容易被绕过。
    """
    import api.retrieval.router as r

    src = inspect.getsource(r)
    calls = [ln.strip() for ln in src.split("\n") if "retrieve_element(" in ln
             and not ln.strip().startswith(("def ", "#", "from ", "import "))]
    assert calls, "找不到 retrieve_element 调用点（接口改了？同步改本判据）"
    joined = src.replace("\n", " ")
    n_pool = joined.count("retrieve_element(layer, seed_pool=load_reference_pool()")
    assert n_pool == len(calls), (
        f"{len(calls)} 处 retrieve_element 调用中只有 {n_pool} 处带底库候选池 —— "
        "漏掉的那条路上 is_reference 恒 False，界面底库命中栏会是空的")


def test_empty_seed_pool_silently_kills_reference_route():
    """行为级：证明"漏池"确实是静默失效，而不是会抛错（所以才需要上一条判据）。"""
    from app.retrieval.service import reference_recall

    class _L:
        element_id = "e_query"

    # 池为空 → 返回空列表而不是抛错。这正是它在界面上"看起来只是没命中"的原因。
    assert reference_recall(_L(), {}) == ([], [])


def test_library_header_still_documents_this_exact_failure():
    """库文件头注就是这个缺陷的说明；改动时别把注释和判据拆散。"""
    from app.retrieval import library

    doc = inspect.getdoc(library) or ""
    assert "seed://<element_id>" in doc and "检索能出分" in doc
