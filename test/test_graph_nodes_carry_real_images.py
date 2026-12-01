"""图谱中环（Source 节点）必须带**真实候选图 URL**，不能只剩空心圆 + 域名文字。

缺陷（本地实测 /ui/element/{id}）：
  static/index.html::drawGraph 对每个节点都按
  `/ui/image?element_id=<node.id>&which=rgba` 取图，而 Source 节点的 id 是
  `nike#trademark` / `www.gettyimages.com#24817503` 这种**图谱节点 id**，
  不是 element_id → 服务端返回 `200 application/json`（一段 isSuccess:false），
  浏览器拿它当 <img> 源必然画不出来。中心元素能出图、中环全是空圆，
  观感上就是"图谱是虚拟的/没做出来"，而底层 35 个节点、真品牌命中都在。

契约（两条路径都要满足：图库真读出 backend=openspg，与事实账重建 backend=mock）：
  · 每个有候选图的 Source 节点带 image_url，且指向 /ui/thumb（不是 /ui/image）
  · image_url 必须 percent-encode（底库 key 里带 `#`）
  · 同一来源多条证据 → 取 final_score 最高那张（代表图唯一，画面不抖）
  · 有品牌时标题带品牌名（"比中了谁家的图"要能读出来）
"""
from __future__ import annotations

from urllib.parse import quote


def _nodes_and_evidences():
    from api.ui.router import _attach_source_pics, _best_source_pics

    evidences = [
        {"element_id": "e_1", "source_url": "https://www.gettyimages.com/detail/24817503",
         "domain": "www.gettyimages.com", "final_score": 0.118,
         "candidate_brand": "NIKE",
         "candidate_thumb_url": "/ui/thumb?key=" + quote("ref_brands/nike#e7/rgba.png", safe="")},
        {"element_id": "e_1", "source_url": "https://www.gettyimages.com/detail/24817503",
         "domain": "www.gettyimages.com", "final_score": 0.99,      # 同来源更高分
         "candidate_brand": "NIKE",
         "candidate_thumb_url": "/ui/thumb?key=" + quote("ref_brands/nike#e4/rgba.png", safe="")},
        {"element_id": "e_1", "source_url": "https://www.visualchina.com/stock-photo/VCG41N",
         "domain": "www.visualchina.com", "final_score": 0.20,
         "candidate_brand": "COCACOLA",
         "candidate_thumb_url": "/ui/thumb?key=" + quote("ref_brands/cocacola#e4/rgba.png", safe="")},
        # 别的元素的证据不许混进来（邻域视图只服务被选中的那个元素）
        {"element_id": "e_other", "source_url": "https://www.shutterstock.com/image-vector/1",
         "domain": "www.shutterstock.com", "final_score": 0.99,
         "candidate_brand": "STARBUCKS",
         "candidate_thumb_url": "/ui/thumb?key=" + quote("ref_brands/starbucks#e7/rgba.png", safe="")},
    ]
    nodes = [
        {"id": "e_1", "label": "Element", "image_url": "/ui/image?element_id=e_1&which=rgba"},
        {"id": "www.gettyimages.com#24817503", "label": "Source",
         "domain": "www.gettyimages.com", "title": "www.gettyimages.com"},
        {"id": "www.visualchina.com#VCG41N", "label": "Source",
         "domain": "www.visualchina.com", "title": "www.visualchina.com"},
    ]
    _attach_source_pics(nodes, _best_source_pics(evidences, "e_1"))
    return {n["id"]: n for n in nodes}


def test_source_nodes_get_real_candidate_images():
    by = _nodes_and_evidences()
    nike = by["www.gettyimages.com#24817503"]
    assert nike.get("image_url"), "Source 节点没拿到候选图 —— 中环又会变成空心圆"
    assert nike["image_url"].startswith("/ui/thumb?key="), \
        f"候选图必须走 /ui/thumb（/ui/image 只认 element_id）：{nike['image_url']}"
    assert "%23" in nike["image_url"], f"key 里的 # 必须编码：{nike['image_url']}"


def test_representative_pic_is_the_highest_scoring_one():
    """同一来源被多条证据命中时代表图必须唯一，且取分最高的那张。"""
    by = _nodes_and_evidences()
    assert "nike%23e4" in by["www.gettyimages.com#24817503"]["image_url"], \
        "代表图没取最高分那张（画面会随取数顺序抖）"


def test_source_title_shows_brand():
    by = _nodes_and_evidences()
    assert by["www.gettyimages.com#24817503"]["title"].startswith("NIKE")
    assert by["www.visualchina.com#VCG41N"]["title"].startswith("COCACOLA")


def test_other_elements_evidence_does_not_leak_in():
    by = _nodes_and_evidences()
    for n in by.values():
        assert "starbucks" not in (n.get("image_url") or "").lower()


def test_element_view_wires_it_up():
    """回归：挂载必须发生在 element_view 里，两条子图路径都要过一遍。

    只测 helper 不够 —— 早前就是这个渲染口径没人接：数据在 /ui/thumb 里，
    前端却按 /ui/image 取，两个 endpoint 都各自"测试通过"。
    """
    import inspect

    from api.ui.router import element_view

    src = inspect.getsource(element_view)
    assert "_attach_source_pics" in src, "element_view 不再给 Source 节点挂图了"
    assert "_best_source_pics(evidences, element_id)" in src


def test_rebuild_subgraph_still_emits_from_source_edges():
    """事实账重建路径必须仍然产出 FROM_SOURCE 边（挂图改造时最容易连声明一起删）。"""
    import inspect

    from api.ui.router import _rebuild_subgraph

    src = inspect.getsource(_rebuild_subgraph)
    assert '"type": "FROM_SOURCE"' in src
    assert "seen_src = set()" in src, "seen_src 未声明 → 这个函数会直接 NameError"


def test_brand_trademark_nodes_get_pics_too():
    """`<brand>#trademark` 这类图谱节点也必须拿到图。

    它们的 source_url 是 seed://<element_uuid>，_source_key 推不出品牌名；
    只按 source_key 匹配的话，中环里"最该露脸"的品牌节点反而全是空心圆。
    """
    from api.ui.router import _attach_source_pics, _best_source_pics

    evidences = [{"element_id": "e_1", "source_url": "seed://e_9080d2eb",
                  "domain": "", "final_score": 0.42, "candidate_brand": "NIKE",
                  "candidate_thumb_url": "/ui/thumb?key=" + quote("ref_brands/nike#e7/rgba.png", safe="")}]
    nodes = [{"id": "nike#trademark", "label": "Source", "domain": "", "title": "nike"}]
    _attach_source_pics(nodes, _best_source_pics(evidences, "e_1"))
    assert nodes[0].get("image_url"), "品牌节点没拿到候选图"
    assert nodes[0]["title"].startswith("NIKE")
