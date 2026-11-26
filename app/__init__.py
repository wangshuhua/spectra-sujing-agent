"""业务实现层（与 api/ 分离，照 secai_hr_manager_agent 布局）。

  decompose  L2 三路证据合并分解
  embed      特征抽取 → Milvus upsert（幂等键 sha256+model_ver）
  retrieval  双路召回 + RRF + LoFTR 几何校验 + 域名分类 + 融合打分
  graph      四节点六边回写 + 四条推理
  agent      6 工具 + LangGraph 决策（默认）/ Hermes 客户端（可选）+ trace + 护栏
  rl         Bandit 预算门控 + 分桶阈值 + review 回流
  risk       三级判定 + 组合推理 + CSV/报告导出
  queue      PG 状态权威 + Redis 就绪指针，6 并发
"""
