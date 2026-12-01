"""SQLAlchemy 引擎/会话（照 secai_hr_manager_agent/database.py）。

- PG 为主；未配 PG 时 config 已回退 SQLite（connect_args 放宽 + 跳过 PG 池参数）。
- `get_db()` 供 FastAPI 依赖注入，请求成功自动 commit、异常自动 rollback。
"""
from __future__ import annotations

import logging
from typing import List
from datetime import datetime

from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker

from config import DB_CONFIG
from contexts import ctx_app_id, ctx_module_id, ctx_update_by

logger = logging.getLogger(__name__)

_engine_kwargs = dict(
    url=DB_CONFIG["database_url"],
    future=True,
    max_overflow=50,
    pool_size=30,
    pool_recycle=60 * 20,
    pool_timeout=30,
)
if _engine_kwargs["url"].startswith("sqlite"):
    _engine_kwargs = dict(
        url=DB_CONFIG["database_url"],
        future=True,
        connect_args={"check_same_thread": False},
    )

engine = create_engine(**_engine_kwargs)

# 后台任务用：不挂上下文过滤事件
NoFilterSession = sessionmaker(bind=engine, autocommit=False, autoflush=False)

Base = declarative_base()

Session = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def get_db():
    db_session = Session()
    try:
        yield db_session
        db_session.commit()
    except Exception:
        db_session.rollback()
        raise
    finally:
        db_session.close()


# 开发期补列清单：create_all 只建新表，**不会给已存在的表加列**。
# 153 上的 SQLite 库已经累积了 11 个批次的历史数据，不能靠"删库重建"改表 ——
# 那样会把"哪些批次是真的"这段过程证据一起抹掉。
_ADDED_COLUMNS = (
    ("element", "pixels_degraded", "BOOLEAN DEFAULT 0"),
    ("element", "pixels_note", "VARCHAR(512) DEFAULT ''"),
    ("evidence", "candidate_brand", "VARCHAR(128) DEFAULT ''"),
)


def _migrate_added_columns() -> List[str]:
    """幂等补列；返回本次真正加上的列（用于日志，别把"已存在"报成"已迁移"）。"""
    added: List[str] = []
    with engine.begin() as conn:
        for table, column, ddl in _ADDED_COLUMNS:
            try:
                conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
                added.append(f"{table}.{column}")
            except Exception:      # noqa: BLE001  列已存在（重复启动）是唯一预期情况
                pass
    return added


def init_db() -> None:
    """开发期建表 + 补列（生产用 sql/001_init.sql 走迁移）。幂等。"""
    import model  # noqa: F401  确保模型注册到 Base.metadata

    Base.metadata.create_all(bind=engine)
    added = _migrate_added_columns()
    logger.info("事实账表已就绪（backend=%s）%s",
                engine.url.get_backend_name(),
                f"，补列 {added}" if added else "")


@event.listens_for(Session, "do_orm_execute")
def apply_app_id_filter(execute_state):
    try:
        app_id = ctx_app_id.get()
        module_id = ctx_module_id.get()
    except LookupError:
        return
    column_descriptions = execute_state.statement.column_descriptions
    if not column_descriptions:
        return
    model = column_descriptions[0].get("entity")
    if model is None:
        return
    if app_id and hasattr(model, "app_id"):
        execute_state.statement = execute_state.statement.where(model.app_id == app_id)
    if module_id and hasattr(model, "module_id"):
        execute_state.statement = execute_state.statement.where(model.module_id == module_id)


@event.listens_for(Session, "before_flush")
def before_flush_listener(session, flush_context, instances):
    try:
        app_id = ctx_app_id.get()
        module_id = ctx_module_id.get()
        update_by = ctx_update_by.get()
    except LookupError:
        return
    for obj in session.new:
        if app_id and hasattr(obj, "app_id"):
            obj.app_id = app_id
        if module_id and hasattr(obj, "module_id"):
            obj.module_id = module_id
        if hasattr(obj, "update_time"):
            obj.update_time = datetime.now()
        if hasattr(obj, "update_by") and update_by:
            obj.update_by = update_by
