"""SQLAlchemy 引擎/会话（照 secai_hr_manager_agent/database.py）。

- PG 为主；未配 PG 时 config 已回退 SQLite（connect_args 放宽 + 跳过 PG 池参数）。
- `get_db()` 供 FastAPI 依赖注入，请求成功自动 commit、异常自动 rollback。
"""
from __future__ import annotations

import logging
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


def init_db() -> None:
    """开发期建表（生产用 sql/001_init.sql 走迁移）。幂等。"""
    import model  # noqa: F401  确保模型注册到 Base.metadata

    Base.metadata.create_all(bind=engine)
    logger.info("事实账表已就绪（backend=%s）", engine.url.get_backend_name())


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
