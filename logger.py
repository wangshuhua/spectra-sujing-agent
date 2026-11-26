"""全局日志（照 secai_hr_manager_agent：按天切割 + 保留 7 天 + 控制台）。

额外注入 `[ctx]` 前缀：batch_id / element_id / agent round 等，便于"过程全留痕"
（§4.2 护栏第 4 条）从日志侧回放。
"""
from __future__ import annotations

import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from contexts import ctx_batch_id, ctx_element_id, ctx_run_id


class _CtxFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        record.batch_id = _safe(ctx_batch_id)
        record.element_id = _safe(ctx_element_id)
        record.run_id = _safe(ctx_run_id)
        return True


def _safe(var) -> str:
    try:
        return var.get() or "-"
    except LookupError:
        return "-"


def configure_logging(
    log_dir: str = "logs",
    log_file: str = "spectra_sujing_agent.log",
    log_level: int = logging.INFO,
) -> None:
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    log_format = (
        "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d "
        "- [batch=%(batch_id)s element=%(element_id)s run=%(run_id)s] - %(message)s"
    )
    formatter = logging.Formatter(log_format)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    file_handler = TimedRotatingFileHandler(
        filename=f"{log_path}/{log_file}",
        when="midnight",
        interval=1,
        backupCount=7,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)
    file_handler.addFilter(_CtxFilter())
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.addFilter(_CtxFilter())
    root_logger.addHandler(console_handler)
    root_logger.setLevel(log_level)
