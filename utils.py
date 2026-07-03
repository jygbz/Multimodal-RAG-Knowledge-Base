"""统一日志与异常处理工具模块

提供：
1. 日志工具：get_logger(name) 返回配置好的 logger（控制台 + 文件输出）
2. 自定义异常：RAGError 基类及其子类（ParseError/ChunkError/EmbedError/StorageError/RetrieveError/GenerateError）
3. 通用异常装饰器：@handle_exceptions 捕获自定义异常并记录日志后重新抛出
"""
import logging
import os
from functools import wraps
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable, Optional, Type

# 尝试从 config 导入日志配置；若 config 不可用则使用默认值
try:
    from config import settings
    _LOG_LEVEL = settings.log.level
    _LOG_DIR = Path(settings.log.log_dir)
    _LOG_FILE = settings.log.log_file
    _MAX_BYTES = settings.log.max_bytes
    _BACKUP_COUNT = settings.log.backup_count
except Exception:
    _LOG_LEVEL = os.getenv("RAG_LOG_LEVEL", "INFO")
    _LOG_DIR = Path(__file__).resolve().parent / "logs"
    _LOG_FILE = "rag.log"
    _MAX_BYTES = 10 * 1024 * 1024
    _BACKUP_COUNT = 5

# 确保日志目录存在
_LOG_DIR.mkdir(parents=True, exist_ok=True)

# 日志格式：时间 - 级别 - 模块 - 消息
_LOG_FORMAT = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
_LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 已配置过的 logger 名称集合，避免重复添加 handler
_configured_loggers: set = set()


def get_logger(name: str) -> logging.Logger:
    """获取配置好的 logger

    Args:
        name: logger 名称，通常传 __name__

    Returns:
        配置好控制台 + 文件输出的 logger
    """
    logger = logging.getLogger(name)

    # 避免重复配置 handler
    if name in _configured_loggers:
        return logger

    logger.setLevel(_LOG_LEVEL)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATE_FORMAT)

    # 控制台 handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(_LOG_LEVEL)
    console_handler.setFormatter(formatter)

    # 文件 handler（滚动）
    file_handler = RotatingFileHandler(
        filename=str(_LOG_DIR / _LOG_FILE),
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(_LOG_LEVEL)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    # 防止日志向上层 logger 传递导致重复输出
    logger.propagate = False

    _configured_loggers.add(name)
    return logger


# 模块级 logger，供本模块内部使用
logger = get_logger(__name__)


# ============================================================
# 自定义异常体系
# ============================================================
class RAGError(Exception):
    """RAG 项目自定义异常基类"""

    def __init__(self, message: str = "", cause: Optional[Exception] = None):
        super().__init__(message)
        self.message = message
        self.cause = cause

    def __str__(self) -> str:
        if self.cause:
            return f"{self.message} (cause: {self.cause})"
        return self.message


class ParseError(RAGError):
    """文件解析异常"""


class ChunkError(RAGError):
    """分块异常"""


class EmbedError(RAGError):
    """向量化异常"""


class StorageError(RAGError):
    """存储异常"""


class RetrieveError(RAGError):
    """检索异常"""


class GenerateError(RAGError):
    """生成异常"""


def handle_exceptions(
    default_error_cls: Type[RAGError] = RAGError,
    logger_name: Optional[str] = None,
    reraise: bool = True,
):
    """通用异常装饰器：捕获自定义异常并记录日志后重新抛出

    Args:
        default_error_cls: 非 RAGError 异常将被包装为该类型
        logger_name: 使用的 logger 名称，默认使用被装饰函数所在模块
        reraise: 是否重新抛出异常；为 False 时返回 None

    Returns:
        装饰器函数
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            # 延迟获取 logger，确保日志系统已初始化
            log = get_logger(logger_name or func.__module__)
            try:
                return func(*args, **kwargs)
            except RAGError as e:
                log.error(
                    "在 %s 中发生自定义异常: %s", func.__qualname__, e,
                    exc_info=True,
                )
                if reraise:
                    raise
                return None
            except Exception as e:
                log.error(
                    "在 %s 中发生未预期异常: %s", func.__qualname__, e,
                    exc_info=True,
                )
                wrapped = default_error_cls(str(e), cause=e)
                if reraise:
                    raise wrapped from e
                return None

        return wrapper

    return decorator
