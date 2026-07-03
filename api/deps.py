"""依赖注入模块

提供获取 Indexer、QueryRewriter、RetrievalPipeline、LLMGenerator 的依赖函数，
便于测试时通过 app.dependency_overrides 进行 mock 替换。

同时提供 FileRegistry：用于跟踪已入库文件的元数据（file_id、文件名、
分块数量、上传时间、存储路径），支持内存 + JSON 持久化。
"""
import json
import os
import threading
from datetime import datetime
from typing import Dict, List, Optional

from utils import get_logger

logger = get_logger(__name__)


# ============================================================
# 文件元数据注册表
# ============================================================
class FileMeta:
    """文件元数据（轻量级，不使用 Pydantic 以避免循环依赖）"""

    __slots__ = ("file_id", "filename", "chunk_count", "upload_time", "file_path")

    def __init__(
        self,
        file_id: str,
        filename: str,
        chunk_count: int,
        upload_time: str,
        file_path: str,
    ) -> None:
        self.file_id = file_id
        self.filename = filename
        self.chunk_count = chunk_count
        self.upload_time = upload_time
        self.file_path = file_path

    def to_dict(self) -> dict:
        return {
            "file_id": self.file_id,
            "filename": self.filename,
            "chunk_count": self.chunk_count,
            "upload_time": self.upload_time,
            "file_path": self.file_path,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FileMeta":
        return cls(
            file_id=d["file_id"],
            filename=d["filename"],
            chunk_count=d["chunk_count"],
            upload_time=d["upload_time"],
            file_path=d.get("file_path", ""),
        )


class FileRegistry:
    """文件元数据注册表

    维护已入库文件的元数据，支持内存操作与 JSON 持久化。
    线程安全（使用锁保护并发写入）。

    Args:
        persist_path: JSON 持久化文件路径；为 None 时仅内存存储
    """

    def __init__(self, persist_path: Optional[str] = None) -> None:
        self._persist_path = persist_path
        self._lock = threading.Lock()
        self._files: Dict[str, FileMeta] = {}
        self._load()

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------
    def _load(self) -> None:
        """从 JSON 文件加载已持久化的元数据"""
        if not self._persist_path or not os.path.exists(self._persist_path):
            return
        try:
            with open(self._persist_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data:
                meta = FileMeta.from_dict(item)
                self._files[meta.file_id] = meta
            logger.info("FileRegistry 加载 %d 条记录", len(self._files))
        except Exception as e:
            logger.warning("FileRegistry 加载失败，使用空注册表: %s", e)

    def _save(self) -> None:
        """将元数据持久化到 JSON 文件"""
        if not self._persist_path:
            return
        try:
            data = [m.to_dict() for m in self._files.values()]
            with open(self._persist_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("FileRegistry 持久化失败: %s", e)

    # ------------------------------------------------------------------
    # 增删查
    # ------------------------------------------------------------------
    def add(self, meta: FileMeta) -> None:
        """添加/更新文件元数据"""
        with self._lock:
            self._files[meta.file_id] = meta
            self._save()

    def get(self, file_id: str) -> Optional[FileMeta]:
        """获取文件元数据"""
        return self._files.get(file_id)

    def list_all(self) -> List[FileMeta]:
        """列出所有文件元数据（按上传时间倒序）"""
        items = list(self._files.values())
        items.sort(key=lambda m: m.upload_time, reverse=True)
        return items

    def remove(self, file_id: str) -> Optional[FileMeta]:
        """删除文件元数据，返回被删除的元数据（不存在则返回 None）"""
        with self._lock:
            meta = self._files.pop(file_id, None)
            if meta is not None:
                self._save()
            return meta

    def clear(self) -> None:
        """清空所有元数据"""
        with self._lock:
            self._files.clear()
            self._save()


# ============================================================
# 模块级单例（懒加载）
# ============================================================
_file_registry: Optional[FileRegistry] = None
_indexer = None
_query_rewriter = None
_retrieval_pipeline = None
_generator = None


# ============================================================
# 依赖提供函数
# ============================================================
def get_file_registry() -> FileRegistry:
    """获取 FileRegistry 单例

    持久化路径取自 config.settings.data_dir / file_registry.json
    """
    global _file_registry
    if _file_registry is None:
        try:
            from config import settings
            persist_path = str(settings.data_dir / "file_registry.json")
        except Exception:
            persist_path = None
        _file_registry = FileRegistry(persist_path=persist_path)
    return _file_registry


def get_indexer():
    """获取 Indexer 单例

    构造 Indexer 需组合 TextEmbedder、ImageEmbedder、VectorStore、KeywordStore。
    各依赖均为懒加载，此处仅创建实例不触发模型加载。
    """
    global _indexer
    if _indexer is None:
        from storage import Indexer, get_vector_store, get_keyword_store
        from embedder import TextEmbedder, ImageEmbedder
        _indexer = Indexer(
            text_embedder=TextEmbedder(),
            image_embedder=ImageEmbedder(),
            vector_store=get_vector_store(),
            keyword_store=get_keyword_store(),
        )
    return _indexer


def get_query_rewriter():
    """获取 QueryRewriter 单例"""
    global _query_rewriter
    if _query_rewriter is None:
        from query import get_query_rewriter as _factory
        _query_rewriter = _factory()
    return _query_rewriter


def get_retrieval_pipeline():
    """获取 RetrievalPipeline 单例"""
    global _retrieval_pipeline
    if _retrieval_pipeline is None:
        from retriever import get_retrieval_pipeline as _factory
        _retrieval_pipeline = _factory()
    return _retrieval_pipeline


def get_generator():
    """获取 LLMGenerator 单例"""
    global _generator
    if _generator is None:
        from generator import get_generator as _factory
        _generator = _factory()
    return _generator


def reset_dependencies() -> None:
    """重置所有单例依赖（主要用于测试）"""
    global _file_registry, _indexer, _query_rewriter, _retrieval_pipeline, _generator
    _file_registry = None
    _indexer = None
    _query_rewriter = None
    _retrieval_pipeline = None
    _generator = None
