"""关键词库适配层

定义统一的关键词库接口 BaseKeywordStore，并提供两种实现：
  - WhooshKeywordStore：基于 whoosh 的本地 BM25 检索（默认）
  - ElasticsearchKeywordStore：基于 elasticsearch 的检索（依赖缺失时抛 StorageError）

通过工厂函数 get_keyword_store() 根据 config 返回对应实现。
存储 chunk 文本与元数据（chunk_id、file_id、source、page_num）。
"""
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from utils import get_logger, StorageError
from chunker.models import Chunk

logger = get_logger(__name__)


class BaseKeywordStore(ABC):
    """关键词库抽象基类

    定义统一的关键词库操作接口，子类需实现：
      - add: 写入 chunks 文本与元数据
      - search: BM25 检索 top_k 相关文本
      - delete_by_file: 按 file_id 删除该文件的所有记录
      - clear: 清空索引
    """

    @abstractmethod
    def add(self, chunks: List[Chunk]) -> None:
        """写入 chunks 的文本与元数据

        Args:
            chunks: Chunk 列表

        Raises:
            StorageError: 写入失败
        """
        raise NotImplementedError

    @abstractmethod
    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """BM25 检索 top_k 相关文本

        Args:
            query: 查询字符串
            top_k: 返回数量

        Returns:
            字典列表，每项含 chunk_id、file_id、source、page_num、text、score
        """
        raise NotImplementedError

    @abstractmethod
    def delete_by_file(self, file_id: str) -> None:
        """按 file_id 删除该文件的所有记录"""
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        """清空索引"""
        raise NotImplementedError


# ============================================================
# WhooshKeywordStore
# ============================================================
class WhooshKeywordStore(BaseKeywordStore):
    """基于 whoosh 的本地 BM25 关键词库

    Args:
        index_dir: 索引持久化目录（默认取自 config.settings.keyword_db.whoosh_index_dir）
    """

    def __init__(self, index_dir: Optional[str] = None) -> None:
        try:
            from config import settings
            self._index_dir = index_dir or settings.keyword_db.whoosh_index_dir
        except Exception:
            self._index_dir = index_dir or os.path.join("data", "whoosh_index")

        os.makedirs(self._index_dir, exist_ok=True)
        self._index = None
        self._index_initialized = False

    # ------------------------------------------------------------------
    # Schema 与索引懒加载
    # ------------------------------------------------------------------
    @staticmethod
    def _build_schema():
        """构造 whoosh 索引 schema

        使用 TEXT 类型 + StemmingAnalyzer + stored=True 存储原文，
        ID 字段用于唯一标识，便于按 file_id 删除。
        """
        from whoosh.fields import Schema, TEXT, ID, STORED  # type: ignore
        from whoosh.analysis import StemmingAnalyzer  # type: ignore

        # 中文使用简单空格分词（whoosh 默认无中文分词器），
        # 实际使用时可在写入前用 jieba 预分词；这里保留通用实现
        return Schema(
            chunk_id=ID(stored=True, unique=True),
            text=TEXT(stored=True, analyzer=StemmingAnalyzer()),
            file_id=ID(stored=True),
            source=TEXT(stored=True),
            page_num=STORED(),
        )

    def _ensure_index(self):
        """懒加载 whoosh 索引

        Raises:
            StorageError: whoosh 未安装或索引初始化失败
        """
        if self._index_initialized:
            if self._index is None:
                raise StorageError(
                    "whoosh 未安装或索引初始化失败，"
                    "请执行 `pip install whoosh` 后重试"
                )
            return self._index

        self._index_initialized = True
        try:
            from whoosh.index import create_in, open_dir, exists_in  # type: ignore
        except ImportError as e:
            logger.error("whoosh 未安装: %s", e)
            raise StorageError(
                "whoosh 未安装，请执行 `pip install whoosh` 后重试",
                cause=e,
            ) from e

        try:
            if exists_in(self._index_dir):
                self._index = open_dir(self._index_dir)
            else:
                self._index = create_in(self._index_dir, self._build_schema())
            logger.info("whoosh 索引已就绪: %s", self._index_dir)
        except Exception as e:
            logger.error("whoosh 索引初始化失败: %s", e)
            self._index = None
            raise StorageError(
                f"whoosh 索引初始化失败: {e}",
                cause=e,
            ) from e

        return self._index

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    def add(self, chunks: List[Chunk]) -> None:
        """写入 chunks 的文本与元数据"""
        if not chunks:
            return
        self._ensure_index()

        try:
            from whoosh.writing import AsyncWriter  # type: ignore
        except ImportError as e:
            raise StorageError(f"whoosh 写入器加载失败: {e}", cause=e) from e

        try:
            writer = AsyncWriter(self._index)
            for c in chunks:
                if not c.text:
                    continue
                writer.update_document(
                    chunk_id=c.chunk_id,
                    text=c.text,
                    file_id=c.file_id,
                    source=c.source,
                    page_num=c.page_num,
                )
            writer.commit()
            logger.info("whoosh 写入 %d 条文档", len(chunks))
        except Exception as e:
            logger.error("whoosh 写入失败: %s", e)
            try:
                writer.cancel()
            except Exception:
                pass
            raise StorageError(f"whoosh 写入失败: {e}", cause=e) from e

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """BM25 检索 top_k 相关文本"""
        if not query or not query.strip():
            return []
        self._ensure_index()

        try:
            from whoosh.qparser import QueryParser  # type: ignore
        except ImportError as e:
            raise StorageError(f"whoosh 查询解析器加载失败: {e}", cause=e) from e

        results: List[Dict[str, Any]] = []
        try:
            with self._index.searcher() as searcher:
                qp = QueryParser("text", self._index.schema)
                q = qp.parse(query)
                hits = searcher.search(q, limit=top_k)
                # whoosh 默认使用 BM25F 评分
                for hit in hits:
                    results.append({
                        "chunk_id": hit.get("chunk_id"),
                        "file_id": hit.get("file_id"),
                        "source": hit.get("source"),
                        "page_num": hit.get("page_num"),
                        "text": hit.get("text", ""),
                        "score": hit.score,
                    })
        except Exception as e:
            logger.error("whoosh 检索失败: %s", e)
            raise StorageError(f"whoosh 检索失败: {e}", cause=e) from e

        return results

    # ------------------------------------------------------------------
    # 删除
    # ------------------------------------------------------------------
    def delete_by_file(self, file_id: str) -> None:
        """按 file_id 删除该文件的所有记录"""
        if not file_id:
            return
        self._ensure_index()

        try:
            from whoosh.query import Term  # type: ignore
        except ImportError as e:
            raise StorageError(f"whoosh 查询构造失败: {e}", cause=e) from e

        try:
            writer = self._index.writer()
            writer.delete_by_query(Term("file_id", file_id))
            writer.commit()
            logger.info("whoosh 已删除 file_id=%s 的所有记录", file_id)
        except Exception as e:
            logger.error("whoosh 删除失败: %s", e)
            try:
                writer.cancel()
            except Exception:
                pass
            raise StorageError(f"whoosh 删除失败: {e}", cause=e) from e

    def clear(self) -> None:
        """清空索引：删除并重建空索引"""
        self._ensure_index()
        try:
            from whoosh.index import create_in  # type: ignore
            # 删除目录下所有索引文件后重建
            for fname in os.listdir(self._index_dir):
                fpath = os.path.join(self._index_dir, fname)
                if os.path.isfile(fpath):
                    os.remove(fpath)
            self._index = create_in(self._index_dir, self._build_schema())
            logger.info("whoosh 索引已清空")
        except Exception as e:
            logger.error("whoosh 清空失败: %s", e)
            raise StorageError(f"whoosh 清空失败: {e}", cause=e) from e


# ============================================================
# ElasticsearchKeywordStore
# ============================================================
class ElasticsearchKeywordStore(BaseKeywordStore):
    """基于 elasticsearch 的关键词库

    依赖缺失时抛 StorageError。

    Args:
        host: es 服务地址
        port: es 服务端口
        index_name: 索引名
    """

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        index_name: Optional[str] = None,
    ) -> None:
        try:
            from config import settings
            self._host = host or settings.keyword_db.es_host
            self._port = port or settings.keyword_db.es_port
            self._index_name = index_name or settings.keyword_db.es_index_name
        except Exception:
            self._host = host or "localhost"
            self._port = port or 9200
            self._index_name = index_name or "multimodal_rag"

        self._client = None
        self._client_initialized = False

    # ------------------------------------------------------------------
    # 客户端懒加载
    # ------------------------------------------------------------------
    def _ensure_client(self):
        """懒加载 elasticsearch 客户端

        Raises:
            StorageError: elasticsearch 未安装或连接失败
        """
        if self._client_initialized:
            if self._client is None:
                raise StorageError(
                    "elasticsearch 未安装或连接失败，"
                    "请执行 `pip install elasticsearch` 后重试"
                )
            return self._client

        self._client_initialized = True
        try:
            from elasticsearch import Elasticsearch  # type: ignore
        except ImportError as e:
            logger.error("elasticsearch 未安装: %s", e)
            raise StorageError(
                "elasticsearch 未安装，请执行 "
                "`pip install elasticsearch` 后重试",
                cause=e,
            ) from e

        try:
            logger.info("连接 elasticsearch: %s:%s", self._host, self._port)
            self._client = Elasticsearch(f"http://{self._host}:{self._port}")
            self._ensure_index()
            logger.info("elasticsearch 连接成功")
        except Exception as e:
            logger.error("elasticsearch 连接失败: %s", e)
            self._client = None
            raise StorageError(
                f"elasticsearch 连接失败: {e}",
                cause=e,
            ) from e

        return self._client

    def _ensure_index(self) -> None:
        """确保索引存在（不存在则创建）"""
        if not self._client.indices.exists(index=self._index_name):
            self._client.indices.create(
                index=self._index_name,
                body={
                    "mappings": {
                        "properties": {
                            "chunk_id": {"type": "keyword"},
                            "text": {"type": "text"},
                            "file_id": {"type": "keyword"},
                            "source": {"type": "keyword"},
                            "page_num": {"type": "integer"},
                        }
                    }
                },
            )
            logger.info("elasticsearch 创建索引: %s", self._index_name)

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    def add(self, chunks: List[Chunk]) -> None:
        """写入 chunks 的文本与元数据"""
        if not chunks:
            return
        self._ensure_client()

        try:
            from elasticsearch.helpers import bulk  # type: ignore
        except ImportError as e:
            raise StorageError(f"elasticsearch helpers 加载失败: {e}", cause=e) from e

        actions = []
        for c in chunks:
            if not c.text:
                continue
            actions.append({
                "_index": self._index_name,
                "_id": c.chunk_id,
                "_source": {
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "file_id": c.file_id,
                    "source": c.source,
                    "page_num": c.page_num,
                },
            })

        try:
            success, _ = bulk(self._client, actions)
            logger.info("elasticsearch 写入 %d 条文档", success)
        except Exception as e:
            logger.error("elasticsearch 写入失败: %s", e)
            raise StorageError(f"elasticsearch 写入失败: {e}", cause=e) from e

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """BM25 检索 top_k 相关文本"""
        if not query or not query.strip():
            return []
        self._ensure_client()

        try:
            res = self._client.search(
                index=self._index_name,
                body={
                    "query": {"match": {"text": query}},
                    "size": top_k,
                },
            )
        except Exception as e:
            logger.error("elasticsearch 检索失败: %s", e)
            raise StorageError(f"elasticsearch 检索失败: {e}", cause=e) from e

        results: List[Dict[str, Any]] = []
        for hit in res.get("hits", {}).get("hits", []):
            src = hit.get("_source", {})
            results.append({
                "chunk_id": src.get("chunk_id"),
                "file_id": src.get("file_id"),
                "source": src.get("source"),
                "page_num": src.get("page_num"),
                "text": src.get("text", ""),
                "score": hit.get("_score", 0.0),
            })
        return results

    # ------------------------------------------------------------------
    # 删除
    # ------------------------------------------------------------------
    def delete_by_file(self, file_id: str) -> None:
        """按 file_id 删除该文件的所有记录"""
        if not file_id:
            return
        self._ensure_client()
        try:
            self._client.delete_by_query(
                index=self._index_name,
                body={"query": {"term": {"file_id": file_id}}},
            )
            logger.info("elasticsearch 已删除 file_id=%s 的所有记录", file_id)
        except Exception as e:
            logger.error("elasticsearch 删除失败: %s", e)
            raise StorageError(f"elasticsearch 删除失败: {e}", cause=e) from e

    def clear(self) -> None:
        """清空索引：删除并重建"""
        self._ensure_client()
        try:
            if self._client.indices.exists(index=self._index_name):
                self._client.indices.delete(index=self._index_name)
            self._ensure_index()
            logger.info("elasticsearch 索引已清空")
        except Exception as e:
            logger.error("elasticsearch 清空失败: %s", e)
            raise StorageError(f"elasticsearch 清空失败: {e}", cause=e) from e


# ============================================================
# 工厂函数
# ============================================================
def get_keyword_store() -> BaseKeywordStore:
    """根据 config 返回对应的关键词库实现

    Returns:
        BaseKeywordStore 实例（whoosh 或 elasticsearch）

    Raises:
        StorageError: 未知类型或实现不可用
    """
    try:
        from config import settings
        store_type = settings.keyword_db.type.lower()
    except Exception:
        store_type = "whoosh"

    if store_type == "whoosh":
        return WhooshKeywordStore()
    if store_type == "elasticsearch":
        return ElasticsearchKeywordStore()
    raise StorageError(
        f"未知关键词库类型: {store_type}，可选: whoosh / elasticsearch"
    )
