"""向量库适配层

定义统一的向量库接口 BaseVectorStore，并提供两种实现：
  - ChromaVectorStore：基于 chromadb 的本地持久化向量库（默认）
  - MilvusVectorStore：基于 pymilvus 的向量库（依赖缺失时抛 StorageError）

通过工厂函数 get_vector_store() 根据 config 返回对应实现。
两个 collection：
  - text：存文本向量 + 元数据
  - image：存图片向量 + 元数据（与文本 chunk 通过 chunk_id 外键关联）
"""
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from utils import get_logger, StorageError
from chunker.models import Chunk

logger = get_logger(__name__)

# 两个 collection 名称
TEXT_COLLECTION = "text"
IMAGE_COLLECTION = "image"


class BaseVectorStore(ABC):
    """向量库抽象基类

    定义统一的向量库操作接口，子类需实现：
      - add: 写入 chunks（自动分流到 text / image collection）
      - search: 在指定 collection 中检索 top_k 相似向量
      - delete_by_file: 按 file_id 删除该文件的所有向量
      - clear: 清空所有 collection
    """

    @abstractmethod
    def add(self, chunks: List[Chunk]) -> None:
        """将 chunks 写入向量库

        含文本向量的 chunk 写入 text collection，
        含图片向量的 chunk 同时写入 image collection。

        Args:
            chunks: 已向量化的 Chunk 列表

        Raises:
            StorageError: 写入失败
        """
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        collection: str = TEXT_COLLECTION,
    ) -> List[Dict[str, Any]]:
        """在指定 collection 中检索 top_k 相似向量

        Args:
            query_vector: 查询向量
            top_k: 返回数量
            collection: "text" 或 "image"

        Returns:
            字典列表，每项含 chunk_id、file_id、source、page_num、image_index、score、text
        """
        raise NotImplementedError

    @abstractmethod
    def delete_by_file(self, file_id: str) -> None:
        """按 file_id 删除该文件的所有向量（text + image collection）"""
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        """清空所有 collection 数据"""
        raise NotImplementedError


# ============================================================
# ChromaVectorStore
# ============================================================
class ChromaVectorStore(BaseVectorStore):
    """基于 chromadb 的本地持久化向量库

    Args:
        persist_dir: 持久化目录（默认取自 config.settings.vector_db.chroma_persist_dir）
    """

    def __init__(self, persist_dir: Optional[str] = None) -> None:
        try:
            from config import settings
            self._persist_dir = persist_dir or settings.vector_db.chroma_persist_dir
        except Exception:
            self._persist_dir = persist_dir or os.path.join("data", "chroma_db")

        os.makedirs(self._persist_dir, exist_ok=True)
        self._client = None
        self._text_collection = None
        self._image_collection = None
        self._client_initialized = False

    # ------------------------------------------------------------------
    # 客户端懒加载
    # ------------------------------------------------------------------
    def _ensure_client(self):
        """懒加载 chromadb 客户端与两个 collection

        Raises:
            StorageError: chromadb 未安装或初始化失败
        """
        if self._client_initialized:
            if self._client is None:
                raise StorageError(
                    "chromadb 未安装或初始化失败，"
                    "请执行 `pip install chromadb` 后重试"
                )
            return self._client

        self._client_initialized = True
        try:
            import chromadb  # type: ignore
        except ImportError as e:
            logger.error("chromadb 未安装: %s", e)
            raise StorageError(
                "chromadb 未安装，请执行 `pip install chromadb` 后重试",
                cause=e,
            ) from e

        try:
            logger.info("初始化 chromadb 客户端: %s", self._persist_dir)
            self._client = chromadb.PersistentClient(path=self._persist_dir)
            # text collection：存文本向量与元数据
            self._text_collection = self._client.get_or_create_collection(
                name=TEXT_COLLECTION,
                metadata={"description": "文本向量集合"},
            )
            # image collection：存图片向量与元数据
            self._image_collection = self._client.get_or_create_collection(
                name=IMAGE_COLLECTION,
                metadata={"description": "图片向量集合"},
            )
            logger.info("chromadb 初始化完成")
        except Exception as e:
            logger.error("chromadb 初始化失败: %s", e)
            self._client = None
            raise StorageError(
                f"chromadb 初始化失败: {e}",
                cause=e,
            ) from e

        return self._client

    # ------------------------------------------------------------------
    # 元数据构造
    # ------------------------------------------------------------------
    @staticmethod
    def _build_metadata(chunk: Chunk) -> Dict[str, Any]:
        """从 chunk 构造向量库元数据

        chromadb 元数据值必须是 str/int/float/bool/None，
        故 image_index 为 None 时省略。
        """
        meta: Dict[str, Any] = {
            "chunk_id": chunk.chunk_id,
            "file_id": chunk.file_id,
            "source": chunk.source,
            "page_num": chunk.page_num,
        }
        if chunk.image_index is not None:
            meta["image_index"] = chunk.image_index
        return meta

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    def add(self, chunks: List[Chunk]) -> None:
        """写入 chunks：文本向量入 text collection，图片向量入 image collection"""
        if not chunks:
            return
        self._ensure_client()

        text_ids, text_vecs, text_metas, text_docs = [], [], [], []
        image_ids, image_vecs, image_metas = [], [], []

        for c in chunks:
            if c.text_vector:
                text_ids.append(c.chunk_id)
                text_vecs.append(c.text_vector)
                text_metas.append(self._build_metadata(c))
                text_docs.append(c.text)
            if c.image_vector and c.has_image:
                # 图片向量 id 使用 chunk_id + "_img" 后缀，避免与文本 id 冲突
                image_ids.append(f"{c.chunk_id}_img")
                image_vecs.append(c.image_vector)
                image_metas.append(self._build_metadata(c))

        try:
            if text_ids:
                self._text_collection.add(
                    ids=text_ids,
                    embeddings=text_vecs,
                    metadatas=text_metas,
                    documents=text_docs,
                )
                logger.info("text collection 写入 %d 条", len(text_ids))
            if image_ids:
                self._image_collection.add(
                    ids=image_ids,
                    embeddings=image_vecs,
                    metadatas=image_metas,
                    documents=None,
                )
                logger.info("image collection 写入 %d 条", len(image_ids))
        except Exception as e:
            logger.error("chromadb 写入失败: %s", e)
            raise StorageError(f"chromadb 写入失败: {e}", cause=e) from e

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        collection: str = TEXT_COLLECTION,
    ) -> List[Dict[str, Any]]:
        """在指定 collection 中检索 top_k 相似向量"""
        self._ensure_client()
        target = self._text_collection if collection == TEXT_COLLECTION else self._image_collection
        if target is None:
            raise StorageError(f"未知 collection: {collection}")

        try:
            res = target.query(
                query_embeddings=[query_vector],
                n_results=top_k,
            )
        except Exception as e:
            logger.error("chromadb 检索失败: %s", e)
            raise StorageError(f"chromadb 检索失败: {e}", cause=e) from e

        # chromadb 返回结构：{ids: [[...]], distances: [[...]], metadatas: [[...]], documents: [[...]]}
        results: List[Dict[str, Any]] = []
        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        for i, _id in enumerate(ids):
            meta = metas[i] if i < len(metas) else {}
            results.append({
                "chunk_id": meta.get("chunk_id", _id),
                "file_id": meta.get("file_id"),
                "source": meta.get("source"),
                "page_num": meta.get("page_num"),
                "image_index": meta.get("image_index"),
                "text": docs[i] if i < len(docs) else "",
                # chromadb 返回 distance（越小越相似），转换为 score（越大越相似）
                "score": 1.0 - (distances[i] if i < len(distances) else 0.0),
            })
        return results

    # ------------------------------------------------------------------
    # 删除
    # ------------------------------------------------------------------
    def delete_by_file(self, file_id: str) -> None:
        """按 file_id 删除 text + image collection 中该文件的所有向量"""
        if not file_id:
            return
        self._ensure_client()
        try:
            self._text_collection.delete(where={"file_id": file_id})
            self._image_collection.delete(where={"file_id": file_id})
            logger.info("已删除 file_id=%s 的所有向量", file_id)
        except Exception as e:
            logger.error("chromadb 删除失败: %s", e)
            raise StorageError(f"chromadb 删除失败: {e}", cause=e) from e

    def clear(self) -> None:
        """清空 text + image collection"""
        self._ensure_client()
        try:
            self._client.delete_collection(name=TEXT_COLLECTION)
            self._client.delete_collection(name=IMAGE_COLLECTION)
        except Exception:
            # collection 不存在时忽略
            pass
        # 重新创建空 collection
        self._text_collection = self._client.get_or_create_collection(
            name=TEXT_COLLECTION,
            metadata={"description": "文本向量集合"},
        )
        self._image_collection = self._client.get_or_create_collection(
            name=IMAGE_COLLECTION,
            metadata={"description": "图片向量集合"},
        )
        logger.info("已清空 text + image collection")


# ============================================================
# MilvusVectorStore
# ============================================================
class MilvusVectorStore(BaseVectorStore):
    """基于 pymilvus 的向量库

    依赖缺失时抛 StorageError。

    Args:
        host: milvus 服务地址
        port: milvus 服务端口
        collection_name: collection 基础名（实际 collection 为该名 + "_text"/"_image"）
    """

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        try:
            from config import settings
            self._host = host or settings.vector_db.milvus_host
            self._port = port or settings.vector_db.milvus_port
            self._collection_name = collection_name or settings.vector_db.milvus_collection_name
        except Exception:
            self._host = host or "localhost"
            self._port = port or 19530
            self._collection_name = collection_name or "multimodal_rag"

        self._client = None
        self._client_initialized = False

    # ------------------------------------------------------------------
    # 客户端懒加载
    # ------------------------------------------------------------------
    def _ensure_client(self):
        """懒加载 pymilvus 客户端

        Raises:
            StorageError: pymilvus 未安装或连接失败
        """
        if self._client_initialized:
            if self._client is None:
                raise StorageError(
                    "pymilvus 未安装或连接失败，"
                    "请执行 `pip install pymilvus` 后重试"
                )
            return self._client

        self._client_initialized = True
        try:
            from pymilvus import MilvusClient  # type: ignore
        except ImportError as e:
            logger.error("pymilvus 未安装: %s", e)
            raise StorageError(
                "pymilvus 未安装，请执行 `pip install pymilvus` 后重试",
                cause=e,
            ) from e

        try:
            logger.info("连接 milvus: %s:%s", self._host, self._port)
            self._client = MilvusClient(uri=f"http://{self._host}:{self._port}")
            self._ensure_collections()
            logger.info("milvus 连接成功")
        except Exception as e:
            logger.error("milvus 连接失败: %s", e)
            self._client = None
            raise StorageError(
                f"milvus 连接失败: {e}",
                cause=e,
            ) from e

        return self._client

    def _text_collection_name(self) -> str:
        return f"{self._collection_name}_text"

    def _image_collection_name(self) -> str:
        return f"{self._collection_name}_image"

    def _ensure_collections(self) -> None:
        """确保两个 collection 存在（不存在则创建）"""
        from pymilvus import MilvusClient, DataType  # type: ignore
        client: MilvusClient = self._client

        for name, dim in (
            (self._text_collection_name(), 1024),
            (self._image_collection_name(), 768),
        ):
            if not client.has_collection(name):
                schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
                schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=128)
                schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)
                schema.add_field("chunk_id", DataType.VARCHAR, max_length=128)
                schema.add_field("file_id", DataType.VARCHAR, max_length=512)
                schema.add_field("source", DataType.VARCHAR, max_length=1024)
                schema.add_field("page_num", DataType.INT64)
                schema.add_field("image_index", DataType.INT64)
                schema.add_field("text", DataType.VARCHAR, max_length=65535)
                client.create_collection(
                    collection_name=name,
                    schema=schema,
                )
                # 创建 IVF 索引
                index_params = client.prepare_index_params()
                index_params.add_index(
                    field_name="vector",
                    index_type="AUTOINDEX",
                    metric_type="COSINE",
                )
                client.create_index(
                    collection_name=name,
                    index_params=index_params,
                )
                logger.info("milvus 创建 collection: %s", name)

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    def add(self, chunks: List[Chunk]) -> None:
        """写入 chunks：文本向量入 text collection，图片向量入 image collection"""
        if not chunks:
            return
        self._ensure_client()

        text_rows, image_rows = [], []
        for c in chunks:
            if c.text_vector:
                text_rows.append({
                    "id": c.chunk_id,
                    "vector": c.text_vector,
                    "chunk_id": c.chunk_id,
                    "file_id": c.file_id,
                    "source": c.source,
                    "page_num": c.page_num,
                    "image_index": c.image_index if c.image_index is not None else -1,
                    "text": c.text,
                })
            if c.image_vector and c.has_image:
                image_rows.append({
                    "id": f"{c.chunk_id}_img",
                    "vector": c.image_vector,
                    "chunk_id": c.chunk_id,
                    "file_id": c.file_id,
                    "source": c.source,
                    "page_num": c.page_num,
                    "image_index": c.image_index if c.image_index is not None else -1,
                    "text": c.text,
                })

        try:
            if text_rows:
                self._client.insert(
                    collection_name=self._text_collection_name(),
                    data=text_rows,
                )
                logger.info("milvus text collection 写入 %d 条", len(text_rows))
            if image_rows:
                self._client.insert(
                    collection_name=self._image_collection_name(),
                    data=image_rows,
                )
                logger.info("milvus image collection 写入 %d 条", len(image_rows))
        except Exception as e:
            logger.error("milvus 写入失败: %s", e)
            raise StorageError(f"milvus 写入失败: {e}", cause=e) from e

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        collection: str = TEXT_COLLECTION,
    ) -> List[Dict[str, Any]]:
        """在指定 collection 中检索 top_k 相似向量"""
        self._ensure_client()
        name = (
            self._text_collection_name()
            if collection == TEXT_COLLECTION
            else self._image_collection_name()
        )
        try:
            res = self._client.search(
                collection_name=name,
                data=[query_vector],
                limit=top_k,
                output_fields=["chunk_id", "file_id", "source", "page_num", "image_index", "text"],
            )
        except Exception as e:
            logger.error("milvus 检索失败: %s", e)
            raise StorageError(f"milvus 检索失败: {e}", cause=e) from e

        # milvus 返回结构：[[{id, distance, entity: {...}}]]
        results: List[Dict[str, Any]] = []
        hits = res[0] if res else []
        for hit in hits:
            entity = hit.get("entity", {}) if isinstance(hit, dict) else {}
            distance = hit.get("distance", 0.0) if isinstance(hit, dict) else 0.0
            results.append({
                "chunk_id": entity.get("chunk_id"),
                "file_id": entity.get("file_id"),
                "source": entity.get("source"),
                "page_num": entity.get("page_num"),
                "image_index": entity.get("image_index"),
                "text": entity.get("text", ""),
                # milvus COSINE 距离越大越相似
                "score": distance,
            })
        return results

    # ------------------------------------------------------------------
    # 删除
    # ------------------------------------------------------------------
    def delete_by_file(self, file_id: str) -> None:
        """按 file_id 删除 text + image collection 中该文件的所有向量"""
        if not file_id:
            return
        self._ensure_client()
        try:
            self._client.delete(
                collection_name=self._text_collection_name(),
                filter=f'file_id == "{file_id}"',
            )
            self._client.delete(
                collection_name=self._image_collection_name(),
                filter=f'file_id == "{file_id}"',
            )
            logger.info("milvus 已删除 file_id=%s 的所有向量", file_id)
        except Exception as e:
            logger.error("milvus 删除失败: %s", e)
            raise StorageError(f"milvus 删除失败: {e}", cause=e) from e

    def clear(self) -> None:
        """清空 text + image collection"""
        self._ensure_client()
        try:
            for name in (self._text_collection_name(), self._image_collection_name()):
                if self._client.has_collection(name):
                    self._client.drop_collection(name)
            self._ensure_collections()
            logger.info("milvus 已清空 text + image collection")
        except Exception as e:
            logger.error("milvus 清空失败: %s", e)
            raise StorageError(f"milvus 清空失败: {e}", cause=e) from e


# ============================================================
# 工厂函数
# ============================================================
def get_vector_store() -> BaseVectorStore:
    """根据 config 返回对应的向量库实现

    Returns:
        BaseVectorStore 实例（chroma 或 milvus）

    Raises:
        StorageError: 未知类型或实现不可用
    """
    try:
        from config import settings
        store_type = settings.vector_db.type.lower()
    except Exception:
        store_type = "chroma"

    if store_type == "chroma":
        return ChromaVectorStore()
    if store_type == "milvus":
        return MilvusVectorStore()
    raise StorageError(
        f"未知向量库类型: {store_type}，可选: chroma / milvus"
    )
