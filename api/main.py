"""FastAPI 应用主模块

创建 FastAPI 应用并注册所有路由：
  - GET  /                     根路径/健康检查
  - GET  /health               健康检查
  - POST /api/files/upload     文件上传（解析→分块→向量化→入库）
  - GET  /api/files            列出已入库文件
  - GET  /api/files/{file_id}  获取文件详情
  - DELETE /api/files/{file_id} 删除文件
  - POST /api/qa/ask           文本问答
  - POST /api/qa/ask_with_image 图文问答

异常处理：将 RAGError 及其子类转为合适的 HTTP 状态码与错误信息。
"""
import asyncio
import json
import os
import uuid
from datetime import datetime
from typing import List

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from utils import (
    RAGError,
    ParseError,
    ChunkError,
    EmbedError,
    StorageError,
    RetrieveError,
    GenerateError,
    get_logger,
)
from api.schemas import (
    Citation,
    DeleteResponse,
    ErrorResponse,
    FileDetail,
    FileListResponse,
    HealthResponse,
    QARequest,
    QAResponse,
    RetrievedChunk,
    UploadResponse,
)
from api.deps import (
    FileMeta,
    FileRegistry,
    get_file_registry,
    get_generator,
    get_indexer,
    get_query_rewriter,
    get_retrieval_pipeline,
)

logger = get_logger(__name__)


# ============================================================
# RAGError 子类到 HTTP 状态码的映射
# ============================================================
_RAG_ERROR_STATUS = {
    ParseError: 400,        # 文件解析失败：客户端提供了无法解析的文件
    ChunkError: 500,        # 分块失败：内部处理异常
    EmbedError: 500,        # 向量化失败：内部处理异常
    StorageError: 500,      # 存储失败：内部异常（文件不存在由路由层显式返回 404）
    RetrieveError: 500,     # 检索失败：内部异常
    GenerateError: 500,     # 生成失败：内部异常
    RAGError: 500,          # 兜底
}


def _status_for_rag_error(exc: RAGError) -> int:
    """根据 RAGError 子类返回对应的 HTTP 状态码"""
    for cls, status in _RAG_ERROR_STATUS.items():
        if isinstance(exc, cls):
            return status
    return 500


# ============================================================
# 应用工厂
# ============================================================
def create_app() -> FastAPI:
    """创建并配置 FastAPI 应用实例

    使用工厂函数便于测试时创建独立的应用实例。
    """
    app = FastAPI(
        title="多模态 RAG 知识库 API",
        description="提供文件上传、知识库管理与多模态问答接口",
        version="1.0.0",
    )

    # ------------------------------------------------------------------
    # 异常处理器：将 RAGError 及子类转为 HTTP 响应
    # ------------------------------------------------------------------
    @app.exception_handler(RAGError)
    async def rag_error_handler(request, exc: RAGError):
        status = _status_for_rag_error(exc)
        logger.error("API 异常: %s (status=%d)", exc, status)
        return JSONResponse(
            status_code=status,
            content=ErrorResponse(
                detail=str(exc),
                error_type=exc.__class__.__name__,
            ).model_dump(),
        )

    # ------------------------------------------------------------------
    # 健康检查 / 根路径
    # ------------------------------------------------------------------
    @app.get("/", response_model=HealthResponse, tags=["系统"])
    async def root():
        """根路径，返回服务基本信息"""
        return HealthResponse(status="ok")

    @app.get("/health", response_model=HealthResponse, tags=["系统"])
    async def health():
        """健康检查接口"""
        return HealthResponse(status="ok")

    # ------------------------------------------------------------------
    # 文件上传接口
    # ------------------------------------------------------------------
    @app.post(
        "/api/files/upload",
        response_model=UploadResponse,
        tags=["文件管理"],
        summary="上传文件并触发解析→分块→向量化→入库流水线",
    )
    async def upload_file(
        file: UploadFile = File(..., description="待上传的文件（PDF/Word/图片）"),
        indexer=Depends(get_indexer),
        registry: FileRegistry = Depends(get_file_registry),
    ):
        # 生成 file_id 与存储路径
        file_id = uuid.uuid4().hex
        original_name = file.filename or "unnamed"
        # 存储文件名使用 file_id 前缀避免冲突，保留原始扩展名
        ext = os.path.splitext(original_name)[1]
        saved_name = f"{file_id}{ext}" if ext else file_id
        saved_path = _get_upload_dir() / saved_name

        # 保存上传文件到磁盘
        try:
            content = await file.read()
            with open(saved_path, "wb") as f:
                f.write(content)
        except Exception as e:
            logger.error("文件保存失败: %s", e)
            raise ParseError(f"文件保存失败: {e}", cause=e) from e
        finally:
            await file.close()

        logger.info("文件已保存: %s (file_id=%s)", saved_path, file_id)

        # 流水线：解析 → 分块 → 入库
        try:
            # 1. 解析
            from parser import parse_file
            doc_units = parse_file(str(saved_path))
            logger.info("解析完成：%d 个 DocUnit (file_id=%s)", len(doc_units), file_id)

            # 将 DocUnit 的 file_id 统一替换为生成的 file_id，便于溯源与管理
            for unit in doc_units:
                unit.file_id = file_id

            # 2. 分块（图文融合策略）
            from chunker import get_chunker
            chunker = get_chunker(strategy="fusion")
            chunks = chunker.chunk(doc_units)
            logger.info("分块完成：%d 个 Chunk (file_id=%s)", len(chunks), file_id)

            # 3. 入库（向量化 + 双库写入）
            indexer.index(chunks)
            logger.info("入库完成 (file_id=%s)", file_id)

        except RAGError:
            # 解析/分块/入库失败，清理已保存的文件
            _safe_remove(saved_path)
            raise
        except Exception as e:
            _safe_remove(saved_path)
            logger.error("上传流水线异常: %s", e)
            raise ParseError(f"上传处理失败: {e}", cause=e) from e

        # 记录文件元数据
        meta = FileMeta(
            file_id=file_id,
            filename=original_name,
            chunk_count=len(chunks),
            upload_time=datetime.now().isoformat(),
            file_path=str(saved_path),
        )
        registry.add(meta)

        return UploadResponse(
            file_id=file_id,
            filename=original_name,
            chunk_count=len(chunks),
            status="success",
        )

    # ------------------------------------------------------------------
    # 文件上传接口（SSE 流式进度）
    # ------------------------------------------------------------------
    @app.post(
        "/api/files/upload_stream",
        tags=["文件管理"],
        summary="上传文件（SSE 流式进度推送）",
    )
    async def upload_file_stream(
        file: UploadFile = File(..., description="待上传的文件（PDF/Word/图片）"),
        indexer=Depends(get_indexer),
        registry: FileRegistry = Depends(get_file_registry),
    ):
        """流式上传：通过 Server-Sent Events 实时推送各阶段进度。

        SSE 事件格式：``data: {"stage","progress","message",...}\\n\\n``
        阶段：saving(5-15) → parsing(20-35) → chunking(40-55) → indexing(60-95) → done(100) / error
        """

        def sse(payload: dict) -> str:
            """构造单条 SSE 事件文本"""
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        async def event_generator():
            file_id = uuid.uuid4().hex
            original_name = file.filename or "unnamed"
            ext = os.path.splitext(original_name)[1]
            saved_name = f"{file_id}{ext}" if ext else file_id
            saved_path = _get_upload_dir() / saved_name

            # ---------- 1. 保存文件 ----------
            yield sse({"stage": "saving", "progress": 5,
                       "message": "正在接收上传文件...", "filename": original_name})
            try:
                content = await file.read()
                with open(saved_path, "wb") as f:
                    f.write(content)
            except Exception as e:
                logger.error("文件保存失败: %s", e)
                yield sse({"stage": "error", "progress": 0,
                           "message": f"文件保存失败: {e}"})
                await file.close()
                return
            finally:
                await file.close()

            yield sse({"stage": "saving", "progress": 15,
                       "message": "文件已保存，准备解析"})
            logger.info("文件已保存: %s (file_id=%s)", saved_path, file_id)

            # ---------- 2. 解析 ----------
            yield sse({"stage": "parsing", "progress": 20,
                       "message": "正在解析文档内容..."})
            try:
                from parser import parse_file
                doc_units = await asyncio.to_thread(parse_file, str(saved_path))
                for unit in doc_units:
                    unit.file_id = file_id
                yield sse({"stage": "parsing", "progress": 35,
                           "message": f"解析完成，提取 {len(doc_units)} 个内容单元"})
                logger.info("解析完成：%d 个 DocUnit (file_id=%s)", len(doc_units), file_id)
            except RAGError as e:
                _safe_remove(saved_path)
                yield sse({"stage": "error", "progress": 0, "message": str(e)})
                return
            except Exception as e:
                _safe_remove(saved_path)
                logger.error("解析异常: %s", e)
                yield sse({"stage": "error", "progress": 0,
                           "message": f"解析失败: {e}"})
                return

            # ---------- 3. 分块 ----------
            yield sse({"stage": "chunking", "progress": 40,
                       "message": "正在进行智能分块..."})
            try:
                from chunker import get_chunker
                chunker = get_chunker(strategy="fusion")
                chunks = await asyncio.to_thread(chunker.chunk, doc_units)
                yield sse({"stage": "chunking", "progress": 55,
                           "message": f"分块完成，共 {len(chunks)} 个分块"})
                logger.info("分块完成：%d 个 Chunk (file_id=%s)", len(chunks), file_id)
            except RAGError as e:
                _safe_remove(saved_path)
                yield sse({"stage": "error", "progress": 0, "message": str(e)})
                return
            except Exception as e:
                _safe_remove(saved_path)
                logger.error("分块异常: %s", e)
                yield sse({"stage": "error", "progress": 0,
                           "message": f"分块失败: {e}"})
                return

            # ---------- 4. 向量化 + 入库 ----------
            yield sse({"stage": "indexing", "progress": 60,
                       "message": "正在向量化并写入知识库..."})
            try:
                await asyncio.to_thread(indexer.index, chunks)
                yield sse({"stage": "indexing", "progress": 95,
                           "message": "入库完成"})
                logger.info("入库完成 (file_id=%s)", file_id)
            except RAGError as e:
                _safe_remove(saved_path)
                yield sse({"stage": "error", "progress": 0, "message": str(e)})
                return
            except Exception as e:
                _safe_remove(saved_path)
                logger.error("入库异常: %s", e)
                yield sse({"stage": "error", "progress": 0,
                           "message": f"入库失败: {e}"})
                return

            # ---------- 5. 记录元数据并完成 ----------
            meta = FileMeta(
                file_id=file_id,
                filename=original_name,
                chunk_count=len(chunks),
                upload_time=datetime.now().isoformat(),
                file_path=str(saved_path),
            )
            registry.add(meta)

            yield sse({
                "stage": "done", "progress": 100,
                "message": f"处理完成，入库 {len(chunks)} 个分块",
                "file_id": file_id, "filename": original_name,
                "chunk_count": len(chunks), "status": "success",
            })

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------
    # 知识库管理接口
    # ------------------------------------------------------------------
    @app.get(
        "/api/files",
        response_model=FileListResponse,
        tags=["文件管理"],
        summary="列出已入库文件列表",
    )
    async def list_files(
        registry: FileRegistry = Depends(get_file_registry),
    ):
        items = registry.list_all()
        files = [
            FileDetail(
                file_id=m.file_id,
                filename=m.filename,
                chunk_count=m.chunk_count,
                upload_time=m.upload_time,
                file_path=m.file_path,
            )
            for m in items
        ]
        return FileListResponse(files=files, total=len(files))

    @app.get(
        "/api/files/{file_id}",
        response_model=FileDetail,
        tags=["文件管理"],
        summary="获取文件详情",
    )
    async def get_file(
        file_id: str,
        registry: FileRegistry = Depends(get_file_registry),
    ):
        meta = registry.get(file_id)
        if meta is None:
            raise HTTPException(status_code=404, detail=f"文件不存在: {file_id}")
        return FileDetail(
            file_id=meta.file_id,
            filename=meta.filename,
            chunk_count=meta.chunk_count,
            upload_time=meta.upload_time,
            file_path=meta.file_path,
        )

    @app.delete(
        "/api/files/{file_id}",
        response_model=DeleteResponse,
        tags=["文件管理"],
        summary="删除文件（从双库删除并移除原始文件）",
    )
    async def delete_file(
        file_id: str,
        indexer=Depends(get_indexer),
        registry: FileRegistry = Depends(get_file_registry),
    ):
        meta = registry.get(file_id)
        if meta is None:
            raise HTTPException(status_code=404, detail=f"文件不存在: {file_id}")

        chunk_count = meta.chunk_count

        # 1. 从双库删除
        try:
            indexer.delete_file(file_id)
            logger.info("已从双库删除 file_id=%s", file_id)
        except RAGError:
            raise
        except Exception as e:
            logger.error("双库删除失败: %s", e)
            raise StorageError(f"双库删除失败: {e}", cause=e) from e

        # 2. 删除上传的原始文件
        if meta.file_path:
            _safe_remove(meta.file_path)

        # 3. 从注册表移除元数据
        registry.remove(file_id)

        return DeleteResponse(
            file_id=file_id,
            status="deleted",
            chunk_count=chunk_count,
        )

    # ------------------------------------------------------------------
    # 问答接口
    # ------------------------------------------------------------------
    @app.post(
        "/api/qa/ask",
        response_model=QAResponse,
        tags=["问答"],
        summary="文本问答（Query 改写→混合检索→Rerank→生成）",
    )
    async def ask(
        request: QARequest,
        rewriter=Depends(get_query_rewriter),
        pipeline=Depends(get_retrieval_pipeline),
        generator=Depends(get_generator),
    ):
        question = request.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="问题不能为空")

        # 1. Query 改写
        try:
            text_queries = rewriter.rewrite(question)
        except RAGError:
            raise
        except Exception as e:
            logger.error("Query 改写失败: %s", e)
            raise RetrieveError(f"Query 改写失败: {e}", cause=e) from e

        if not text_queries:
            text_queries = [question]

        # 2. 混合检索 + Rerank
        top_k_recall, top_k_rerank = _resolve_top_k(request)
        try:
            candidates = pipeline.retrieve(
                text_queries=text_queries,
                image_vector=None,
                top_k_recall=top_k_recall,
                top_k_rerank=top_k_rerank,
            )
        except RAGError:
            raise
        except Exception as e:
            logger.error("检索失败: %s", e)
            raise RetrieveError(f"检索失败: {e}", cause=e) from e

        # 3. 生成
        try:
            result = generator.generate(question, candidates)
        except RAGError:
            raise
        except Exception as e:
            logger.error("生成失败: %s", e)
            raise GenerateError(f"生成失败: {e}", cause=e) from e

        return _build_qa_response(result, candidates)

    # ------------------------------------------------------------------
    # 图片提问问答接口
    # ------------------------------------------------------------------
    @app.post(
        "/api/qa/ask_with_image",
        response_model=QAResponse,
        tags=["问答"],
        summary="图文问答（Query 改写含图片→混合检索→Rerank→生成）",
    )
    async def ask_with_image(
        question: str = Form(..., description="文本问题"),
        image: UploadFile = File(..., description="图片文件"),
        rewriter=Depends(get_query_rewriter),
        pipeline=Depends(get_retrieval_pipeline),
        generator=Depends(get_generator),
    ):
        question = (question or "").strip()

        # 读取图片二进制
        try:
            image_bytes = await image.read()
        except Exception as e:
            raise ParseError(f"图片读取失败: {e}", cause=e) from e
        finally:
            await image.close()

        if not image_bytes:
            raise HTTPException(status_code=400, detail="图片不能为空")

        # 1. Query 改写（含图片：文本改写 + OCR 辅助 + 图片向量）
        try:
            rewrite_result = rewriter.rewrite_with_image(question, image_bytes)
        except RAGError:
            raise
        except Exception as e:
            logger.error("图片 Query 改写失败: %s", e)
            raise RetrieveError(f"图片 Query 改写失败: {e}", cause=e) from e

        text_queries = rewrite_result.get("text_queries", [])
        image_vector = rewrite_result.get("image_vector")

        # 若改写未产生文本查询，使用原始问题
        if not text_queries and question:
            text_queries = [question]

        # 2. 混合检索（含 image_vector）
        try:
            candidates = pipeline.retrieve(
                text_queries=text_queries,
                image_vector=image_vector,
                top_k_recall=_default_top_k_recall(),
                top_k_rerank=_default_top_k_rerank(),
            )
        except RAGError:
            raise
        except Exception as e:
            logger.error("检索失败: %s", e)
            raise RetrieveError(f"检索失败: {e}", cause=e) from e

        # 3. 生成
        try:
            result = generator.generate(question or "请根据图片内容回答", candidates)
        except RAGError:
            raise
        except Exception as e:
            logger.error("生成失败: %s", e)
            raise GenerateError(f"生成失败: {e}", cause=e) from e

        return _build_qa_response(result, candidates)

    return app


# ============================================================
# 辅助函数
# ============================================================
def _get_upload_dir():
    """获取上传目录 Path"""
    from config import settings
    from pathlib import Path
    return Path(settings.upload_dir)


def _safe_remove(path) -> None:
    """安全删除文件（不存在时忽略）"""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception as e:
        logger.warning("删除文件失败 %s: %s", path, e)


def _default_top_k_recall() -> int:
    """获取默认召回数量"""
    try:
        from config import settings
        return settings.retrieve.top_k_recall
    except Exception:
        return 50


def _default_top_k_rerank() -> int:
    """获取默认 Rerank 数量"""
    try:
        from config import settings
        return settings.retrieve.top_k_rerank
    except Exception:
        return 10


def _resolve_top_k(request: QARequest):
    """解析请求中的 top_k 参数，未提供则使用默认值"""
    recall = request.top_k_recall if request.top_k_recall is not None else _default_top_k_recall()
    rerank = request.top_k_rerank if request.top_k_rerank is not None else _default_top_k_rerank()
    return recall, rerank


def _build_qa_response(result: dict, candidates: List[dict]) -> QAResponse:
    """将生成结果与候选块构造为 QAResponse"""
    # 构造引用列表
    citations = [
        Citation(
            index=c.get("index", idx),
            source=c.get("source", "未知文件"),
            page_num=c.get("page_num"),
            image_index=c.get("image_index"),
            chunk_id=c.get("chunk_id"),
        )
        for idx, c in enumerate(result.get("citations", []), start=1)
    ]

    # 构造检索候选块摘要
    retrieved_chunks = [
        RetrievedChunk(
            chunk_id=c.get("chunk_id"),
            text=c.get("text", ""),
            source=c.get("source"),
            page_num=c.get("page_num"),
            image_index=c.get("image_index"),
            score=c.get("score", 0.0),
            channel=c.get("channel", ""),
        )
        for c in candidates
    ]

    return QAResponse(
        answer=result.get("answer", ""),
        citations=citations,
        retrieved_chunks=retrieved_chunks,
    )


# ============================================================
# 模块级 app 单例（便于 uvicorn 直接引用）
# ============================================================
app = create_app()
