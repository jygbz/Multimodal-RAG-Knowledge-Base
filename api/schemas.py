"""API 请求/响应数据模型定义

使用 Pydantic 定义所有接口的请求体与响应体结构，
提供数据校验与自动文档生成。
"""
from typing import List, Optional

from pydantic import BaseModel, Field


# ============================================================
# 通用响应模型
# ============================================================
class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = Field(..., description="服务状态，如 ok")
    service: str = Field("multimodal-rag-api", description="服务名称")
    version: str = Field("1.0.0", description="服务版本")


class ErrorResponse(BaseModel):
    """错误响应"""
    detail: str = Field(..., description="错误详情")
    error_type: str = Field(..., description="错误类型（异常类名）")


# ============================================================
# 文件上传与管理相关模型
# ============================================================
class UploadResponse(BaseModel):
    """文件上传响应"""
    file_id: str = Field(..., description="文件唯一标识")
    filename: str = Field(..., description="原始文件名")
    chunk_count: int = Field(..., description="入库分块数量")
    status: str = Field("success", description="处理状态")


class FileDetail(BaseModel):
    """文件详情"""
    file_id: str = Field(..., description="文件唯一标识")
    filename: str = Field(..., description="原始文件名")
    chunk_count: int = Field(..., description="入库分块数量")
    upload_time: str = Field(..., description="上传时间（ISO 格式）")
    file_path: Optional[str] = Field(None, description="服务器存储路径")


class FileListResponse(BaseModel):
    """文件列表响应"""
    files: List[FileDetail] = Field(default_factory=list, description="文件列表")
    total: int = Field(0, description="文件总数")


class DeleteResponse(BaseModel):
    """删除响应"""
    file_id: str = Field(..., description="被删除的文件唯一标识")
    status: str = Field("deleted", description="删除状态")
    chunk_count: int = Field(0, description="已删除的分块数量")


# ============================================================
# 问答相关模型
# ============================================================
class QARequest(BaseModel):
    """问答请求"""
    question: str = Field(..., min_length=1, description="用户问题")
    top_k_recall: Optional[int] = Field(None, description="召回阶段数量，留空使用默认值")
    top_k_rerank: Optional[int] = Field(None, description="Rerank 后数量，留空使用默认值")


class Citation(BaseModel):
    """引用信息"""
    index: int = Field(..., description="引用编号（从 1 开始）")
    source: str = Field(..., description="来源文件名")
    page_num: Optional[int] = Field(None, description="页码")
    image_index: Optional[int] = Field(None, description="图片编号")
    chunk_id: Optional[str] = Field(None, description="块唯一标识")


class RetrievedChunk(BaseModel):
    """检索到的候选块摘要"""
    chunk_id: Optional[str] = Field(None, description="块唯一标识")
    text: str = Field("", description="块文本内容")
    source: Optional[str] = Field(None, description="来源")
    page_num: Optional[int] = Field(None, description="页码")
    image_index: Optional[int] = Field(None, description="图片编号")
    score: float = Field(0.0, description="相关性分数")
    channel: str = Field("", description="检索通道")


class QAResponse(BaseModel):
    """问答响应"""
    answer: str = Field(..., description="回答正文")
    citations: List[Citation] = Field(default_factory=list, description="引用列表")
    retrieved_chunks: Optional[List[RetrievedChunk]] = Field(
        None, description="检索到的候选块摘要（可选）"
    )
