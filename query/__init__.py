"""Query 改写模块

提供：
  - LLMClient: OpenAI 兼容 API 的 LLM 客户端封装（支持 Qwen/DeepSeek/GLM）
  - QueryRewriter: 查询改写器（LLM 改写 + 规则改写回退 + 图片提问处理）
  - get_query_rewriter: 工厂函数
"""
from query.llm_client import LLMClient
from query.rewriter import QueryRewriter, get_query_rewriter

__all__ = ["LLMClient", "QueryRewriter", "get_query_rewriter"]
