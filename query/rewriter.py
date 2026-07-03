"""Query 改写模块

提供查询扩展与多路查询生成能力：
  - LLM 改写：同义词扩展、专业术语补充、多子问题拆分（生成原/精简/专业版多路查询）
  - 规则改写回退：停用词去除、标点清理、内置同义词表扩展
  - 图片提问处理：文本改写 + OCR 辅助 query + 多模态图像向量

LLM/OCR/Embedding 相关依赖均懒加载，缺失时优雅降级。
"""
import re
from typing import List, Optional

from utils import get_logger, RetrieveError

logger = get_logger(__name__)


# ============================================================
# 内置通用同义词表（小规模，用于规则改写回退）
# ============================================================
_SYNONYMS = {
    "机器学习": ["ML", "machine learning"],
    "深度学习": ["神经网络", "deep learning"],
    "人工智能": ["AI", "artificial intelligence"],
    "自然语言处理": ["NLP", "natural language processing"],
    "计算机视觉": ["CV", "图像识别", "image recognition"],
    "大模型": ["大语言模型", "LLM", "large language model"],
    "向量数据库": ["vector database", "向量库"],
    "检索增强生成": ["RAG", "retrieval augmented generation"],
    "知识库": ["knowledge base", "知识图谱"],
    "向量化": ["embedding", "向量表示"],
}

# ============================================================
# 中英文停用词表（小规模，用于规则改写回退）
# ============================================================
_STOPWORDS = {
    # 中文停用词
    "的", "了", "是", "在", "和", "与", "及", "或", "等", "也", "都", "就", "还",
    "把", "被", "让", "使", "给", "对", "向", "从", "到", "为", "于", "以", "按",
    "这", "那", "这个", "那个", "这些", "那些", "什么", "怎么", "为什么", "哪",
    "一个", "一些", "一种", "可以", "能够", "应该", "需要", "想要", "请问", "请",
    "帮我", "帮忙", "告诉", "知道", "了解", "一下", "关于", "对于",
    # 英文停用词
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "and", "or", "but", "with",
    "how", "what", "why", "when", "where", "which", "who", "do", "does",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
    "please", "tell", "me", "about",
}


class QueryRewriter:
    """查询改写器

    优先使用 LLM 进行查询扩展（同义词、专业术语、多子问题拆分），
    LLM 不可用时回退到规则改写（停用词去除 + 同义词扩展）。

    Args:
        llm_client: 可选的 LLMClient 实例，未提供时按需懒加载创建
        ocr_parser: 可选的 OCRParser 实例（用于图片提问的 OCR 辅助 query）
        image_embedder: 可选的 ImageEmbedder 实例（用于图片提问的多模态向量）
    """

    def __init__(
        self,
        llm_client=None,
        ocr_parser=None,
        image_embedder=None,
    ) -> None:
        self._llm_client = llm_client
        self._ocr_parser = ocr_parser
        self._image_embedder = image_embedder

    # ------------------------------------------------------------------
    # LLM 客户端懒加载
    # ------------------------------------------------------------------
    def _get_llm_client(self):
        """懒加载获取 LLMClient 实例"""
        if self._llm_client is not None:
            return self._llm_client
        try:
            from query.llm_client import LLMClient
            self._llm_client = LLMClient()
        except Exception as e:
            logger.warning("LLMClient 初始化失败，将使用规则改写: %s", e)
            self._llm_client = None
        return self._llm_client

    # ------------------------------------------------------------------
    # 文本查询改写入口
    # ------------------------------------------------------------------
    def rewrite(self, text_query: str) -> List[str]:
        """改写文本查询，返回多路查询列表（包含原始查询）

        优先使用 LLM 改写（同义词、专业术语、多子问题拆分），
        LLM 不可用或调用失败时回退到规则改写。

        Args:
            text_query: 原始文本查询

        Returns:
            改写后的查询列表（首项为原始查询）；空输入返回空列表
        """
        if not text_query or not text_query.strip():
            return []

        text_query = text_query.strip()

        # 尝试 LLM 改写
        try:
            llm = self._get_llm_client()
            if llm is not None and getattr(llm, "is_available", False):
                queries = self._rewrite_with_llm(llm, text_query)
                if queries:
                    # 确保包含原 query 且位于首位
                    if text_query in queries:
                        queries.remove(text_query)
                    queries.insert(0, text_query)
                    return queries
        except RetrieveError as e:
            logger.warning("LLM 改写失败，回退到规则改写: %s", e)
        except Exception as e:
            logger.warning("LLM 改写异常，回退到规则改写: %s", e)

        # 规则改写回退
        return self._rewrite_by_rules(text_query)

    # ------------------------------------------------------------------
    # LLM 改写
    # ------------------------------------------------------------------
    def _rewrite_with_llm(self, llm, text_query: str) -> List[str]:
        """使用 LLM 进行查询改写，生成多路查询

        通过 Prompt 引导 LLM 生成：精简版、专业版、同义词扩展版、子问题拆分。
        """
        prompt = (
            "你是一个查询改写助手，用于多模态 RAG 知识库的多路检索召回。"
            "请将以下用户查询改写为多个变体，每行一个，不要编号，不要解释：\n"
            "1. 精简版（去除冗余词、保留核心关键词）\n"
            "2. 专业版（补充相关领域专业术语）\n"
            "3. 同义词扩展版\n"
            "4. 若查询包含多个子问题，拆分为独立的子问题\n\n"
            f"原始查询：{text_query}\n\n"
            "请直接输出改写后的查询，每行一个："
        )
        messages = [
            {"role": "system", "content": "你是查询改写助手，只输出改写后的查询，每行一个，不输出其他内容。"},
            {"role": "user", "content": prompt},
        ]
        content = llm.chat(messages, temperature=0.3)
        return self._parse_llm_queries(content)

    @staticmethod
    def _parse_llm_queries(content: str) -> List[str]:
        """解析 LLM 返回的多路查询（每行一个，可能带编号前缀）

        Args:
            content: LLM 返回的文本

        Returns:
            解析后的查询列表（去空行、去编号前缀、去引号）
        """
        if not content:
            return []
        queries = []
        for line in content.splitlines():
            line = line.strip()
            # 去除可能的编号前缀（如 "1." "2、" "3)" 等）
            line = re.sub(r"^\d+[.、)]\s*", "", line)
            # 去除首尾引号
            line = line.strip("\"'“”‘’")
            if line:
                queries.append(line)
        return queries

    # ------------------------------------------------------------------
    # 规则改写回退（不依赖 LLM）
    # ------------------------------------------------------------------
    def _rewrite_by_rules(self, text_query: str) -> List[str]:
        """规则改写：原 query + 精简 query + 同义词扩展 query

        Args:
            text_query: 原始查询

        Returns:
            改写后的查询列表（首项为原始查询）
        """
        queries = [text_query]

        # 精简 query：去除标点与停用词
        simplified = self._simplify_query(text_query)
        if simplified and simplified != text_query and simplified not in queries:
            queries.append(simplified)

        # 同义词扩展 query
        expanded = self._expand_synonyms(text_query)
        if expanded and expanded not in queries:
            queries.append(expanded)

        return queries

    @staticmethod
    def _remove_punctuation(text: str) -> str:
        """去除中英文标点"""
        import string
        # 英文标点 + 中文标点
        all_punct = string.punctuation + "，。！？；：“”‘’（）【】《》、…—·"
        # 使用 translate 高效替换为空格
        trans_table = str.maketrans({c: " " for c in all_punct})
        return text.translate(trans_table)

    @classmethod
    def _simplify_query(cls, text_query: str) -> str:
        """精简查询：去除标点与停用词

        对中文按子串替换停用词，对英文按词替换（简单近似，不依赖分词库）。
        """
        # 去标点
        text = cls._remove_punctuation(text_query)
        # 去除停用词（子串替换）
        for sw in _STOPWORDS:
            text = text.replace(sw, " ")
        # 合并多余空格
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @classmethod
    def _expand_synonyms(cls, text_query: str) -> str:
        """同义词扩展：将查询中出现的术语补充同义词

        保留原词，在其后追加同义词，用于扩大召回。
        """
        extras = []
        for term, syns in _SYNONYMS.items():
            if term in text_query:
                for syn in syns:
                    if syn not in text_query and syn not in extras:
                        extras.append(syn)
        if not extras:
            return ""
        return f"{text_query} {' '.join(extras)}".strip()

    # ------------------------------------------------------------------
    # 图片提问处理
    # ------------------------------------------------------------------
    def rewrite_with_image(self, text_query: str, image: bytes) -> dict:
        """处理图片提问：文本改写 + OCR 辅助 query + 图片多模态向量

        Args:
            text_query: 文本查询（可为空，纯图片提问时为空字符串）
            image: 图片二进制数据

        Returns:
            dict 含：
              - text_queries: 文本查询列表（text_query 改写 + OCR 辅助 query）
              - image_vector: 图片多模态向量（用于图像向量检索通道）

        Raises:
            RetrieveError: 图片为空或图片向量化失败
        """
        if not image:
            raise RetrieveError("图片二进制为空，无法处理图片提问")

        # 1. 文本查询改写
        text_queries = self.rewrite(text_query) if text_query and text_query.strip() else []
        if not text_queries and text_query and text_query.strip():
            text_queries = [text_query.strip()]

        # 2. OCR 提取图片文字作为辅助 query
        ocr_text = self._ocr_image(image)
        if ocr_text and ocr_text.strip():
            ocr_query = ocr_text.strip()
            if ocr_query not in text_queries:
                text_queries.append(ocr_query)

        # 3. 图片向量化（用于多模态图像向量检索通道）
        image_vector = self._embed_image(image)

        return {
            "text_queries": text_queries,
            "image_vector": image_vector,
        }

    def _ocr_image(self, image: bytes) -> str:
        """调用 OCRParser 提取图片文字（懒加载，失败返回空字符串）

        OCR 为辅助功能，失败时不影响整体流程。
        """
        try:
            if self._ocr_parser is None:
                from parser.ocr_parser import OCRParser
                self._ocr_parser = OCRParser()
            return self._ocr_parser.ocr_image(image)
        except Exception as e:
            logger.warning("OCR 提取失败，跳过 OCR 辅助 query: %s", e)
            return ""

    def _embed_image(self, image: bytes) -> List[float]:
        """调用 ImageEmbedder 生成图片多模态向量（懒加载）

        Raises:
            RetrieveError: 向量化失败
        """
        try:
            if self._image_embedder is None:
                from embedder.image_embedder import ImageEmbedder
                self._image_embedder = ImageEmbedder()
            return self._image_embedder.embed_image(image)
        except RetrieveError:
            raise
        except Exception as e:
            logger.error("图片向量化失败: %s", e)
            raise RetrieveError(f"图片向量化失败: {e}", cause=e) from e


# ============================================================
# 工厂函数
# ============================================================
def get_query_rewriter() -> QueryRewriter:
    """获取 QueryRewriter 实例（使用默认配置）"""
    return QueryRewriter()
