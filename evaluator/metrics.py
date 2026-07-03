"""RAG 评估指标计算模块

提供两类指标：
1. 检索指标（recall_at_k / precision_at_k / ndcg_at_k / average_precision）：
   基于检索返回的 chunk_id 列表与标准答案的 relevant chunk_id 列表计算
2. 生成指标（faithfulness / answer_completeness / readability）：
   简单启发式实现，不依赖外部 LLM，便于自动化运行

所有指标返回 [0, 1] 区间的浮点数。
"""
import math
import re
from typing import List, Set

from utils import get_logger, RAGError

logger = get_logger(__name__)


# ============================================================
# 检索指标
# ============================================================
def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """计算 Recall@k（召回率）

    公式：
        Recall@k = |relevant ∩ retrieved[:k]| / |relevant|

    含义：在前 k 条检索结果中，命中了多少比例的标准相关项。

    Args:
        retrieved_ids: 检索返回的 chunk_id 列表（按相关性排序）
        relevant_ids: 标准答案对应的相关 chunk_id 列表
        k: 截断位置

    Returns:
        Recall@k 分数，取值 [0, 1]。
        当 relevant_ids 为空时返回 0.0（无标准答案可参照）。
    """
    if k <= 0:
        return 0.0
    if not relevant_ids:
        return 0.0
    relevant_set: Set[str] = set(relevant_ids)
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hit_count = sum(1 for cid in top_k if cid in relevant_set)
    return hit_count / len(relevant_set)


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """计算 Precision@k（精确率）

    公式：
        Precision@k = |relevant ∩ retrieved[:k]| / k

    含义：在前 k 条检索结果中，相关项所占比例。

    Args:
        retrieved_ids: 检索返回的 chunk_id 列表（按相关性排序）
        relevant_ids: 标准答案对应的相关 chunk_id 列表
        k: 截断位置

    Returns:
        Precision@k 分数，取值 [0, 1]。
        当 k <= 0 时返回 0.0。
    """
    if k <= 0:
        return 0.0
    relevant_set: Set[str] = set(relevant_ids)
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hit_count = sum(1 for cid in top_k if cid in relevant_set)
    return hit_count / k


def ndcg_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """计算 NDCG@k（归一化折损累计增益，二值相关性）

    公式（二值相关性：relevant=1，非 relevant=0）：
        DCG@k  = sum_{i=1}^{k} rel_i / log2(i + 1)
        IDCG@k = sum_{i=1}^{min(k, |relevant|)} 1 / log2(i + 1)
        NDCG@k = DCG@k / IDCG@k

    含义：衡量排序质量，相关项排得越靠前分数越高。

    Args:
        retrieved_ids: 检索返回的 chunk_id 列表（按相关性排序）
        relevant_ids: 标准答案对应的相关 chunk_id 列表
        k: 截断位置

    Returns:
        NDCG@k 分数，取值 [0, 1]。
        当 relevant_ids 为空或 IDCG 为 0 时返回 0.0。
    """
    if k <= 0:
        return 0.0
    if not relevant_ids:
        return 0.0

    relevant_set: Set[str] = set(relevant_ids)
    top_k = retrieved_ids[:k]

    # 计算 DCG@k
    dcg = 0.0
    for i, cid in enumerate(top_k, start=1):
        rel = 1 if cid in relevant_set else 0
        if rel > 0:
            dcg += rel / math.log2(i + 1)

    # 计算 IDCG@k（理想情况下相关项全部排在最前）
    ideal_hit_count = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hit_count + 1))

    if idcg == 0:
        return 0.0
    return dcg / idcg


def average_precision(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """计算 Average Precision（AP，用于 MAP）

    公式：
        AP = (1 / |relevant|) * sum_{k=1}^{n} (P@k * rel(k))

        其中 rel(k) = 1 若 retrieved[k-1] 为相关项，否则 0；
        P@k 为前 k 条的精确率；n 为 retrieved_ids 长度。

    含义：对所有相关项被检索到时的精确率取平均，衡量整体排序质量。

    Args:
        retrieved_ids: 检索返回的 chunk_id 列表（按相关性排序）
        relevant_ids: 标准答案对应的相关 chunk_id 列表

    Returns:
        AP 分数，取值 [0, 1]。
        当 relevant_ids 为空时返回 0.0。
    """
    if not relevant_ids:
        return 0.0
    if not retrieved_ids:
        return 0.0

    relevant_set: Set[str] = set(relevant_ids)
    hit_count = 0
    precision_sum = 0.0

    for i, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_set:
            hit_count += 1
            precision_sum += hit_count / i  # P@i

    if hit_count == 0:
        return 0.0
    return precision_sum / len(relevant_set)


# ============================================================
# 生成指标
# ============================================================
# 中英文标点（用于句子切分与可读性判断）
_SENTENCE_END_PUNCT = "。！？.!?;；"
_ALL_PUNCT = "。！？.!?;；，,、:：'\"“”‘’（）()【】[]《》< >…—-_/\\|`@#$%^&*+=~"

# 中文字符范围（含全角标点之外的 CJK 统一表意文字）
_CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")
# 英文单词（长度 >= 2 视为内容词）
_EN_WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z\-]{1,}")


def _tokenize(text: str) -> Set[str]:
    """简单分词：中文字符按字切分，英文按词切分

    用于生成指标的实体覆盖计算。不依赖外部分词库。

    Args:
        text: 输入文本

    Returns:
        内容词/字集合（去标点、去空白）
    """
    if not text:
        return set()

    tokens: Set[str] = set()
    # 中文字符按字切分
    for ch in text:
        if _CJK_PATTERN.match(ch):
            tokens.add(ch)
    # 英文按词切分
    for m in _EN_WORD_PATTERN.finditer(text):
        tokens.add(m.group(0).lower())
    return tokens


def _extract_key_tokens(text: str) -> Set[str]:
    """提取关键内容词（用于实体覆盖计算）

    过滤掉常见单字停用词，保留有意义的中文字与英文词。

    Args:
        text: 输入文本

    Returns:
        关键词集合
    """
    # 中文常见单字停用词（小规模）
    cn_stopwords = {
        "的", "了", "是", "在", "和", "与", "及", "或", "等", "也", "都", "就",
        "还", "把", "被", "让", "使", "给", "对", "向", "从", "到", "为", "于",
        "以", "按", "这", "那", "一", "个", "些", "种", "可", "能", "应", "需",
        "想", "要", "请", "问", "吗", "呢", "吧", "啊", "呀",
    }
    tokens = _tokenize(text)
    # 过滤中文单字停用词
    return {t for t in tokens if not (len(t) == 1 and t in cn_stopwords)}


def faithfulness(answer: str, context: str) -> float:
    """计算忠实度（回答是否脱离原文）

    简单启发式实现：提取回答中的关键内容词，计算其在上下文中的覆盖率。
    覆盖率越高，说明回答越忠实于检索上下文，越不易产生幻觉。

    公式：
        faithfulness = |answer_tokens ∩ context_tokens| / |answer_tokens|

    Args:
        answer: 生成的回答文本
        context: 检索上下文（多个候选块文本拼接）

    Returns:
        忠实度分数，取值 [0, 1]。
        当 answer 为空或无关键内容词时返回 0.0；
        当 context 为空但 answer 非空时返回 0.0（无依据）。
    """
    if not answer or not answer.strip():
        return 0.0
    if not context or not context.strip():
        return 0.0

    answer_tokens = _extract_key_tokens(answer)
    if not answer_tokens:
        return 0.0

    context_tokens = _tokenize(context)
    if not context_tokens:
        return 0.0

    covered = answer_tokens & context_tokens
    return len(covered) / len(answer_tokens)


def answer_completeness(answer: str, question: str) -> float:
    """计算回答完整性

    简单启发式实现：综合回答长度与问题关键实体覆盖两个维度。

    公式：
        length_score = min(len(answer) / MIN_LEN, 1.0)   # 长度饱和打分
        coverage = |question_key_tokens ∩ answer_tokens| / |question_key_tokens|
        completeness = 0.5 * length_score + 0.5 * coverage

    Args:
        answer: 生成的回答文本
        question: 用户问题

    Returns:
        完整性分数，取值 [0, 1]。
        当 answer 为空时返回 0.0；
        当 question 无关键实体时仅按长度打分。
    """
    MIN_LEN = 20  # 回答长度饱和阈值（字符数）

    if not answer or not answer.strip():
        return 0.0

    # 长度打分
    length_score = min(len(answer.strip()) / MIN_LEN, 1.0)

    # 问题关键实体覆盖
    question_tokens = _extract_key_tokens(question) if question else set()
    if not question_tokens:
        # 问题无关键实体时仅按长度打分
        return length_score

    answer_tokens = _tokenize(answer)
    if not answer_tokens:
        # 回答无内容词（极端情况），仅按长度打分
        return 0.5 * length_score

    covered = question_tokens & answer_tokens
    coverage = len(covered) / len(question_tokens)

    return 0.5 * length_score + 0.5 * coverage


def readability(answer: str) -> float:
    """计算可读性

    简单启发式实现：基于平均句长与标点完整性的综合打分。

    评分维度：
      1. 句子完整性：回答以句末标点（。！？.!?）结尾得满分，否则扣分
      2. 平均句长合理性：理想平均句长在 [10, 80] 字符区间得满分，
         过短（< 5）或过长（> 120）扣分
      3. 标点密度：句末标点数量与句子数比例（>= 1 为满分）

    Args:
        answer: 生成的回答文本

    Returns:
        可读性分数，取值 [0, 1]。
        当 answer 为空时返回 0.0。
    """
    if not answer or not answer.strip():
        return 0.0

    text = answer.strip()

    # 维度 1：句子完整性（是否以句末标点结尾）
    completeness_score = 1.0 if text[-1] in _SENTENCE_END_PUNCT else 0.5

    # 维度 2：平均句长合理性
    # 按句末标点切分句子
    sentences = re.split(f"[{re.escape(_SENTENCE_END_PUNCT)}]+", text)
    sentences = [s.strip() for s in sentences if s and s.strip()]
    if not sentences:
        # 无句末标点时整段视为一个句子
        sentences = [text]

    avg_len = sum(len(s) for s in sentences) / len(sentences)
    if avg_len < 5:
        length_score = avg_len / 5 * 0.5  # 过短严重扣分
    elif avg_len <= 80:
        length_score = 1.0
    elif avg_len <= 120:
        length_score = 1.0 - (avg_len - 80) / 80 * 0.5  # 80-120 线性衰减到 0.5
    else:
        length_score = 0.3  # 过长严重扣分

    # 维度 3：标点密度（句末标点数 / 句子数）
    end_punct_count = sum(1 for ch in text if ch in _SENTENCE_END_PUNCT)
    # 句子数 = 切分后非空段数；若无句末标点，句子数为 1
    sentence_count = max(len(sentences), 1)
    punct_density = min(end_punct_count / sentence_count, 1.0)

    # 三维度加权
    return 0.3 * completeness_score + 0.4 * length_score + 0.3 * punct_density


# ============================================================
# 异常包装（供 runner 调用）
# ============================================================
def safe_compute(func, *args, **kwargs):
    """安全调用指标函数，异常时记录日志并返回 0.0

    Args:
        func: 指标函数
        *args, **kwargs: 函数参数

    Returns:
        指标值；异常时返回 0.0
    """
    try:
        return float(func(*args, **kwargs))
    except Exception as e:
        logger.warning("指标计算异常 %s: %s", getattr(func, "__name__", "?"), e)
        return 0.0
