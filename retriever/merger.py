"""多路检索结果合并去重模块

ResultMerger 将三路召回结果按 chunk_id 合并去重：
  - 对每路分数做归一化（除以该路最大正分数），使不同通道分数可比较
  - 对相同 chunk_id 的候选取最大归一化分数作为合并分数
  - 累积所有来源 channel 信息，保留完整元数据
  - 按分数降序取 top_k 候选
"""
from typing import Any, Dict, List

from utils import get_logger

logger = get_logger(__name__)


class ResultMerger:
    """多路检索结果合并器"""

    def merge(
        self,
        results_list: List[List[Dict[str, Any]]],
        top_k: int = 50,
    ) -> List[Dict[str, Any]]:
        """合并多路召回结果，按 chunk_id 去重

        Args:
            results_list: 多路召回结果列表（每路一个候选块列表）
            top_k: 合并后返回数量（默认 50）

        Returns:
            去重后的候选块列表，按分数降序取 top_k。
            每项含 chunk_id、text、score（归一化后的最大分数）、source、
            page_num、file_id、image_index、channel（合并的来源通道，"+" 连接）、
            channels（来源通道列表）
        """
        # chunk_id -> 合并后的候选块
        merged: Dict[str, Dict[str, Any]] = {}

        for results in results_list:
            if not results:
                continue

            # 该路分数归一化：除以最大正分数，使 top 项为 1.0
            max_score = max((r.get("score", 0.0) for r in results), default=0.0)
            for r in results:
                chunk_id = r.get("chunk_id")
                if not chunk_id:
                    continue
                raw_score = r.get("score", 0.0)
                norm_score = (raw_score / max_score) if max_score > 0 else raw_score
                channel = r.get("channel", "unknown")

                if chunk_id in merged:
                    existing = merged[chunk_id]
                    # 取最大归一化分数
                    if norm_score > existing["score"]:
                        existing["score"] = norm_score
                    # 累积来源 channel（去重）
                    chans = existing.get("channels", [])
                    if channel not in chans:
                        chans.append(channel)
                    existing["channels"] = chans
                    # 保留更完整的元数据（优先非空 text）
                    if not existing.get("text") and r.get("text"):
                        existing["text"] = r.get("text", "")
                else:
                    merged[chunk_id] = {
                        "chunk_id": chunk_id,
                        "text": r.get("text", ""),
                        "score": norm_score,
                        "source": r.get("source"),
                        "page_num": r.get("page_num"),
                        "file_id": r.get("file_id"),
                        "image_index": r.get("image_index"),
                        "channels": [channel],
                    }

        # 按分数降序排序
        candidates = list(merged.values())
        candidates.sort(key=lambda x: x.get("score", 0.0), reverse=True)

        # channel 字段合并为 "+" 连接的字符串，便于下游统一处理
        for c in candidates:
            c["channel"] = "+".join(c.get("channels", []))

        # 取 top_k
        if top_k > 0:
            candidates = candidates[:top_k]

        logger.info("合并去重后剩余 %d 条候选", len(candidates))
        return candidates
