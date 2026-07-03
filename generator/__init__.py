"""Prompt 构造与 LLM 生成模块

提供：
  - PromptBuilder: 约束 Prompt 构造器（限定上下文、禁用内部知识、要求标注来源、禁止编造）
  - CitationExtractor: 引用信息提取器（从候选块提取文件名/页码/图片编号）
  - LLMGenerator: LLM 生成器（含幻觉抑制与溯源输出）
  - get_generator: 工厂函数
"""
from generator.prompt import PromptBuilder
from generator.citation import CitationExtractor
from generator.llm_generator import LLMGenerator

__all__ = ["PromptBuilder", "CitationExtractor", "LLMGenerator", "get_generator"]


def get_generator() -> LLMGenerator:
    """获取 LLMGenerator 实例（使用默认配置）

    LLMClient 在 LLMGenerator 内部懒加载创建，此处仅创建实例不触发依赖加载。

    Returns:
        LLMGenerator 实例
    """
    return LLMGenerator()
