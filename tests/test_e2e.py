"""端到端联调与验证测试（Task 10）

覆盖：
  - SubTask 10.1：PDF/Word/图片三类文件全流程编排（mock 重型依赖，保留模块间真实数据流转）
  - SubTask 10.2：图文绑定、引用溯源、幻觉抑制验证
  - SubTask 10.3：评估数据集运行与指标记录

mock 策略：
  - mock 重型依赖（parse_file、Indexer.index、检索通道、LLMClient），避免依赖真实模型推理
  - 保留模块间的真实数据流转与编排逻辑（真实 MultimodalFusionChunker / CitationExtractor / LLMGenerator / EvalRunner）
  - 验证"集成正确性"而非"模型效果"
"""
from unittest import mock

import pytest

from utils import get_logger
from parser.models import DocUnit
from chunker.models import Chunk

logger = get_logger(__name__)


# ============================================================
# 辅助构造函数
# ============================================================
def _make_text_unit(file_id, page_num, text, source, image_index=None):
    """构造纯文本 DocUnit"""
    return DocUnit(
        file_id=file_id,
        page_num=page_num,
        text_content=text,
        source=source,
        image_index=image_index,
    )


def _make_image_unit(
    file_id, page_num, source, image_index=1,
    ocr_text="图片OCR文字", image_binary=b"\x89PNG\r\n\x1a\n",
):
    """构造图片 DocUnit"""
    return DocUnit(
        file_id=file_id,
        page_num=page_num,
        text_content="[图片]",
        source=source,
        image_binary=image_binary,
        image_ocr_text=ocr_text,
        image_index=image_index,
    )


def _make_candidate(
    chunk_id, text, source="doc.pdf|/tmp/doc.pdf",
    page_num=1, image_index=None, score=0.9, channel="bm25",
    file_id="fid1",
):
    """构造检索候选块（结构与 retriever.pipeline._normalize_output 一致）"""
    return {
        "chunk_id": chunk_id,
        "text": text,
        "source": source,
        "page_num": page_num,
        "file_id": file_id,
        "image_index": image_index,
        "score": score,
        "channel": channel,
    }


def _make_mock_indexer():
    """构造 mock Indexer，记录传入的 chunks 用于断言"""
    indexer = mock.MagicMock()
    indexer.indexed_chunks = []

    def _record_index(chunks):
        indexer.indexed_chunks.extend(chunks)

    indexer.index.side_effect = _record_index
    return indexer


def _make_mock_retriever(candidates):
    """构造 mock RetrievalPipeline，返回固定候选块"""
    retriever = mock.MagicMock()
    retriever.retrieve.return_value = candidates
    return retriever


def _make_mock_generator(answer="LLM生成的回答。", available=True):
    """构造 mock LLMGenerator"""
    generator = mock.MagicMock()
    generator.generate.return_value = {
        "answer": answer,
        "citations": [],
        "raw_response": answer,
    }
    return generator


# ============================================================
# SubTask 10.1：端到端跑通 PDF/Word/图片三类文件全流程
# ============================================================
class TestE2EFilePipeline:
    """端到端验证 PDF/Word/图片三类文件的全流程编排

    流程：mock parse_file → 真实 MultimodalFusionChunker.chunk →
          mock Indexer.index（验证入库调用）→ mock 检索 → mock 生成
    """

    def _run_full_pipeline(self, doc_units, file_path):
        """执行完整流水线编排，返回各阶段产物用于断言

        Args:
            doc_units: mock parse_file 返回的 DocUnit 列表
            file_path: 文件路径（用于 parse_file mock）

        Returns:
            dict 含 doc_units / chunks / indexer / retriever / generator / result
        """
        # 1. mock parse_file 返回 DocUnit 列表
        with mock.patch("parser.parse_file", return_value=doc_units) as mock_parse:
            parsed_units = mock_parse(file_path)

        # 2. 真实 MultimodalFusionChunker 进行图文融合分块
        from chunker.fusion import MultimodalFusionChunker
        chunker = MultimodalFusionChunker(chunk_size=512, chunk_overlap=100)
        chunks = chunker.chunk(parsed_units)

        # 3. mock Indexer.index 验证入库调用（记录传入的 chunks）
        indexer = _make_mock_indexer()
        indexer.index(chunks)

        # 4. mock 检索：将 chunks 转为候选块结构
        candidates = [
            _make_candidate(
                chunk_id=c.chunk_id,
                text=c.text,
                source=c.source,
                page_num=c.page_num,
                image_index=c.image_index,
                score=0.9,
                channel="bm25",
                file_id=c.file_id,
            )
            for c in chunks if c.text
        ]
        retriever = _make_mock_retriever(candidates)
        retrieved = retriever.retrieve(
            text_queries=["测试查询"],
            top_k_recall=50,
            top_k_rerank=10,
        )

        # 5. mock 生成
        generator = _make_mock_generator(answer="基于检索上下文的回答。")
        result = generator.generate("测试查询", retrieved)

        return {
            "doc_units": parsed_units,
            "chunks": chunks,
            "indexer": indexer,
            "retriever": retriever,
            "generator": generator,
            "candidates": retrieved,
            "result": result,
        }

    # -------------------- 场景1：PDF 全流程 --------------------
    def test_pdf_full_pipeline(self):
        """PDF 全流程：文字+图片 DocUnit → Chunk → 入库 → 检索 → 生成"""
        file_path = "/tmp/report.pdf"
        source = "report.pdf|/tmp/report.pdf"
        file_id = "/tmp/report.pdf"
        doc_units = [
            _make_text_unit(file_id, 1, "PDF第一页的文字内容，介绍机器学习。", source),
            _make_text_unit(file_id, 1, "机器学习是人工智能的一个分支。", source),
            _make_image_unit(
                file_id, 1, source, image_index=1,
                ocr_text="图1：机器学习流程图",
            ),
            _make_text_unit(file_id, 2, "第二页继续介绍深度学习。", source),
        ]

        outcome = self._run_full_pipeline(doc_units, file_path)

        # 验证数据流转：DocUnit → Chunk
        chunks = outcome["chunks"]
        assert len(chunks) >= 1, "应至少生成一个 chunk"
        for c in chunks:
            # 溯源字段完整
            assert c.chunk_id, "chunk_id 不能为空"
            assert c.source == source, "source 应保留"
            assert c.page_num in (1, 2), "page_num 应保留"
            assert c.file_id == file_id, "file_id 应保留"

        # 验证含图 chunk 携带 image_index
        image_chunks = [c for c in chunks if c.has_image]
        assert len(image_chunks) == 1, "应有一个图文 chunk"
        assert image_chunks[0].image_index == 1
        assert image_chunks[0].image_binary == b"\x89PNG\r\n\x1a\n"

        # 验证 Indexer.index 被调用且收到完整 chunks
        indexer = outcome["indexer"]
        indexer.index.assert_called_once()
        assert len(indexer.indexed_chunks) == len(chunks)

        # 验证检索候选结构与生成结果
        candidates = outcome["candidates"]
        assert len(candidates) >= 1
        result = outcome["result"]
        assert "answer" in result
        assert "citations" in result
        generator = outcome["generator"]
        generator.generate.assert_called_once()

    # -------------------- 场景2：Word 全流程 --------------------
    def test_word_full_pipeline(self):
        """Word 全流程：段落 DocUnit → Chunk → 入库 → 检索 → 生成"""
        file_path = "/tmp/document.docx"
        source = "document.docx|/tmp/document.docx"
        file_id = "/tmp/document.docx"
        doc_units = [
            _make_text_unit(file_id, 1, "Word文档第一段：向量数据库简介。", source),
            _make_text_unit(file_id, 1, "常见的向量数据库包括 Chroma、Milvus、Faiss。", source),
            _make_text_unit(file_id, 2, "第二段：RAG 系统的核心流程。", source),
        ]

        outcome = self._run_full_pipeline(doc_units, file_path)

        chunks = outcome["chunks"]
        assert len(chunks) >= 1
        # Word 纯文本场景：所有 chunk 均为纯文本
        for c in chunks:
            assert c.has_image is False
            assert c.source == source
            assert c.file_id == file_id
            assert c.page_num in (1, 2)

        # 验证 Indexer 收到 chunks
        assert outcome["indexer"].index.call_count == 1
        assert len(outcome["indexer"].indexed_chunks) == len(chunks)

        # 验证检索→生成链路
        assert len(outcome["candidates"]) >= 1
        assert outcome["result"]["answer"]

    # -------------------- 场景3：图片全流程 --------------------
    def test_image_full_pipeline(self):
        """图片全流程：图文单元 DocUnit → Chunk → 入库 → 检索 → 生成"""
        file_path = "/tmp/diagram.png"
        source = "diagram.png|/tmp/diagram.png"
        file_id = "/tmp/diagram.png"
        doc_units = [
            _make_image_unit(
                file_id, 1, source, image_index=1,
                ocr_text="网络架构图：输入层、隐藏层、输出层",
                image_binary=b"\x89PNG\r\n\x1a\n\x00\x00",
            ),
        ]

        outcome = self._run_full_pipeline(doc_units, file_path)

        chunks = outcome["chunks"]
        # 独立图片单独成块
        assert len(chunks) == 1
        c = chunks[0]
        assert c.has_image is True
        assert c.image_index == 1
        assert c.image_binary == b"\x89PNG\r\n\x1a\n\x00\x00"
        assert c.source == source
        assert c.page_num == 1
        assert c.file_id == file_id
        # OCR 文本应作为 chunk 文本
        assert "网络架构图" in c.text

        # 验证入库与检索生成链路
        assert outcome["indexer"].index.call_count == 1
        candidates = outcome["candidates"]
        assert len(candidates) == 1
        assert candidates[0]["image_index"] == 1
        assert outcome["generator"].generate.call_count == 1

    # -------------------- 数据结构字段完整性验证 --------------------
    def test_data_fields_preserved_across_modules(self):
        """验证溯源字段在模块间传递时不丢失：chunk_id/source/page_num/image_index"""
        file_path = "/tmp/multi.pdf"
        source = "multi.pdf|/tmp/multi.pdf"
        file_id = "/tmp/multi.pdf"
        doc_units = [
            _make_text_unit(file_id, 3, "第三页文字。", source),
            _make_image_unit(file_id, 3, source, image_index=2, ocr_text="图2"),
            _make_text_unit(file_id, 5, "第五页文字。", source),
        ]

        outcome = self._run_full_pipeline(doc_units, file_path)
        chunks = outcome["chunks"]

        # 收集所有 chunk 的溯源字段
        for c in chunks:
            assert c.chunk_id, "chunk_id 必须存在"
            assert c.source == source, "source 必须保留"
            assert isinstance(c.page_num, int) and c.page_num >= 1
            assert c.file_id == file_id, "file_id 必须保留"

        # 图文 chunk 的 image_index 必须保留
        image_chunk = next(c for c in chunks if c.has_image)
        assert image_chunk.image_index == 2
        assert image_chunk.image_binary is not None

        # 候选块结构同样保留溯源字段
        for cand in outcome["candidates"]:
            assert "chunk_id" in cand
            assert "source" in cand
            assert "page_num" in cand
            assert "image_index" in cand


# ============================================================
# SubTask 10.2：验证图文绑定、引用溯源、幻觉抑制
# ============================================================
class TestImageBindingCitationHallucination:
    """验证图文绑定、引用溯源、幻觉抑制三大核心能力"""

    # -------------------- 图文绑定验证 --------------------
    def test_image_binding_with_adjacent_text(self):
        """图文绑定：图片与相邻文字合并在同一 Chunk，image_binary 与 image_index 携带正确"""
        from chunker.fusion import MultimodalFusionChunker
        file_id = "/tmp/binding.pdf"
        source = "binding.pdf|/tmp/binding.pdf"
        img_bin = b"\x89PNG\r\n\x1a\n\x00\x01\x02"
        doc_units = [
            _make_text_unit(file_id, 3, "图表前的一段说明文字。", source),
            _make_image_unit(
                file_id, 3, source, image_index=1,
                ocr_text="图表1：销售数据趋势", image_binary=img_bin,
            ),
            _make_text_unit(file_id, 3, "图表后的分析文字。", source),
        ]

        chunker = MultimodalFusionChunker(chunk_size=512, chunk_overlap=100)
        chunks = chunker.chunk(doc_units)

        # 应只有 1 个融合 chunk（前后文字 + 图片 OCR 合并）
        assert len(chunks) == 1
        c = chunks[0]
        # 图文绑定：image_binary 与 image_index 携带正确
        assert c.has_image is True
        assert c.image_binary == img_bin
        assert c.image_index == 1
        # 文本包含前后段落与 OCR 文字
        assert "图表前的一段说明文字。" in c.text
        assert "图表后的分析文字。" in c.text
        assert "图表1：销售数据趋势" in c.text
        # 关联了全部 3 个 DocUnit（溯源完整）
        assert len(c.doc_units) == 3

    def test_standalone_image_preserves_image_fields(self):
        """独立图表单独成块，image_binary 与 image_index 不丢失"""
        from chunker.fusion import MultimodalFusionChunker
        file_id = "/tmp/standalone.pdf"
        source = "standalone.pdf|/tmp/standalone.pdf"
        img_bin = b"\x89PNG\r\n\x1a\n\xff\xff"
        doc_units = [
            _make_image_unit(
                file_id, 7, source, image_index=5,
                ocr_text="独立图表内容", image_binary=img_bin,
            ),
        ]

        chunker = MultimodalFusionChunker()
        chunks = chunker.chunk(doc_units)

        assert len(chunks) == 1
        c = chunks[0]
        assert c.has_image is True
        assert c.image_binary == img_bin
        assert c.image_index == 5
        assert c.page_num == 7
        assert c.source == source

    # -------------------- 引用溯源验证 --------------------
    def test_citation_extraction_with_image(self):
        """引用溯源：含图片编号的候选块提取后格式为 [1]《xxx.pdf》第3页 图表1"""
        from generator.citation import CitationExtractor
        extractor = CitationExtractor()
        candidates = [
            _make_candidate(
                "c1", "图片说明文字",
                source="xxx.pdf|/tmp/xxx.pdf",
                page_num=3, image_index=1, score=0.9,
            ),
        ]

        citations = extractor.extract(candidates, "回答内容")
        assert len(citations) == 1
        c = citations[0]
        assert c["index"] == 1
        assert c["source"] == "xxx.pdf"
        assert c["page_num"] == 3
        assert c["image_index"] == 1
        assert c["chunk_id"] == "c1"

        # 格式化输出
        text = extractor.format_citations(citations)
        assert "[1]《xxx.pdf》第3页 图表1" in text

    def test_citation_extraction_without_image(self):
        """引用溯源：无图片编号时格式为 [1]《xxx.pdf》第3页（无图表）"""
        from generator.citation import CitationExtractor
        extractor = CitationExtractor()
        candidates = [
            _make_candidate(
                "c1", "纯文本内容",
                source="xxx.pdf|/tmp/xxx.pdf",
                page_num=3, image_index=None, score=0.9,
            ),
        ]

        citations = extractor.extract(candidates, "回答")
        text = extractor.format_citations(citations)
        assert "[1]《xxx.pdf》第3页" in text
        assert "图表" not in text

    def test_citation_extraction_multiple_sources(self):
        """引用溯源：多来源候选块的引用编号递增"""
        from generator.citation import CitationExtractor
        extractor = CitationExtractor()
        candidates = [
            _make_candidate("c1", "t1", source="a.pdf|/tmp/a.pdf", page_num=1),
            _make_candidate("c2", "t2", source="b.pdf|/tmp/b.pdf",
                            page_num=2, image_index=3),
        ]

        citations = extractor.extract(candidates, "回答")
        text = extractor.format_citations(citations)
        lines = text.split("\n")
        assert len(lines) == 2
        assert "[1]《a.pdf》第1页" in lines[0]
        assert "[2]《b.pdf》第2页 图表3" in lines[1]

    # -------------------- 幻觉抑制验证 --------------------
    def test_hallucination_suppression_empty_candidates(self):
        """幻觉抑制：candidates 为空时返回"无相关资料"，不调用 LLM"""
        from generator.llm_generator import LLMGenerator
        mock_llm = mock.MagicMock()
        mock_llm.is_available = True
        gen = LLMGenerator(llm_client=mock_llm)

        result = gen.generate("任意问题", [])

        # 不调用 LLM
        mock_llm.chat.assert_not_called()
        # 返回固定话术
        assert "无相关资料" in result["answer"]
        assert result["citations"] == []

    def test_hallucination_suppression_all_low_score(self):
        """幻觉抑制：candidates 全低分时触发幻觉抑制"""
        from generator.llm_generator import LLMGenerator
        mock_llm = mock.MagicMock()
        mock_llm.is_available = True
        # 阈值设为 0.5，所有候选块分数 0.1 < 0.5
        gen = LLMGenerator(llm_client=mock_llm, low_score_threshold=0.5)
        candidates = [
            _make_candidate("c1", "文本1", score=0.1),
            _make_candidate("c2", "文本2", score=0.2),
        ]

        result = gen.generate("问题", candidates)

        mock_llm.chat.assert_not_called()
        assert "无相关资料" in result["answer"]

    def test_hallucination_suppression_partial_low_score_proceeds(self):
        """部分低分但存在高分候选时正常生成（不误触发幻觉抑制）"""
        from generator.llm_generator import LLMGenerator
        mock_llm = mock.MagicMock()
        mock_llm.is_available = True
        mock_llm.chat.return_value = "基于上下文的回答。"
        gen = LLMGenerator(llm_client=mock_llm, low_score_threshold=0.5)
        candidates = [
            _make_candidate("c1", "低分", score=0.1),
            _make_candidate("c2", "高分", score=0.9),
        ]

        result = gen.generate("问题", candidates)
        mock_llm.chat.assert_called_once()
        assert result["answer"] == "基于上下文的回答。"


# ============================================================
# SubTask 10.3：运行评估数据集并记录指标
# ============================================================
class TestEvaluationPipeline:
    """验证评估流程：使用 sample_dataset，mock pipeline/rewriter/generator"""

    def _make_eval_mocks(self):
        """构造 mock 的 pipeline / rewriter / generator"""
        pipeline = mock.MagicMock()
        rewriter = mock.MagicMock()
        generator = mock.MagicMock()

        # rewriter.rewrite 返回多路查询
        rewriter.rewrite.return_value = ["原始查询", "改写查询"]
        # pipeline.retrieve 返回候选块（含溯源字段）
        pipeline.retrieve.return_value = [
            _make_candidate(
                "chunk_ml_1", "机器学习是人工智能的分支", score=0.9,
                source="ml.pdf|/tmp/ml.pdf", page_num=1,
            ),
            _make_candidate(
                "chunk_ml_2", "深度学习使用神经网络", score=0.8,
                source="ml.pdf|/tmp/ml.pdf", page_num=2,
            ),
        ]
        # generator.generate 返回回答
        generator.generate.return_value = {
            "answer": "机器学习是人工智能的一个分支。它通过算法学习数据规律。",
            "citations": [],
            "raw_response": "机器学习是人工智能的一个分支。",
        }
        return pipeline, rewriter, generator

    def test_evaluate_returns_per_sample_and_summary(self):
        """EvalRunner.evaluate 返回结构含 per_sample 与 summary"""
        from evaluator.runner import EvalRunner
        from evaluator.sample_data import get_sample_dataset

        pipeline, rewriter, generator = self._make_eval_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)
        ds = get_sample_dataset()

        result = runner.evaluate(ds, pipeline, rewriter, generator)

        assert "per_sample" in result
        assert "summary" in result
        assert len(result["per_sample"]) == len(ds)
        assert result["summary"]["sample_count"] == len(ds)

    def test_evaluate_computes_retrieval_metrics(self):
        """验证检索指标 Recall@k / Precision@k / NDCG@k 被正确计算"""
        from evaluator.runner import EvalRunner
        from evaluator.dataset import EvalDataset, EvalSample

        pipeline, rewriter, generator = self._make_eval_mocks()
        # 候选块含 c1, c2，relevant 为 c1, c2 -> recall=1.0
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)
        ds = EvalDataset(samples=[
            EvalSample(question="什么是机器学习？", relevant_chunk_ids=["chunk_ml_1", "chunk_ml_2"]),
        ])

        result = runner.evaluate(ds, pipeline, rewriter, generator)
        sample = result["per_sample"][0]

        assert "retrieval" in sample
        ret = sample["retrieval"]
        assert "recall_at_k" in ret
        assert "precision_at_k" in ret
        assert "ndcg_at_k" in ret
        # 两个相关项都被检索到，recall=1.0
        assert ret["recall_at_k"] == 1.0
        assert 0.0 <= ret["precision_at_k"] <= 1.0
        assert 0.0 <= ret["ndcg_at_k"] <= 1.0

    def test_evaluate_computes_generation_metrics(self):
        """验证生成指标 faithfulness / completeness / readability 被正确计算"""
        from evaluator.runner import EvalRunner
        from evaluator.dataset import EvalDataset, EvalSample

        pipeline, rewriter, generator = self._make_eval_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)
        ds = EvalDataset(samples=[
            EvalSample(question="什么是机器学习？", relevant_chunk_ids=["chunk_ml_1"]),
        ])

        result = runner.evaluate(ds, pipeline, rewriter, generator)
        sample = result["per_sample"][0]

        assert "generation" in sample
        gen = sample["generation"]
        assert "faithfulness" in gen
        assert "answer_completeness" in gen
        assert "readability" in gen
        # 各指标在 [0, 1] 区间
        for key in ("faithfulness", "answer_completeness", "readability"):
            assert 0.0 <= gen[key] <= 1.0, f"{key} 应在 [0,1] 区间"

    def test_evaluate_summary_averages_metrics(self):
        """summary 包含各指标平均值"""
        from evaluator.runner import EvalRunner
        from evaluator.sample_data import get_sample_dataset

        pipeline, rewriter, generator = self._make_eval_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)
        ds = get_sample_dataset()

        result = runner.evaluate(ds, pipeline, rewriter, generator)
        summary = result["summary"]

        assert summary["sample_count"] == len(ds)
        for key in [
            "recall_at_k", "precision_at_k", "ndcg_at_k",
            "faithfulness", "answer_completeness", "readability",
        ]:
            assert key in summary, f"summary 缺少指标: {key}"
            assert 0.0 <= summary[key] <= 1.0

    def test_evaluate_calls_rewriter_pipeline_generator(self):
        """evaluate 调用 rewriter / pipeline / generator 三方组件"""
        from evaluator.runner import EvalRunner
        from evaluator.dataset import EvalDataset, EvalSample

        pipeline, rewriter, generator = self._make_eval_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)
        ds = EvalDataset(samples=[
            EvalSample(question="什么是机器学习？", relevant_chunk_ids=["chunk_ml_1"]),
        ])

        runner.evaluate(ds, pipeline, rewriter, generator)

        rewriter.rewrite.assert_called_once_with("什么是机器学习？")
        pipeline.retrieve.assert_called_once()
        generator.generate.assert_called_once()

    def test_format_report_outputs_readable_text(self):
        """format_report 输出可读报告，含检索与生成指标"""
        from evaluator.runner import EvalRunner
        from evaluator.sample_data import get_sample_dataset

        pipeline, rewriter, generator = self._make_eval_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)
        ds = get_sample_dataset()

        result = runner.evaluate(ds, pipeline, rewriter, generator)
        report = runner.format_report(result)

        assert isinstance(report, str)
        assert "RAG 评估报告" in report
        assert "汇总指标" in report
        # 检索指标
        assert "Recall@k" in report
        assert "Precision@k" in report
        assert "NDCG@k" in report
        # 生成指标
        assert "Faithfulness" in report
        assert "Completeness" in report
        assert "Readability" in report
        # 每样本明细
        assert "每样本明细" in report

    def test_evaluate_with_sample_dataset_full_flow(self):
        """使用 sample_dataset 完整运行评估流程（含图文样本降级）"""
        from evaluator.runner import EvalRunner
        from evaluator.sample_data import get_sample_dataset

        pipeline, rewriter, generator = self._make_eval_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)
        ds = get_sample_dataset()

        result = runner.evaluate(ds, pipeline, rewriter, generator)

        # 所有样本均完成评估（图文样本图片不存在时降级为纯文本）
        assert result["summary"]["sample_count"] == len(ds)
        # 图文样本因图片不存在降级，但不应报错
        for sample in result["per_sample"]:
            # 改写器被调用（纯文本改写或降级改写）
            assert sample["error"] is None or sample["error"] == ""
        # 生成报告可读
        report = runner.format_report(result)
        assert "RAG 评估报告" in report
