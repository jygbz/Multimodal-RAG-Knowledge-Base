"""RAG 评估模块单元测试

覆盖：
  - 检索指标：recall_at_k / precision_at_k / ndcg_at_k / average_precision
    （含边界情况：空列表、全相关、全不相关）
  - 生成指标：faithfulness / answer_completeness / readability
    （验证返回 0-1 分数）
  - EvalDataset：JSON 加载/保存、添加样本、迭代、__len__
  - get_sample_dataset：返回非空数据集
  - EvalRunner：mock pipeline/rewriter/generator，验证评估流程与报告格式
"""
import json
import os
from unittest import mock

import pytest

from utils import RAGError
from evaluator.metrics import (
    recall_at_k,
    precision_at_k,
    ndcg_at_k,
    average_precision,
    faithfulness,
    answer_completeness,
    readability,
)
from evaluator.dataset import EvalSample, EvalDataset
from evaluator.sample_data import get_sample_dataset
from evaluator.runner import EvalRunner


# ============================================================
# 检索指标测试
# ============================================================
class TestRecallAtK:
    """测试 recall_at_k"""

    def test_perfect_recall(self):
        """所有相关项都在前 k 条中"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c1", "c2"]
        assert recall_at_k(retrieved, relevant, k=3) == 1.0

    def test_partial_recall(self):
        """部分相关项被检索到"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c1", "c4"]
        assert recall_at_k(retrieved, relevant, k=3) == 0.5

    def test_no_hit(self):
        """无任何相关项被检索到"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c4"]
        assert recall_at_k(retrieved, relevant, k=3) == 0.0

    def test_k_limits_results(self):
        """k 截断：相关项在 k 之外不计入"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c3"]
        assert recall_at_k(retrieved, relevant, k=2) == 0.0
        assert recall_at_k(retrieved, relevant, k=3) == 1.0

    def test_empty_relevant_returns_zero(self):
        """relevant_ids 为空返回 0.0"""
        assert recall_at_k(["c1"], [], k=3) == 0.0

    def test_empty_retrieved_returns_zero(self):
        """retrieved_ids 为空返回 0.0"""
        assert recall_at_k([], ["c1"], k=3) == 0.0

    def test_k_zero_returns_zero(self):
        """k=0 返回 0.0"""
        assert recall_at_k(["c1"], ["c1"], k=0) == 0.0

    def test_k_larger_than_retrieved(self):
        """k 大于 retrieved 长度时正常计算"""
        retrieved = ["c1", "c2"]
        relevant = ["c1", "c2"]
        assert recall_at_k(retrieved, relevant, k=10) == 1.0


class TestPrecisionAtK:
    """测试 precision_at_k"""

    def test_perfect_precision(self):
        """前 k 条全部相关"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c1", "c2", "c3"]
        assert precision_at_k(retrieved, relevant, k=3) == 1.0

    def test_partial_precision(self):
        """前 k 条部分相关"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c1"]
        assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 3)

    def test_no_hit(self):
        """前 k 条无相关项"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c4"]
        assert precision_at_k(retrieved, relevant, k=3) == 0.0

    def test_k_limits_results(self):
        """k 截断：仅计算前 k 条"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c1", "c3"]
        assert precision_at_k(retrieved, relevant, k=1) == 1.0
        assert precision_at_k(retrieved, relevant, k=2) == 0.5
        assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)

    def test_empty_retrieved_returns_zero(self):
        """retrieved_ids 为空返回 0.0"""
        assert precision_at_k([], ["c1"], k=3) == 0.0

    def test_k_zero_returns_zero(self):
        """k=0 返回 0.0"""
        assert precision_at_k(["c1"], ["c1"], k=0) == 0.0

    def test_k_larger_than_retrieved(self):
        """k 大于 retrieved 长度时按 k 计算"""
        retrieved = ["c1"]
        relevant = ["c1"]
        # hit=1, k=5 → 1/5
        assert precision_at_k(retrieved, relevant, k=5) == pytest.approx(1 / 5)


class TestNdcgAtK:
    """测试 ndcg_at_k"""

    def test_perfect_order(self):
        """相关项排在最前，NDCG=1.0"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c1", "c2"]
        assert ndcg_at_k(retrieved, relevant, k=3) == 1.0

    def test_relevant_at_top(self):
        """单个相关项排第一，NDCG=1.0"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c1"]
        assert ndcg_at_k(retrieved, relevant, k=3) == 1.0

    def test_relevant_at_bottom(self):
        """相关项排最后，NDCG < 1.0"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c3"]
        # DCG = 1/log2(4) = 0.5
        # IDCG = 1/log2(2) = 1.0
        # NDCG = 0.5
        assert ndcg_at_k(retrieved, relevant, k=3) == pytest.approx(0.5)

    def test_no_hit_returns_zero(self):
        """无相关项命中返回 0.0"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c4"]
        assert ndcg_at_k(retrieved, relevant, k=3) == 0.0

    def test_empty_relevant_returns_zero(self):
        """relevant_ids 为空返回 0.0"""
        assert ndcg_at_k(["c1"], [], k=3) == 0.0

    def test_empty_retrieved_returns_zero(self):
        """retrieved_ids 为空返回 0.0"""
        assert ndcg_at_k([], ["c1"], k=3) == 0.0

    def test_k_zero_returns_zero(self):
        """k=0 返回 0.0"""
        assert ndcg_at_k(["c1"], ["c1"], k=0) == 0.0

    def test_k_limits_results(self):
        """k 截断：相关项在 k 之外不计入"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c3"]
        # k=2 时 c3 在截断外，NDCG=0
        assert ndcg_at_k(retrieved, relevant, k=2) == 0.0
        # k=3 时 c3 在第 3 位
        assert ndcg_at_k(retrieved, relevant, k=3) == pytest.approx(0.5)

    def test_multiple_relevant_order_matters(self):
        """多个相关项时排序影响 NDCG"""
        # 相关项排在前面的 NDCG 更高
        relevant = ["a", "b"]
        good_order = ["a", "b", "c", "d"]
        bad_order = ["c", "d", "a", "b"]
        good_ndcg = ndcg_at_k(good_order, relevant, k=4)
        bad_ndcg = ndcg_at_k(bad_order, relevant, k=4)
        assert good_ndcg == 1.0
        assert bad_ndcg < good_ndcg
        assert bad_ndcg > 0.0


class TestAveragePrecision:
    """测试 average_precision"""

    def test_perfect_order(self):
        """所有相关项排在最前，AP=1.0"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c1", "c2"]
        # i=1: hit, P@1=1.0
        # i=2: hit, P@2=1.0
        # AP = (1.0 + 1.0) / 2 = 1.0
        assert average_precision(retrieved, relevant) == 1.0

    def test_relevant_at_end(self):
        """相关项排在最后"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c3"]
        # i=3: hit, P@3=1/3
        # AP = (1/3) / 1 = 1/3
        assert average_precision(retrieved, relevant) == pytest.approx(1 / 3)

    def test_no_hit_returns_zero(self):
        """无相关项命中返回 0.0"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c4"]
        assert average_precision(retrieved, relevant) == 0.0

    def test_mixed_order(self):
        """混合排序的 AP 计算"""
        retrieved = ["c3", "c2", "c1"]
        relevant = ["c1", "c2"]
        # i=1: c3 miss
        # i=2: c2 hit, P@2 = 1/2
        # i=3: c1 hit, P@3 = 2/3
        # AP = (0.5 + 2/3) / 2 = (1/2 + 2/3) / 2 = (3/6 + 4/6) / 2 = (7/6) / 2 = 7/12
        assert average_precision(retrieved, relevant) == pytest.approx(7 / 12)

    def test_empty_relevant_returns_zero(self):
        """relevant_ids 为空返回 0.0"""
        assert average_precision(["c1"], []) == 0.0

    def test_empty_retrieved_returns_zero(self):
        """retrieved_ids 为空返回 0.0"""
        assert average_precision([], ["c1"]) == 0.0

    def test_all_relevant(self):
        """全部为相关项"""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c1", "c2", "c3"]
        # i=1: P@1=1, i=2: P@2=1, i=3: P@3=1
        # AP = (1+1+1)/3 = 1.0
        assert average_precision(retrieved, relevant) == 1.0


# ============================================================
# 生成指标测试
# ============================================================
class TestFaithfulness:
    """测试 faithfulness"""

    def test_returns_zero_to_one(self):
        """返回 [0, 1] 区间分数"""
        answer = "机器学习是人工智能的一个分支。"
        context = "机器学习是人工智能的一个分支，通过算法学习数据规律。"
        score = faithfulness(answer, context)
        assert 0.0 <= score <= 1.0

    def test_full_coverage(self):
        """回答内容词全部在上下文中，分数较高"""
        answer = "机器学习是人工智能的分支"
        context = "机器学习是人工智能的分支，通过算法学习数据规律。"
        # 关键内容词：机/器/学/习/是/人/工/智/能/分/支 都在 context 中
        score = faithfulness(answer, context)
        assert score == 1.0

    def test_empty_answer_returns_zero(self):
        """空回答返回 0.0"""
        assert faithfulness("", "some context") == 0.0
        assert faithfulness("   ", "some context") == 0.0

    def test_empty_context_returns_zero(self):
        """空上下文返回 0.0"""
        assert faithfulness("some answer", "") == 0.0
        assert faithfulness("some answer", "   ") == 0.0

    def test_partial_coverage(self):
        """部分覆盖时分数在 (0, 1)"""
        answer = "机器学习和深度学习都是人工智能技术，Python 是常用语言"
        context = "机器学习是人工智能的一个分支"
        # answer 含 "深度/Python/语言" 等不在 context 中
        score = faithfulness(answer, context)
        assert 0.0 < score < 1.0

    def test_no_overlap_returns_zero(self):
        """无重叠返回 0.0"""
        answer = "ABCDEFGH"
        context = "中文上下文无英文内容"
        score = faithfulness(answer, context)
        assert score == 0.0


class TestAnswerCompleteness:
    """测试 answer_completeness"""

    def test_returns_zero_to_one(self):
        """返回 [0, 1] 区间分数"""
        answer = "机器学习是人工智能的一个分支，通过算法学习数据规律。"
        question = "什么是机器学习？"
        score = answer_completeness(answer, question)
        assert 0.0 <= score <= 1.0

    def test_empty_answer_returns_zero(self):
        """空回答返回 0.0"""
        assert answer_completeness("", "什么是机器学习？") == 0.0
        assert answer_completeness("   ", "什么是机器学习？") == 0.0

    def test_long_answer_high_score(self):
        """长回答且覆盖问题关键实体，分数较高"""
        answer = (
            "机器学习是人工智能的一个分支，通过算法让计算机从数据中"
            "学习规律并做出预测或决策。它包括监督学习、无监督学习等。"
        )
        question = "什么是机器学习？"
        score = answer_completeness(answer, question)
        assert score > 0.5

    def test_short_answer_lower_score(self):
        """过短回答分数较低"""
        answer = "是。"
        question = "什么是机器学习？"
        score = answer_completeness(answer, question)
        assert score < 0.6

    def test_empty_question_uses_length_only(self):
        """问题为空时仅按长度打分"""
        answer = "这是一个足够长的回答，用于测试长度打分。"
        score = answer_completeness(answer, "")
        # 仅长度打分，长度饱和后为 1.0
        assert 0.0 <= score <= 1.0


class TestReadability:
    """测试 readability"""

    def test_returns_zero_to_one(self):
        """返回 [0, 1] 区间分数"""
        answer = "机器学习是人工智能的一个分支。它通过算法学习数据规律。"
        score = readability(answer)
        assert 0.0 <= score <= 1.0

    def test_empty_answer_returns_zero(self):
        """空回答返回 0.0"""
        assert readability("") == 0.0
        assert readability("   ") == 0.0

    def test_well_formed_answer_high_score(self):
        """格式良好的回答分数较高"""
        answer = (
            "机器学习是人工智能的一个分支。"
            "它通过算法让计算机从数据中学习规律。"
            "常见的应用包括图像识别和自然语言处理。"
        )
        score = readability(answer)
        assert score > 0.7

    def test_no_punctuation_lower_score(self):
        """无标点的回答分数较低"""
        answer = "机器学习是人工智能的一个分支它通过算法学习数据规律"
        score_no_punct = readability(answer)
        answer_with_punct = "机器学习是人工智能的一个分支。它通过算法学习数据规律。"
        score_with_punct = readability(answer_with_punct)
        # 有标点的可读性应不低于无标点的
        assert score_with_punct >= score_no_punct

    def test_single_sentence(self):
        """单句回答正常计算"""
        answer = "这是一个完整的句子。"
        score = readability(answer)
        assert 0.0 <= score <= 1.0


# ============================================================
# EvalSample / EvalDataset 测试
# ============================================================
class TestEvalSample:
    """测试 EvalSample"""

    def test_construct_with_required_fields(self):
        """仅必填字段构造"""
        sample = EvalSample(question="什么是 RAG？")
        assert sample.question == "什么是 RAG？"
        assert sample.relevant_chunk_ids == []
        assert sample.expected_answer is None
        assert sample.image is None

    def test_construct_with_all_fields(self):
        """全字段构造"""
        sample = EvalSample(
            question="什么是 RAG？",
            relevant_chunk_ids=["c1", "c2"],
            expected_answer="RAG 是检索增强生成。",
            image="data/test.png",
        )
        assert sample.question == "什么是 RAG？"
        assert sample.relevant_chunk_ids == ["c1", "c2"]
        assert sample.expected_answer == "RAG 是检索增强生成。"
        assert sample.image == "data/test.png"

    def test_to_dict(self):
        """to_dict 返回完整字典"""
        sample = EvalSample(
            question="问题",
            relevant_chunk_ids=["c1"],
            expected_answer="答案",
            image="img.png",
        )
        d = sample.to_dict()
        assert d["question"] == "问题"
        assert d["relevant_chunk_ids"] == ["c1"]
        assert d["expected_answer"] == "答案"
        assert d["image"] == "img.png"

    def test_from_dict_valid(self):
        """from_dict 合法数据"""
        data = {
            "question": "问题",
            "relevant_chunk_ids": ["c1", "c2"],
            "expected_answer": "答案",
            "image": "img.png",
        }
        sample = EvalSample.from_dict(data)
        assert sample.question == "问题"
        assert sample.relevant_chunk_ids == ["c1", "c2"]

    def test_from_dict_missing_question_raises(self):
        """from_dict 缺少 question 抛 RAGError"""
        with pytest.raises(RAGError):
            EvalSample.from_dict({"relevant_chunk_ids": ["c1"]})

    def test_from_dict_empty_question_raises(self):
        """from_dict question 为空抛 RAGError"""
        with pytest.raises(RAGError):
            EvalSample.from_dict({"question": ""})

    def test_from_dict_non_dict_raises(self):
        """from_dict 非 dict 抛 RAGError"""
        with pytest.raises(RAGError):
            EvalSample.from_dict("not a dict")


class TestEvalDataset:
    """测试 EvalDataset"""

    def test_init_empty(self):
        """空初始化"""
        ds = EvalDataset()
        assert len(ds) == 0
        assert ds.samples == []

    def test_init_with_samples(self):
        """带样本初始化"""
        samples = [EvalSample(question="q1"), EvalSample(question="q2")]
        ds = EvalDataset(samples=samples)
        assert len(ds) == 2

    def test_add_sample(self):
        """添加样本"""
        ds = EvalDataset()
        ds.add_sample(EvalSample(question="q1"))
        ds.add_sample(EvalSample(question="q2"))
        assert len(ds) == 2

    def test_add_sample_invalid_type_raises(self):
        """添加非 EvalSample 抛 RAGError"""
        ds = EvalDataset()
        with pytest.raises(RAGError):
            ds.add_sample("not a sample")

    def test_samples_returns_copy(self):
        """samples 属性返回副本，外部修改不影响内部"""
        ds = EvalDataset(samples=[EvalSample(question="q1")])
        s = ds.samples
        s.append(EvalSample(question="q2"))
        # 内部不受影响
        assert len(ds) == 1

    def test_iter(self):
        """__iter__ 迭代所有样本"""
        samples = [EvalSample(question=f"q{i}") for i in range(3)]
        ds = EvalDataset(samples=samples)
        questions = [s.question for s in ds]
        assert questions == ["q0", "q1", "q2"]

    def test_getitem(self):
        """__getitem__ 按索引访问"""
        samples = [EvalSample(question="q1"), EvalSample(question="q2")]
        ds = EvalDataset(samples=samples)
        assert ds[0].question == "q1"
        assert ds[1].question == "q2"

    def test_save_and_load_json_roundtrip(self, tmp_path):
        """JSON 保存/加载往返一致"""
        ds = EvalDataset(samples=[
            EvalSample(
                question="什么是机器学习？",
                relevant_chunk_ids=["c1", "c2"],
                expected_answer="机器学习是 AI 的分支。",
                image=None,
            ),
            EvalSample(
                question="图中的网络结构是什么？",
                relevant_chunk_ids=["c3"],
                expected_answer=None,
                image="data/net.png",
            ),
        ])
        json_path = tmp_path / "eval.json"
        ds.save_to_json(str(json_path))

        # 文件存在
        assert json_path.exists()

        # 加载并验证
        loaded = EvalDataset.load_from_json(str(json_path))
        assert len(loaded) == 2
        assert loaded[0].question == "什么是机器学习？"
        assert loaded[0].relevant_chunk_ids == ["c1", "c2"]
        assert loaded[0].expected_answer == "机器学习是 AI 的分支。"
        assert loaded[1].image == "data/net.png"

    def test_load_from_json_nonexistent_raises(self, tmp_path):
        """加载不存在的文件抛 RAGError"""
        with pytest.raises(RAGError):
            EvalDataset.load_from_json(str(tmp_path / "nonexistent.json"))

    def test_load_from_json_invalid_json_raises(self, tmp_path):
        """加载非法 JSON 抛 RAGError"""
        bad_path = tmp_path / "bad.json"
        bad_path.write_text("not a json", encoding="utf-8")
        with pytest.raises(RAGError):
            EvalDataset.load_from_json(str(bad_path))

    def test_load_from_json_skips_invalid_samples(self, tmp_path):
        """加载时跳过非法样本（缺 question）"""
        data = {
            "samples": [
                {"question": "合法问题", "relevant_chunk_ids": ["c1"]},
                {"relevant_chunk_ids": ["c2"]},  # 缺 question
                {"question": "另一个合法问题"},
            ]
        }
        json_path = tmp_path / "mixed.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

        ds = EvalDataset.load_from_json(str(json_path))
        # 跳过非法样本，保留 2 个
        assert len(ds) == 2
        assert ds[0].question == "合法问题"
        assert ds[1].question == "另一个合法问题"

    def test_save_to_json_creates_parent_dir(self, tmp_path):
        """保存时自动创建父目录"""
        ds = EvalDataset(samples=[EvalSample(question="q1")])
        nested_path = tmp_path / "nested" / "sub" / "eval.json"
        ds.save_to_json(str(nested_path))
        assert nested_path.exists()


# ============================================================
# get_sample_dataset 测试
# ============================================================
class TestGetSampleDataset:
    """测试 get_sample_dataset"""

    def test_returns_non_empty_dataset(self):
        """返回非空数据集"""
        ds = get_sample_dataset()
        assert isinstance(ds, EvalDataset)
        assert len(ds) > 0

    def test_contains_text_and_image_samples(self):
        """包含纯文本与图文样本"""
        ds = get_sample_dataset()
        has_text_only = any(s.image is None for s in ds)
        has_image = any(s.image is not None for s in ds)
        assert has_text_only, "应包含纯文本样本"
        assert has_image, "应包含图文样本"

    def test_all_samples_have_required_fields(self):
        """所有样本有 question 与 relevant_chunk_ids"""
        ds = get_sample_dataset()
        for s in ds:
            assert s.question, "question 不能为空"
            assert isinstance(s.relevant_chunk_ids, list)
            assert len(s.relevant_chunk_ids) > 0, "relevant_chunk_ids 不能为空"

    def test_sample_count_in_expected_range(self):
        """样本数在 3-5 之间"""
        ds = get_sample_dataset()
        assert 3 <= len(ds) <= 5


# ============================================================
# EvalRunner 测试
# ============================================================
class TestEvalRunner:
    """测试 EvalRunner"""

    def _make_mocks(self):
        """构造 mock 的 pipeline / rewriter / generator"""
        pipeline = mock.MagicMock()
        rewriter = mock.MagicMock()
        generator = mock.MagicMock()

        # rewriter.rewrite 返回查询列表
        rewriter.rewrite.return_value = ["原始查询", "改写查询"]
        # pipeline.retrieve 返回候选块
        pipeline.retrieve.return_value = [
            {"chunk_id": "c1", "text": "机器学习是 AI 的分支", "score": 0.9},
            {"chunk_id": "c2", "text": "深度学习是机器学习的子集", "score": 0.8},
        ]
        # generator.generate 返回回答
        generator.generate.return_value = {
            "answer": "机器学习是人工智能的一个分支。它通过算法学习数据规律。",
            "citations": [],
            "raw_response": "机器学习是人工智能的一个分支。",
        }
        return pipeline, rewriter, generator

    def test_evaluate_returns_per_sample_and_summary(self):
        """evaluate 返回 per_sample 与 summary"""
        pipeline, rewriter, generator = self._make_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)

        ds = EvalDataset(samples=[
            EvalSample(
                question="什么是机器学习？",
                relevant_chunk_ids=["c1", "c2"],
            ),
        ])
        result = runner.evaluate(ds, pipeline, rewriter, generator)

        assert "per_sample" in result
        assert "summary" in result
        assert len(result["per_sample"]) == 1
        assert result["summary"]["sample_count"] == 1

    def test_evaluate_computes_retrieval_metrics(self):
        """evaluate 计算检索指标"""
        pipeline, rewriter, generator = self._make_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)

        ds = EvalDataset(samples=[
            EvalSample(
                question="什么是机器学习？",
                relevant_chunk_ids=["c1", "c2"],
            ),
        ])
        result = runner.evaluate(ds, pipeline, rewriter, generator)

        sample = result["per_sample"][0]
        assert "retrieval" in sample
        assert "recall_at_k" in sample["retrieval"]
        assert "precision_at_k" in sample["retrieval"]
        assert "ndcg_at_k" in sample["retrieval"]
        # c1, c2 都被检索到，recall=1.0
        assert sample["retrieval"]["recall_at_k"] == 1.0

    def test_evaluate_computes_generation_metrics(self):
        """evaluate 计算生成指标"""
        pipeline, rewriter, generator = self._make_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)

        ds = EvalDataset(samples=[
            EvalSample(
                question="什么是机器学习？",
                relevant_chunk_ids=["c1"],
            ),
        ])
        result = runner.evaluate(ds, pipeline, rewriter, generator)

        sample = result["per_sample"][0]
        assert "generation" in sample
        gen = sample["generation"]
        assert "faithfulness" in gen
        assert "answer_completeness" in gen
        assert "readability" in gen
        assert 0.0 <= gen["faithfulness"] <= 1.0
        assert 0.0 <= gen["answer_completeness"] <= 1.0
        assert 0.0 <= gen["readability"] <= 1.0

    def test_evaluate_summary_averages_metrics(self):
        """summary 包含各指标平均值"""
        pipeline, rewriter, generator = self._make_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)

        ds = EvalDataset(samples=[
            EvalSample(question="q1", relevant_chunk_ids=["c1"]),
            EvalSample(question="q2", relevant_chunk_ids=["c1", "c2"]),
        ])
        result = runner.evaluate(ds, pipeline, rewriter, generator)

        summary = result["summary"]
        assert summary["sample_count"] == 2
        for key in [
            "recall_at_k", "precision_at_k", "ndcg_at_k",
            "faithfulness", "answer_completeness", "readability",
        ]:
            assert key in summary
            assert 0.0 <= summary[key] <= 1.0

    def test_evaluate_calls_rewriter_and_pipeline_and_generator(self):
        """evaluate 调用 rewriter / pipeline / generator"""
        pipeline, rewriter, generator = self._make_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)

        ds = EvalDataset(samples=[
            EvalSample(question="什么是机器学习？", relevant_chunk_ids=["c1"]),
        ])
        runner.evaluate(ds, pipeline, rewriter, generator)

        rewriter.rewrite.assert_called_once_with("什么是机器学习？")
        pipeline.retrieve.assert_called_once()
        # 验证 retrieve 参数
        call_kwargs = pipeline.retrieve.call_args
        assert call_kwargs[1]["top_k_recall"] == 50
        assert call_kwargs[1]["top_k_rerank"] == 10
        generator.generate.assert_called_once()

    def test_evaluate_sample_error_does_not_break_flow(self):
        """单样本评估失败不中断整体流程"""
        pipeline, rewriter, generator = self._make_mocks()
        # 第一个样本检索抛异常
        pipeline.retrieve.side_effect = [
            RAGError("检索失败"),
            [
                {"chunk_id": "c1", "text": "机器学习", "score": 0.9},
            ],
        ]
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)

        ds = EvalDataset(samples=[
            EvalSample(question="q1", relevant_chunk_ids=["c1"]),
            EvalSample(question="q2", relevant_chunk_ids=["c1"]),
        ])
        result = runner.evaluate(ds, pipeline, rewriter, generator)

        assert len(result["per_sample"]) == 2
        # 第一个样本有错误记录
        assert result["per_sample"][0]["error"] is not None
        assert result["per_sample"][1]["error"] is None
        # summary 仍计算
        assert result["summary"]["sample_count"] == 2
        assert result["summary"]["error_count"] == 1

    def test_evaluate_image_sample_falls_back_to_text(self):
        """图文样本图片不存在时降级为纯文本改写"""
        pipeline, rewriter, generator = self._make_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)

        ds = EvalDataset(samples=[
            EvalSample(
                question="图中是什么？",
                relevant_chunk_ids=["c1"],
                image="nonexistent.png",
            ),
        ])
        result = runner.evaluate(ds, pipeline, rewriter, generator)

        # 图片不存在，降级为纯文本改写
        rewriter.rewrite.assert_called_once_with("图中是什么？")
        rewriter.rewrite_with_image.assert_not_called()
        # 仍正常完成评估
        assert result["per_sample"][0]["error"] is None

    def test_evaluate_image_sample_with_existing_file(self, tmp_path):
        """图文样本图片存在时调用 rewrite_with_image"""
        # 创建临时图片文件
        img_path = tmp_path / "test.png"
        img_path.write_bytes(b"fake image bytes")

        pipeline, rewriter, generator = self._make_mocks()
        rewriter.rewrite_with_image.return_value = {
            "text_queries": ["图中是什么？", "OCR 文本"],
            "image_vector": [0.1] * 768,
        }
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)

        ds = EvalDataset(samples=[
            EvalSample(
                question="图中是什么？",
                relevant_chunk_ids=["c1"],
                image=str(img_path),
            ),
        ])
        result = runner.evaluate(ds, pipeline, rewriter, generator)

        rewriter.rewrite_with_image.assert_called_once()
        # retrieve 收到 image_vector
        call_kwargs = pipeline.retrieve.call_args
        assert call_kwargs[1]["image_vector"] == [0.1] * 768
        assert result["per_sample"][0]["error"] is None

    def test_format_report_returns_readable_text(self):
        """format_report 返回可读文本"""
        pipeline, rewriter, generator = self._make_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)

        ds = EvalDataset(samples=[
            EvalSample(question="什么是机器学习？", relevant_chunk_ids=["c1"]),
        ])
        result = runner.evaluate(ds, pipeline, rewriter, generator)
        report = runner.format_report(result)

        assert isinstance(report, str)
        assert "RAG 评估报告" in report
        assert "汇总指标" in report
        assert "Recall@k" in report
        assert "Precision@k" in report
        assert "NDCG@k" in report
        assert "Faithfulness" in report
        assert "每样本明细" in report

    def test_format_report_handles_empty_result(self):
        """format_report 处理空结果"""
        runner = EvalRunner()
        empty_result = {"per_sample": [], "summary": {"sample_count": 0}}
        report = runner.format_report(empty_result)
        assert "RAG 评估报告" in report
        assert "样本总数: 0" in report

    def test_evaluate_with_sample_dataset(self):
        """使用 sample_dataset 评估流程完整运行"""
        pipeline, rewriter, generator = self._make_mocks()
        runner = EvalRunner(top_k_recall=50, top_k_rerank=10)

        ds = get_sample_dataset()
        result = runner.evaluate(ds, pipeline, rewriter, generator)

        assert result["summary"]["sample_count"] == len(ds)
        assert len(result["per_sample"]) == len(ds)
        # 生成报告
        report = runner.format_report(result)
        assert "RAG 评估报告" in report


# ============================================================
# 模块导出测试
# ============================================================
class TestModuleExports:
    """测试模块导出"""

    def test_all_exports_available(self):
        """__all__ 中的符号均可导入"""
        import evaluator
        for name in evaluator.__all__:
            assert hasattr(evaluator, name), f"evaluator 缺少导出: {name}"

    def test_import_from_evaluator(self):
        """从 evaluator 包导入主要符号"""
        from evaluator import (
            recall_at_k,
            precision_at_k,
            ndcg_at_k,
            average_precision,
            faithfulness,
            answer_completeness,
            readability,
            EvalSample,
            EvalDataset,
            get_sample_dataset,
            EvalRunner,
        )
        # 全部可调用/构造
        assert callable(recall_at_k)
        assert callable(precision_at_k)
        assert callable(ndcg_at_k)
        assert callable(average_precision)
        assert callable(faithfulness)
        assert callable(answer_completeness)
        assert callable(readability)
        assert callable(get_sample_dataset)
        assert EvalSample(question="q").question == "q"
        # EvalDataset 可构造（空对象因 __len__=0 布尔为 False，用 is not None 判断）
        assert EvalDataset() is not None
        assert EvalRunner() is not None
