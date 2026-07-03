"""全局配置模块

使用 dataclass 定义配置项，提供默认值，支持通过环境变量覆盖关键项（如 LLM API key）。
所有路径基于 BASE_DIR 推导，便于项目迁移。
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# 自动加载项目根目录下的 .env 文件（缺失时静默跳过，不影响默认配置）
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    # python-dotenv 未安装时退化为直接读取系统环境变量
    pass


# ---------- 项目路径配置 ----------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
UPLOAD_DIR: Path = DATA_DIR / "uploads"
LOG_DIR: Path = BASE_DIR / "logs"

# 自动创建必要目录（避免运行时缺失）
for _dir in (DATA_DIR, UPLOAD_DIR, LOG_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


@dataclass
class TextEmbeddingConfig:
    """文本 Embedding 模型配置（bge-large-zh-v1.5）

    支持通过环境变量 TEXT_EMBEDDING_MODEL_PATH 覆盖本地模型路径，避免联网下载超时。
    """
    model_name: str = "bge-large-zh-v1.5"
    model_path: str = field(default_factory=lambda: os.getenv(
        "TEXT_EMBEDDING_MODEL_PATH", "BAAI/bge-large-zh-v1.5"
    ))
    dimension: int = 1024
    normalize_embeddings: bool = True


@dataclass
class MultimodalEmbeddingConfig:
    """多模态 Embedding 模型配置（CLIP-ViT-L-14）

    支持通过环境变量 MULTIMODAL_EMBEDDING_MODEL_PATH 覆盖本地模型路径。
    """
    model_name: str = "CLIP-ViT-L-14"
    model_path: str = field(default_factory=lambda: os.getenv(
        "MULTIMODAL_EMBEDDING_MODEL_PATH", "laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K"
    ))
    dimension: int = 768


@dataclass
class RerankConfig:
    """Rerank 模型配置（bge-reranker-v2-large）

    支持通过环境变量 RERANK_MODEL_PATH 覆盖本地模型路径，避免联网下载超时。
    """
    model_name: str = "bge-reranker-v2-large"
    model_path: str = field(default_factory=lambda: os.getenv(
        "RERANK_MODEL_PATH", "BAAI/bge-reranker-v2-large"
    ))


@dataclass
class OCRConfig:
    """OCR 配置（使用 paddleocr，语言 ch）"""
    use_paddleocr: bool = True
    lang: str = "ch"
    use_gpu: bool = False
    # 备选 OCR 方案
    easyocr_lang: list = field(default_factory=lambda: ["ch_sim", "en"])


@dataclass
class VectorDBConfig:
    """向量库配置（chroma / milvus 可切换）"""
    type: str = "chroma"  # 可选：chroma / milvus
    # chroma 配置
    chroma_persist_dir: str = str(DATA_DIR / "chroma_db")
    chroma_collection_name: str = "multimodal_rag"
    # milvus 配置
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection_name: str = "multimodal_rag"


@dataclass
class KeywordDBConfig:
    """关键词库配置（whoosh / elasticsearch 可切换）"""
    type: str = "whoosh"  # 可选：whoosh / elasticsearch
    # whoosh 配置
    whoosh_index_dir: str = str(DATA_DIR / "whoosh_index")
    # elasticsearch 配置
    es_host: str = "localhost"
    es_port: int = 9200
    es_index_name: str = "multimodal_rag"


@dataclass
class LLMConfig:
    """LLM 配置（provider 支持 qwen/deepseek/glm）

    支持通过环境变量覆盖：
      - LLM_PROVIDER
      - LLM_API_KEY
      - LLM_BASE_URL
      - LLM_MODEL_NAME
      - LLM_TEMPERATURE
    """
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "qwen"))
    api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    base_url: str = field(default_factory=lambda: os.getenv(
        "LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    ))
    model_name: str = field(default_factory=lambda: os.getenv("LLM_MODEL_NAME", "qwen-plus"))
    temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.7")))


@dataclass
class RetrieveConfig:
    """检索配置"""
    top_k_recall: int = 50  # 召回阶段返回数量
    top_k_rerank: int = 10  # Rerank 后返回数量
    chunk_size: int = 512  # 分块大小（token 数）
    chunk_overlap: int = 100  # 分块重叠（token 数）


@dataclass
class LogConfig:
    """日志配置"""
    level: str = "INFO"
    log_dir: str = str(LOG_DIR)
    # 日志文件名
    log_file: str = "rag.log"
    # 单个日志文件最大大小（字节）
    max_bytes: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5


@dataclass
class Settings:
    """项目全局配置聚合"""
    # 路径
    base_dir: Path = BASE_DIR
    data_dir: Path = DATA_DIR
    upload_dir: Path = UPLOAD_DIR
    log_dir: Path = LOG_DIR

    # 子配置
    text_embedding: TextEmbeddingConfig = field(default_factory=TextEmbeddingConfig)
    multimodal_embedding: MultimodalEmbeddingConfig = field(default_factory=MultimodalEmbeddingConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    vector_db: VectorDBConfig = field(default_factory=VectorDBConfig)
    keyword_db: KeywordDBConfig = field(default_factory=KeywordDBConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    retrieve: RetrieveConfig = field(default_factory=RetrieveConfig)
    log: LogConfig = field(default_factory=LogConfig)


# 全局配置单例
settings = Settings()


def get_settings() -> Settings:
    """获取全局配置单例"""
    return settings
