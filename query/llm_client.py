"""LLM 客户端模块

封装 OpenAI 兼容 API 调用（支持 Qwen/DeepSeek/GLM，均兼容 OpenAI 格式）。
使用 httpx 发送请求，httpx 懒加载，依赖缺失或 API 不可用时抛 RetrieveError。
"""
from typing import List, Optional

from utils import get_logger, RetrieveError

logger = get_logger(__name__)


class LLMClient:
    """OpenAI 兼容 API 的 LLM 客户端

    从 config 读取 provider/api_key/base_url/model_name/temperature。
    httpx 懒加载，依赖缺失时 is_available 为 False，chat 抛 RetrieveError。

    Args:
        api_key: API 密钥，默认从 config 读取
        base_url: API 基础地址，默认从 config 读取
        model_name: 模型名称，默认从 config 读取
        provider: 提供商（qwen/deepseek/glm），默认从 config 读取
        temperature: 采样温度，默认从 config 读取
        timeout: 请求超时时间（秒）
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        provider: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout: float = 30.0,
    ) -> None:
        # 延迟读取 config，避免 config 不可用时整体 import 失败
        try:
            from config import settings
            _llm = settings.llm
        except Exception:
            _llm = None

        self.provider = provider or (_llm.provider if _llm else "qwen")
        self.api_key = api_key if api_key is not None else (_llm.api_key if _llm else "")
        self.base_url = base_url if base_url is not None else (_llm.base_url if _llm else "")
        self.model_name = model_name or (_llm.model_name if _llm else "")
        self.temperature = temperature if temperature is not None else (
            _llm.temperature if _llm else 0.7
        )
        self.timeout = timeout
        # httpx 是否可用（懒检测）
        self._httpx_available = self._check_httpx()

    # ------------------------------------------------------------------
    # 依赖可用性检查
    # ------------------------------------------------------------------
    @staticmethod
    def _check_httpx() -> bool:
        """检查 httpx 是否可用"""
        try:
            import httpx  # noqa: F401
            return True
        except ImportError:
            logger.warning("httpx 未安装，LLM API 调用功能不可用")
            return False

    @property
    def is_available(self) -> bool:
        """客户端是否可用（httpx 已安装且 api_key、base_url 已配置）"""
        return self._httpx_available and bool(self.api_key) and bool(self.base_url)

    # ------------------------------------------------------------------
    # chat 接口
    # ------------------------------------------------------------------
    def chat(self, messages: List[dict], **kwargs) -> str:
        """调用 OpenAI 兼容 chat completions 接口

        Args:
            messages: OpenAI 格式消息列表，如 [{"role": "user", "content": "..."}]
            **kwargs: 额外请求参数（如 temperature、max_tokens、model 等）

        Returns:
            LLM 回复文本

        Raises:
            RetrieveError: httpx 缺失、api_key/base_url 未配置或 API 调用失败
        """
        if not self._httpx_available:
            raise RetrieveError("httpx 未安装，无法调用 LLM API")
        if not self.api_key:
            raise RetrieveError("LLM api_key 未配置")
        if not self.base_url:
            raise RetrieveError("LLM base_url 未配置")

        import httpx

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": kwargs.pop("model", self.model_name),
            "messages": messages,
            "temperature": kwargs.pop("temperature", self.temperature),
            **kwargs,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            return data["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as e:
            logger.error("LLM API 返回错误状态码: %s", e)
            raise RetrieveError(
                f"LLM API 调用失败（HTTP {e.response.status_code}）", cause=e
            ) from e
        except RetrieveError:
            raise
        except Exception as e:
            logger.error("LLM API 调用异常: %s", e)
            raise RetrieveError(f"LLM API 调用异常: {e}", cause=e) from e
