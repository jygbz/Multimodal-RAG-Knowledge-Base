"""FastAPI 服务模块

提供：
  - create_app: FastAPI 应用工厂函数
  - app: 模块级应用单例（便于 uvicorn 直接引用）

使用示例：
  # 开发启动
  uvicorn api.main:app --reload

  # 测试中创建独立实例
  from api import create_app
  app = create_app()
"""
from api.main import app, create_app

__all__ = ["app", "create_app"]
