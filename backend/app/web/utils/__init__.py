"""Web 传输工具：只放不依赖业务状态的编码/格式化函数。"""

from app.web.utils.sse import format_sse

__all__ = ["format_sse"]
