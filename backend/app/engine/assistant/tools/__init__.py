"""助手工具集：``ASSISTANT_TOOLS`` 是工具清单的唯一来源，护栏统一装在图侧。"""

from app.engine.assistant.tools.chapters import list_chapters
from app.engine.assistant.tools.clarify import ask_clarification
from app.engine.assistant.tools.files import (
    append_file,
    edit_file,
    list_files,
    read_file,
    write_file,
)
from app.engine.assistant.tools.search import search_textbook
from app.engine.assistant.tools.web import search_web

# 绑定给 create_agent 的完整工具列表（检索类 + 文件类 + 澄清类）
ASSISTANT_TOOLS = [
    search_textbook,
    list_chapters,
    search_web,
    ask_clarification,
    write_file,
    append_file,
    read_file,
    edit_file,
    list_files,
]

__all__ = [
    "ASSISTANT_TOOLS",
    "search_textbook",
    "list_chapters",
    "search_web",
    "ask_clarification",
    "write_file",
    "append_file",
    "read_file",
    "edit_file",
    "list_files",
]
