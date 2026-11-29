"""支持的源格式与后缀映射：prepare 路由与 Web 上传校验共用。

只收后缀白名单里的文件；上传接口在这里拒绝，避免把 ``unknown`` 文件写入磁盘
后再走一遍失败流程。
"""

from __future__ import annotations

SUFFIX_TO_TYPE = {
    ".md": "md",
    ".markdown": "md",
    ".txt": "txt",
    ".text": "txt",
    ".pdf": "pdf",
    ".docx": "docx",
    ".pptx": "pptx",
    ".html": "html",
    ".htm": "html",
}

SUPPORTED_SUFFIXES = frozenset(SUFFIX_TO_TYPE)
