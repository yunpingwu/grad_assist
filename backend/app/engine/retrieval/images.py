"""检索侧的图片渲染：把 chunk 里的图标记换成可复制的根相对 Markdown 路径。

图片元数据里只有 ``object_key/filename``，这里拼 ``/kb-images/...`` 展示路径。
路径只出现在工具返回给模型的 content 里，不写回 chunk 的 ``text``/``embed_text``：
长 URL 会污染向量，而且模型抄长串容易出错。

真正的 URL 解析在 Web 层受保护路由完成；模型只负责原样复制 Markdown。
"""

from __future__ import annotations

import re

# 与 chunk 节点写入的图片标记保持一致：``【图: 图注】`` / 无图注时 ``【图】``
_IMAGE_MARK_RE = re.compile(r"【图(?::\s*(.*?))?】")


def build_image_path(kb_id: str, doc_id: str, filename: str) -> str:
    """前端可加载的根相对路径；Web 路由再按 KB 属主校验并代理 MinIO。"""
    return f"/kb-images/{kb_id}/{doc_id}/{filename}"


def render_image_markers(text: str, images: list[dict], kb_id: str, doc_id: str) -> str:
    """把正文里的图标记替换成 Markdown 图片；无可用元数据时保留原标记。

    只使用同时具备 ``filename`` 与 ``object_key`` 的图片；上传失败降级的图
    （``available: False``）仍保留图注，避免模型凭空引用不存在的图片。
    """
    mapping: dict[str, str] = {}
    for image in images:
        filename = str(image.get("filename") or "")
        description = str(image.get("description") or "").strip()
        # 空图注无法与正文里的多个「【图】」一一对应，保留原标记不猜
        if not filename or not description or not image.get("object_key"):
            continue
        mapping.setdefault(description, build_image_path(kb_id, doc_id, filename))

    def replace(match: re.Match[str]) -> str:
        description = (match.group(1) or "").strip()
        path = mapping.get(description)
        if path is None:
            return match.group(0)
        alt = description.replace("]", "\\]").replace("\n", " ") or "图片"
        return f"![{alt}]({path})"

    return _IMAGE_MARK_RE.sub(replace, text)
