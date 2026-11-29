"""HTML 并行解析节点：trafilatura 抽正文 + lxml XPath 遍历。

不用 bs4/正则解析结构；trafilatura 负责去导航/页脚并保留结构，lxml 负责
按文档顺序取块。代码/表格/图片按统一契约交给 DocumentBuilder。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import trafilatura
from lxml import etree
from lxml import html as lxml_html

from app.engine.core import logger
from app.engine.ingestion.ir import (
    DocumentBuilder,
    IngestionError,
    doc_id_for,
    failed_result,
    ok_result,
    write_ir,
)
from app.engine.ingestion.pipeline.state import ParserState
from app.engine.ingestion.utils.table_text import html_table_caption, html_table_content

_SKIP_TAGS = {"script", "style", "noscript", "nav", "footer", "aside", "form", "button", "svg", "canvas", "iframe"}
_CONTAINER_TAGS = {"html", "body", "main", "article", "section", "div", "header"}
_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_CODE_CLASS_RE = re.compile(r"(?:language|lang)-([\w+-]+)")


def parse_html(state: ParserState) -> dict:
    work_dir = Path(state["work_dir"])
    upload_dir = Path(state["upload_dir"])
    kb_id = state.get("kb_id", "")
    ir_paths: list[str] = []
    results: list[dict] = []

    for raw_path in state["paths"]:
        path = Path(raw_path)
        doc_id = doc_id_for(path, upload_dir, kb_id)
        try:
            builder = DocumentBuilder(
                doc_id=doc_id,
                source_path=str(path),
                source_type="html",
                parser="html",
            )
            _extract_html(path, builder)
            document = builder.build()
            ir_path = write_ir(document, work_dir / doc_id / "ir.json")
        except (IngestionError, OSError, UnicodeDecodeError, etree.ParserError) as exc:
            logger.warning(f"HTML 解析失败: {path}: {exc}")
            results.append(failed_result(str(path), doc_id, f"HTML 解析失败: {exc}"))
            continue
        ir_paths.append(str(ir_path))
        results.append(ok_result(str(path), doc_id, ir_path))

    return {"ir_paths": ir_paths, "results": results}


def _extract_html(path: Path, builder: DocumentBuilder) -> None:
    raw = path.read_bytes()
    if not raw.strip():
        raise IngestionError(f"HTML 为空: {path}")

    try:
        cleaned = trafilatura.extract(
            raw,
            output_format="html",
            include_comments=False,
            include_tables=True,
            include_images=True,
            include_formatting=True,
            include_links=False,
            favor_recall=True,
        )
    except Exception as exc:  # trafilatura 对畸形页面可能抛错，退回原始 HTML
        logger.warning(f"trafilatura 抽取失败，退回原始 HTML: {path}: {exc}")
        cleaned = None

    raw_root = lxml_html.fromstring(raw)
    root = raw_root
    if cleaned:
        cleaned_root = lxml_html.fromstring(cleaned)
        # trafilatura 对小页面可能把整页压成一个 <p>；此时退回原始 HTML，
        # 只做噪声标签删除，避免把标题/表格/代码结构丢掉。
        if _has_structure(cleaned_root) and not _loses_elements(raw_root, cleaned_root):
            root = cleaned_root

    _remove_noise(root)
    _walk(root, builder)

    if not builder.blocks:
        raise IngestionError(f"HTML 未解析出内容: {path}")


def _has_structure(root: Any) -> bool:
    return bool(
        root.xpath(
            ".//h1|.//h2|.//h3|.//h4|.//h5|.//h6|"
            ".//table|.//pre|.//img|.//ul|.//ol|.//figure|.//blockquote"
        )
    )


def _loses_elements(raw_root: Any, cleaned_root: Any) -> bool:
    """cleaned 丢了原始页里存在的代码/表格/图片时，宁可回退原始树。"""
    for tag in ("table", "pre", "img", "figure"):
        if raw_root.xpath(f".//{tag}") and not cleaned_root.xpath(f".//{tag}"):
            return True
    return False


def _remove_noise(root: Any) -> None:
    for tag in _SKIP_TAGS:
        for node in root.xpath(f".//{tag}"):
            parent = node.getparent()
            if parent is not None:
                parent.remove(node)
    for node in root.xpath(".//*[@role='navigation' or @role='banner' or @role='contentinfo']"):
        parent = node.getparent()
        if parent is not None:
            parent.remove(node)


def _walk(node: Any, builder: DocumentBuilder) -> None:
    for child in node:
        tag = _tag(child)
        if tag is None or tag in _SKIP_TAGS:
            continue
        if tag in _HEADING_TAGS:
            text = _text(child)
            if text:
                builder.heading(text, _HEADING_TAGS[tag])
            continue
        if tag == "p":
            _handle_paragraph(child, builder)
            continue
        if tag in ("ul", "ol"):
            _handle_list(child, builder)
            continue
        if tag == "pre":
            _handle_pre(child, builder)
            continue
        if tag == "table":
            _handle_table(child, builder)
            continue
        if tag == "figure":
            _handle_figure(child, builder)
            continue
        if tag == "blockquote":
            _handle_blockquote(child, builder)
            continue
        if tag == "img":
            _handle_image(child, builder)
            continue
        if tag in _CONTAINER_TAGS:
            _walk(child, builder)


def _handle_paragraph(node: Any, builder: DocumentBuilder) -> None:
    text = _text(node)
    refs = [_asset_for_image(img, builder) for img in node.xpath(".//img")]
    refs = [ref for ref in refs if ref]
    if text:
        builder.paragraph(text, asset_refs=refs)
    elif refs:
        for ref in refs:
            asset = builder.assets[ref]
            builder.image(asset.uri, asset.caption)


def _handle_list(node: Any, builder: DocumentBuilder) -> None:
    ordered = _tag(node) == "ol"
    lines: list[str] = []
    for item in node.xpath("./li"):
        text = _text(item)
        if text:
            lines.append(("1. " if ordered else "- ") + text)
    if lines:
        builder.list("\n".join(lines), ordered=ordered)


def _handle_pre(node: Any, builder: DocumentBuilder) -> None:
    code_nodes = node.xpath(".//code")
    language = "text"
    if code_nodes:
        match = _CODE_CLASS_RE.search(code_nodes[0].get("class", ""))
        if match:
            language = match.group(1)
    text = node.text_content().strip("\n")
    if text.strip():
        builder.code(text, language)


def _handle_table(node: Any, builder: DocumentBuilder) -> None:
    text, meta = html_table_content(node)
    if not text.strip():
        builder.warnings.append("empty_table")
        return
    builder.table(text, caption=html_table_caption(node), meta=meta)


def _handle_figure(node: Any, builder: DocumentBuilder) -> None:
    captions = node.xpath("./figcaption")
    caption = _text(captions[0]) if captions else None
    images = node.xpath(".//img")
    if images:
        uri = _image_uri(images[0])
        if uri:
            builder.image(uri, caption or _image_caption(images[0]))
            return
    if caption:
        builder.paragraph(caption)


def _handle_blockquote(node: Any, builder: DocumentBuilder) -> None:
    text = _text(node)
    if text:
        builder.paragraph(text, meta={"quote": True})


def _handle_image(node: Any, builder: DocumentBuilder) -> None:
    uri = _image_uri(node)
    if uri:
        builder.image(uri, _image_caption(node))


def _asset_for_image(node: Any, builder: DocumentBuilder) -> str | None:
    uri = _image_uri(node)
    if not uri:
        return None
    return builder.asset(uri, _image_caption(node)).asset_id


def _image_uri(node: Any) -> str:
    return (node.get("src") or node.get("data-src") or "").strip()


def _image_caption(node: Any) -> str | None:
    caption = (node.get("alt") or node.get("title") or "").strip()
    return caption or None


def _text(node: Any) -> str:
    return " ".join(node.text_content().split())


def _tag(node: Any) -> str | None:
    tag = getattr(node, "tag", None)
    return tag if isinstance(tag, str) else None
