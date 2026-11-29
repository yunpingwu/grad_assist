"""Markdown 并行解析节点：一批同格式文件，逐文件产出 ir.json。

只做「Markdown → DocumentBuilder 调用」；block_id/标题树/校验由 builder.build()
统一处理。
"""

from __future__ import annotations

import re
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.token import Token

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

_MD = MarkdownIt("commonmark").enable("table")
_IMAGE_ONLY_RE = re.compile(r"^\s*!\[[^\]]*\]\([^)]+\)\s*$")


def parse_md(state: ParserState) -> dict:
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
                source_type="md",
                parser="markdown",
            )
            _extract_markdown(path, builder)
            document = builder.build()
            ir_path = write_ir(document, work_dir / doc_id / "ir.json")
        except (IngestionError, OSError, UnicodeDecodeError) as exc:
            logger.warning(f"Markdown 解析失败: {path}: {exc}")
            results.append(failed_result(str(path), doc_id, f"Markdown 解析失败: {exc}"))
            continue
        ir_paths.append(str(ir_path))
        results.append(ok_result(str(path), doc_id, ir_path))

    return {"ir_paths": ir_paths, "results": results}


def _extract_markdown(path: Path, builder: DocumentBuilder) -> None:
    text = path.read_text(encoding="utf-8")
    if text.startswith("﻿"):
        text = text[1:]
    if not text.strip():
        raise IngestionError(f"Markdown 为空: {path}")

    lines = text.splitlines()
    tokens = _MD.parse(text)
    index = 0
    while index < len(tokens):
        token = tokens[index]

        if token.type == "heading_open":
            inline = tokens[index + 1] if index + 1 < len(tokens) else None
            level = int(token.tag[1]) if token.tag and token.tag.startswith("h") else 1
            title = _inline_text(inline).strip()
            if title:
                builder.heading(title, level)
            else:
                builder.warnings.append("empty_heading")
            index = _skip_to(tokens, index, "heading_close") + 1
            continue

        if token.type == "fence":
            language = (token.info or "").strip().split(" ", 1)[0] or "text"
            builder.code(token.content.rstrip("\n"), language)
            index += 1
            continue

        if token.type == "table_open":
            start, end = token.map or (0, 0)
            raw_text = "\n".join(lines[start:end]).strip()
            n_rows, n_cols = _table_shape(tokens, index)
            builder.table(raw_text, meta={"n_rows": n_rows, "n_cols": n_cols})
            index = _skip_to(tokens, index, "table_close") + 1
            continue

        if token.type in ("bullet_list_open", "ordered_list_open"):
            close_type = "bullet_list_close" if token.type == "bullet_list_open" else "ordered_list_close"
            start, end = token.map or (0, 0)
            raw_text = "\n".join(lines[start:end]).strip()
            if raw_text:
                builder.list(raw_text)
            index = _skip_nested(tokens, index, token.type, close_type) + 1
            continue

        if token.type == "paragraph_open":
            inline = tokens[index + 1] if index + 1 < len(tokens) else None
            start, end = token.map or (0, 0)
            raw_text = "\n".join(lines[start:end]).strip()
            images = _image_tokens(inline)
            if images and _IMAGE_ONLY_RE.match(raw_text):
                uri, caption = images[0]
                builder.image(uri, caption or None)
            elif raw_text:
                refs = [builder.asset(uri, caption or None).asset_id for uri, caption in images]
                builder.paragraph(raw_text, asset_refs=refs)
            index = _skip_to(tokens, index, "paragraph_close") + 1
            continue

        if token.type == "blockquote_open":
            start, end = token.map or (0, 0)
            raw_text = "\n".join(lines[start:end]).strip()
            if raw_text:
                builder.paragraph(raw_text, meta={"quote": True})
            index = _skip_nested(tokens, index, "blockquote_open", "blockquote_close") + 1
            continue

        if token.type == "html_block":
            start, end = token.map or (0, 0)
            raw_text = "\n".join(lines[start:end]).strip()
            if raw_text:
                builder.paragraph(raw_text, meta={"format": "html"})
            index += 1
            continue

        index += 1


def _inline_text(token: Token | None) -> str:
    if token is None:
        return ""
    if token.type in ("text", "code_inline", "image"):
        return token.content or ""
    return "".join(_inline_text(child) for child in token.children or [])


def _image_tokens(inline: Token | None) -> list[tuple[str, str]]:
    if inline is None:
        return []
    images: list[tuple[str, str]] = []
    for child in inline.children or []:
        if child.type != "image":
            continue
        uri = (child.attrs or {}).get("src", "")
        if uri:
            images.append((uri, (child.content or "").strip()))
    return images


def _table_shape(tokens: list[Token], start: int) -> tuple[int, int]:
    n_rows = 0
    n_cols = 0
    first_row = True
    index = start + 1
    while index < len(tokens) and tokens[index].type != "table_close":
        if tokens[index].type == "tr_open":
            n_rows += 1
            if first_row:
                cursor = index + 1
                while cursor < len(tokens) and tokens[cursor].type != "tr_close":
                    if tokens[cursor].type in ("th_open", "td_open"):
                        n_cols += 1
                    cursor += 1
                first_row = False
        index += 1
    return n_rows, n_cols


def _skip_to(tokens: list[Token], start: int, token_type: str) -> int:
    for index in range(start, len(tokens)):
        if tokens[index].type == token_type:
            return index
    return len(tokens) - 1


def _skip_nested(tokens: list[Token], start: int, open_type: str, close_type: str) -> int:
    depth = 0
    for index in range(start, len(tokens)):
        if tokens[index].type == open_type:
            depth += 1
        elif tokens[index].type == close_type:
            depth -= 1
            if depth == 0:
                return index
    return len(tokens) - 1
