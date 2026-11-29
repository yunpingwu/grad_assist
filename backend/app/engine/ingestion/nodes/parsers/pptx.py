"""PPTX 并行解析节点：python-pptx 逐页解析。

标题占位符 → title；正文段落/列表 → paragraph/list；表格 → table；图片 →
asset；等宽字体文本框 → code；备注作为带 meta.slide_notes 的段落。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import BadZipFile

from lxml.etree import XMLSyntaxError
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.exc import PackageNotFoundError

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
from app.engine.ingestion.utils.table_text import plain_table_text, rows_to_markdown

_MONO_FONTS = {
    "consolas",
    "courier",
    "courier new",
    "monaco",
    "menlo",
    "source code pro",
    "fira code",
    "jetbrains mono",
}


def parse_pptx(state: ParserState) -> dict:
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
                source_type="pptx",
                parser="pptx",
            )
            _extract_pptx(path, builder, work_dir / doc_id / "assets")
            document = builder.build()
            ir_path = write_ir(document, work_dir / doc_id / "ir.json")
        except (IngestionError, OSError, ValueError, PackageNotFoundError, BadZipFile, XMLSyntaxError) as exc:
            logger.warning(f"PPTX 解析失败: {path}: {exc}")
            results.append(failed_result(str(path), doc_id, f"PPTX 解析失败: {exc}"))
            continue
        ir_paths.append(str(ir_path))
        results.append(ok_result(str(path), doc_id, ir_path))

    return {"ir_paths": ir_paths, "results": results}


def _extract_pptx(path: Path, builder: DocumentBuilder, asset_dir: Path) -> None:
    presentation = Presentation(str(path))
    for slide_index, slide in enumerate(presentation.slides):
        title_shape = slide.shapes.title
        if title_shape is not None and title_shape.has_text_frame:
            title = title_shape.text_frame.text.strip()
            if title:
                builder.heading(title, 1, page_idx=slide_index)

        shapes = [shape for shape in slide.shapes if shape is not title_shape]
        for shape in sorted(shapes, key=_order_key):
            _handle_shape(shape, builder, asset_dir, slide_index)

        notes = _notes_text(slide)
        if notes:
            builder.paragraph(notes, page_idx=slide_index, meta={"slide_notes": True})

    if not builder.blocks:
        raise IngestionError(f"PPTX 未解析出内容: {path}")


def _handle_shape(shape, builder: DocumentBuilder, asset_dir: Path, slide_index: int) -> None:
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for child in sorted(shape.shapes, key=_order_key):
            _handle_shape(child, builder, asset_dir, slide_index)
        return

    if shape.has_table:
        _add_table(builder, shape.table, slide_index)
        return

    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
        _add_picture(shape, builder, asset_dir, slide_index)
        return

    if getattr(shape, "has_chart", False):
        builder.warnings.append(f"slide_{slide_index}_chart_skipped")
        return

    if shape.has_text_frame:
        _add_text_frame(shape, builder, slide_index)


def _add_text_frame(shape, builder: DocumentBuilder, slide_index: int) -> None:
    frame = shape.text_frame
    text = frame.text.strip()
    if not text:
        return

    fonts = [run.font.name.lower() for paragraph in frame.paragraphs for run in paragraph.runs if run.font.name]
    if fonts and all(font in _MONO_FONTS for font in fonts):
        builder.code(text, "text", page_idx=slide_index)
        return

    list_lines: list[str] = []
    for paragraph in frame.paragraphs:
        line = paragraph.text.strip()
        if not line:
            continue
        if paragraph.level > 0:
            list_lines.append("  " * paragraph.level + "- " + line)
        else:
            if list_lines:
                builder.list("\n".join(list_lines), ordered=False, page_idx=slide_index)
                list_lines = []
            builder.paragraph(line, page_idx=slide_index)
    if list_lines:
        builder.list("\n".join(list_lines), ordered=False, page_idx=slide_index)


def _add_table(builder: DocumentBuilder, table, slide_index: int) -> None:
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    if not rows:
        builder.warnings.append("empty_table")
        return
    if _is_complex_table(table):
        builder.table(
            plain_table_text(rows),
            page_idx=slide_index,
            meta={"format": "text", "warning": "merged_table"},
        )
        return
    builder.table(rows_to_markdown(rows), page_idx=slide_index, meta={"format": "markdown"})


def _add_picture(shape, builder: DocumentBuilder, asset_dir: Path, slide_index: int) -> None:
    try:
        image = shape.image
    except Exception as exc:
        builder.warnings.append(f"slide_{slide_index}_image_unreadable: {exc}")
        return
    suffix = f".{image.ext}" if image.ext else ".png"
    filename = f"img_{hashlib.sha1(image.blob).hexdigest()[:12]}{suffix}"
    asset_dir.mkdir(parents=True, exist_ok=True)
    asset_path = asset_dir / filename
    if not asset_path.exists():
        asset_path.write_bytes(image.blob)
    builder.image(f"assets/{filename}", _picture_alt(shape), page_idx=slide_index)


def _is_complex_table(table) -> bool:
    for row in table.rows:
        for cell in row.cells:
            if getattr(cell, "is_merge_origin", False) or getattr(cell, "is_spanned", False):
                return True
    return False


def _picture_alt(shape) -> str | None:
    try:
        alt = shape._element.nvPicPr.cNvPr.get("descr")
    except Exception:
        alt = None
    return (alt or shape.name or "").strip() or None


def _notes_text(slide) -> str:
    if not getattr(slide, "has_notes_slide", False):
        return ""
    frame = slide.notes_slide.notes_text_frame
    return frame.text.strip() if frame is not None else ""


def _order_key(shape) -> tuple[int, int]:
    return (int(shape.top or 0), int(shape.left or 0))
