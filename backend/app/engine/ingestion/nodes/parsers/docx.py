"""DOCX 并行解析节点：python-docx 按 body 顺序遍历。

标题用 Heading 样式/outlineLvl；代码用 Code 样式或等宽字体；表格简单表转
Markdown，合并单元格/嵌套表保留 plain text + raw_xml；图片写到 assets/ 并
登记 asset。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError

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


def parse_docx(state: ParserState) -> dict:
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
                source_type="docx",
                parser="docx",
            )
            _extract_docx(path, builder, work_dir / doc_id / "assets")
            document = builder.build()
            ir_path = write_ir(document, work_dir / doc_id / "ir.json")
        except (IngestionError, OSError, ValueError, PackageNotFoundError, BadZipFile, XMLSyntaxError) as exc:
            logger.warning(f"DOCX 解析失败: {path}: {exc}")
            results.append(failed_result(str(path), doc_id, f"DOCX 解析失败: {exc}"))
            continue
        ir_paths.append(str(ir_path))
        results.append(ok_result(str(path), doc_id, ir_path))

    return {"ir_paths": ir_paths, "results": results}


def _extract_docx(path: Path, builder: DocumentBuilder, asset_dir: Path) -> None:
    document = Document(str(path))
    code_buffer: list[str] = []
    list_buffer: list[str] = []
    list_ordered = False
    pending_caption: str | None = None

    def flush_code() -> None:
        nonlocal code_buffer
        if code_buffer:
            builder.code("\n".join(code_buffer), "text")
            code_buffer = []

    def flush_list() -> None:
        nonlocal list_buffer
        if list_buffer:
            builder.list("\n".join(list_buffer), ordered=list_ordered)
            list_buffer = []

    def flush_all() -> None:
        flush_code()
        flush_list()

    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text and not _has_image(paragraph):
                continue

            math_text = _math_text(paragraph)
            if math_text:
                flush_all()
                builder.equation(math_text, latex=False)
                continue

            if _is_caption(paragraph):
                pending_caption = text
                continue

            heading_level = _heading_level(paragraph)
            if heading_level:
                flush_all()
                builder.heading(text, heading_level)
                continue

            if _is_code(paragraph):
                flush_list()
                code_buffer.append(text)
                continue

            if _is_list(paragraph):
                flush_code()
                level = _list_level(paragraph)
                list_ordered = _is_ordered_list(paragraph)
                list_buffer.append("  " * level + ("1. " if list_ordered else "- ") + text)
                continue

            flush_all()
            if pending_caption:
                builder.paragraph(pending_caption)
                pending_caption = None
            images = _extract_images(paragraph, document, asset_dir)
            refs = [builder.asset(uri, caption).asset_id for uri, caption in images]
            if text:
                builder.paragraph(text, asset_refs=refs)
            else:
                for ref in refs:
                    asset = builder.assets[ref]
                    builder.image(asset.uri, asset.caption)

        elif child.tag == qn("w:tbl"):
            flush_all()
            table = Table(child, document)
            _add_table(builder, table, pending_caption)
            pending_caption = None

    flush_all()
    if pending_caption:
        builder.paragraph(pending_caption)
    if not builder.blocks:
        raise IngestionError(f"DOCX 未解析出内容: {path}")


def _add_table(builder: DocumentBuilder, table: Table, caption: str | None) -> None:
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    if not rows:
        builder.warnings.append("empty_table")
        return
    if _is_complex_table(table):
        builder.table(
            plain_table_text(rows),
            caption=caption,
            meta={"format": "text", "raw_xml": table._tbl.xml, "warning": "merged_or_nested_table"},
        )
        return
    builder.table(rows_to_markdown(rows), caption=caption, meta={"format": "markdown"})


def _heading_level(paragraph: Paragraph) -> int | None:
    style_id = (paragraph.style.style_id or "").lower()
    style_name = (paragraph.style.name or "").lower()
    if style_id.startswith("heading") and style_id[7:].isdigit():
        return min(int(style_id[7:]), 6)
    if style_name.startswith("heading"):
        digits = "".join(ch for ch in style_name if ch.isdigit())
        return min(int(digits), 6) if digits else 1
    if style_name.startswith("标题"):
        digits = "".join(ch for ch in style_name if ch.isdigit())
        return min(int(digits), 6) if digits else 1
    if style_id == "title" or style_name == "title":
        return 1
    p_pr = paragraph._p.pPr
    if p_pr is not None:
        outline = p_pr.find(qn("w:outlineLvl"))
        if outline is not None:
            value = outline.get(qn("w:val"))
            if value is not None and value.isdigit():
                return min(int(value) + 1, 6)
    return None


def _is_code(paragraph: Paragraph) -> bool:
    style = f"{paragraph.style.style_id or ''} {paragraph.style.name or ''}".lower()
    if "code" in style:
        return True
    fonts = [run.font.name.lower() for run in paragraph.runs if run.font.name]
    return bool(fonts) and all(font in _MONO_FONTS for font in fonts)


def _is_list(paragraph: Paragraph) -> bool:
    style = f"{paragraph.style.style_id or ''} {paragraph.style.name or ''}".lower()
    if "list" in style:
        return True
    p_pr = paragraph._p.pPr
    return p_pr is not None and p_pr.numPr is not None


def _is_ordered_list(paragraph: Paragraph) -> bool:
    style = f"{paragraph.style.style_id or ''} {paragraph.style.name or ''}".lower()
    return "number" in style or "numbered" in style


def _list_level(paragraph: Paragraph) -> int:
    p_pr = paragraph._p.pPr
    if p_pr is None or p_pr.numPr is None or p_pr.numPr.ilvl is None:
        return 0
    value = p_pr.numPr.ilvl.val
    return int(value or 0)


def _is_caption(paragraph: Paragraph) -> bool:
    style = f"{paragraph.style.style_id or ''} {paragraph.style.name or ''}".lower()
    return "caption" in style or "题注" in style


def _math_text(paragraph: Paragraph) -> str:
    texts = [node.text or "" for node in paragraph._p.iter() if node.tag == qn("m:t")]
    return "".join(texts).strip()


def _has_image(paragraph: Paragraph) -> bool:
    return any(True for _ in paragraph._p.iter(qn("a:blip")))


def _extract_images(paragraph: Paragraph, document, asset_dir: Path) -> list[tuple[str, str | None]]:
    images: list[tuple[str, str | None]] = []
    alt = _image_alt(paragraph)
    for blip in paragraph._p.iter(qn("a:blip")):
        rel_id = blip.get(qn("r:embed"))
        if not rel_id:
            continue
        part = document.part.related_parts.get(rel_id)
        if part is None:
            continue
        suffix = Path(str(part.partname)).suffix or ".png"
        filename = f"img_{hashlib.sha1(part.blob).hexdigest()[:12]}{suffix}"
        asset_dir.mkdir(parents=True, exist_ok=True)
        asset_path = asset_dir / filename
        if not asset_path.exists():
            asset_path.write_bytes(part.blob)
        images.append((f"assets/{filename}", alt))
    return images


def _image_alt(paragraph: Paragraph) -> str | None:
    for node in paragraph._p.iter(qn("wp:docPr")):
        alt = node.get("descr") or node.get("title")
        if alt:
            return alt.strip() or None
    return None


def _is_complex_table(table: Table) -> bool:
    for tr in table._tbl.tr_lst:
        for tc in tr.tc_lst:
            if tc.tcPr is not None:
                if tc.tcPr.find(qn("w:gridSpan")) is not None:
                    return True
                if tc.tcPr.find(qn("w:vMerge")) is not None:
                    return True
            if any(True for _ in tc.iter(qn("w:tbl"))):
                return True
    return False
