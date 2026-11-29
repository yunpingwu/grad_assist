"""PDF 并行解析节点：MinerU 整本解析 + content_list.json 映射。

MinerU 负责版面/OCR/表格/公式；本模块只把 content_list 映射成统一 block。
图片从 MinerU 产物复制到本 doc 的 assets/，避免下游依赖 MinerU 目录布局。
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

import httpx
from lxml import etree
from lxml import html as lxml_html
from pypdf import PdfReader, PdfWriter
from pypdf.errors import PdfReadError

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
from app.engine.ingestion.utils.mineru import MineruClient, MineruError
from app.engine.ingestion.utils.table_text import html_table_caption, html_table_content

# MinerU 标准 API 单文件上限；超过则按页/大小裁剪后分批上传。
# 200MB 按十进制算（docs 口径），比 200MiB 更保守；边界按“包含 200”处理。
MINERU_MAX_PAGES = 200
MINERU_MAX_BYTES = 200 * 1000 * 1000

# MinerU V1 的 text_level 往往只有 1/2；用编号把章节层级还原出来。
_CHAPTER_RE = re.compile(r"^第\s*[一二三四五六七八九十百千0-9]+\s*[章篇]")
_NUMBERED_RE = re.compile(r"^(\d+(?:\.\d+){1,4})(?=\s|$|[^\d.])")
_SINGLE_NUMBER_RE = re.compile(r"^\d+[.．、](?!\d)\s*")
_PAREN_NUMBER_RE = re.compile(r"^[（(]\d+[）)]")
_CN_SECTION_RE = re.compile(r"^[一二三四五六七八九十]+[、.]\s*")
_BACK_MATTER_RE = re.compile(r"^(附录|参考文献|索引|后记|致谢)")


async def parse_pdf(state: ParserState) -> dict:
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
                source_type="pdf",
                parser="mineru",
            )
            await _extract_pdf(path, builder, work_dir / doc_id)
            document = builder.build()
            ir_path = write_ir(document, work_dir / doc_id / "ir.json")
        except (
            IngestionError,
            MineruError,
            OSError,
            ValueError,
            httpx.HTTPError,
            etree.XMLSyntaxError,
            etree.ParserError,
            PdfReadError,
        ) as exc:
            logger.warning(f"PDF 解析失败: {path}: {exc}")
            results.append(failed_result(str(path), doc_id, f"PDF 解析失败: {exc}"))
            continue
        ir_paths.append(str(ir_path))
        results.append(ok_result(str(path), doc_id, ir_path))

    return {"ir_paths": ir_paths, "results": results}


def _needs_split(pages: int, size: int) -> bool:
    """MinerU 200 页/200MB 为包含边界；超出才裁剪。"""
    return pages > MINERU_MAX_PAGES or size > MINERU_MAX_BYTES


async def _extract_pdf(path: Path, builder: DocumentBuilder, doc_dir: Path) -> None:
    pages, size = _pdf_info(path)
    asset_dir = doc_dir / "assets"
    if pages == 0:
        raise IngestionError(f"PDF 没有页面: {path}")

    if not _needs_split(pages, size):
        artifact = await _mineru_parse(path, doc_dir / "mineru", doc_dir.name)
        _extract_content_list(builder, _read_content_list(artifact), artifact, asset_dir, page_offset=0)
        builder.meta["mineru_parts"] = [str(artifact)]
    else:
        logger.info(
            f"PDF 超过 MinerU 限制（{pages} 页 / {size / 1000 / 1000:.1f}MB），"
            f"开始按 {MINERU_MAX_PAGES} 页 / {MINERU_MAX_BYTES // 1000 // 1000}MB 裁剪"
        )
        parts = _split_pdf(path, doc_dir / "split")
        logger.info(f"PDF 裁剪为 {len(parts)} 片: " + ", ".join(f"{p.name}[{s + 1}-{e}]" for p, s, e in parts))
        artifacts = await _mineru_parse_parts(parts, doc_dir / "mineru")
        for (part, start, end), artifact in zip(parts, artifacts, strict=True):
            logger.info(f"合并 PDF 分片: {part.name} 第 {start + 1}-{end} 页")
            _extract_content_list(
                builder,
                _read_content_list(artifact),
                artifact,
                asset_dir,
                page_offset=start,
            )
        builder.meta["split_parts"] = [
            {"path": str(part), "start": start, "end": end} for part, start, end in parts
        ]
        builder.meta["mineru_parts"] = [str(artifact) for artifact in artifacts]

    _normalize_heading_levels(builder.blocks)
    if not builder.blocks:
        raise IngestionError(f"PDF 未解析出内容: {path}")


def _normalize_heading_levels(blocks: list[Any]) -> None:
    """把 MinerU 扁平的 text_level 用编号还原成章/节/子节。

    1. 单编号/括号编号（1.、 (1)）通常是前言/列表项，降到 level 4；
    2. 第X章/第X篇/附录/参考文献 → level 1；
    3. 1.1 / 1.1.1 → 按点数 level 2 / 3；
    4. 一、二、 → level 2；
    5. 其余保留 MinerU 原始 level。
    """
    for block in blocks:
        if block.block_type != "title":
            continue
        text = block.text.strip()
        if not text:
            continue
        if _SINGLE_NUMBER_RE.match(text) or _PAREN_NUMBER_RE.match(text):
            block.level = 4
        elif _CHAPTER_RE.match(text) or _BACK_MATTER_RE.match(text):
            block.level = 1
        else:
            numbered = _NUMBERED_RE.match(text)
            if numbered:
                block.level = min(numbered.group(1).count(".") + 1, 6)
            elif _CN_SECTION_RE.match(text):
                block.level = 2


def _pdf_info(path: Path) -> tuple[int, int]:
    reader = PdfReader(str(path))
    return len(reader.pages), path.stat().st_size


async def _mineru_parse(path: Path, output_dir: Path, name: str) -> Path:
    client = MineruClient()
    results = await client.parse_batch([path], output_dir, names=[name])
    artifact = results[0]
    if artifact is None:
        raise IngestionError(f"MinerU 解析失败: {path}")
    return Path(artifact)


async def _mineru_parse_parts(parts: list[tuple[Path, int, int]], output_dir: Path) -> list[Path]:
    client = MineruClient()
    results = await client.parse_batch(
        [part for part, _, _ in parts],
        output_dir,
        names=[part.stem for part, _, _ in parts],
    )
    artifacts: list[Path] = []
    for (part, start, end), result in zip(parts, results, strict=True):
        if result is None:
            raise IngestionError(f"MinerU 解析失败: {part.name}（第 {start + 1}-{end} 页）")
        artifacts.append(Path(result))
    return artifacts


def _read_content_list(artifact: Path) -> Any:
    # MinerU 新产物文件名带 UUID 前缀：<uuid>_content_list.json，而不是固定名。
    candidates = sorted(artifact.glob("*_content_list.json"))
    if not candidates:
        plain = artifact / "content_list.json"
        if plain.is_file():
            candidates = [plain]
    if not candidates:
        v2 = sorted(artifact.glob("*_content_list_v2.json"))
        if v2:
            raise IngestionError(
                f"仅找到 content_list_v2.json，当前解析器只支持 v1 content_list: {v2[0]}"
            )
        raise IngestionError(f"MinerU 产物缺少 content_list.json: {artifact}")
    return json.loads(candidates[0].read_text(encoding="utf-8"))


def _split_pdf(
    path: Path,
    output_dir: Path,
    *,
    max_pages: int = MINERU_MAX_PAGES,
    max_bytes: int = MINERU_MAX_BYTES,
) -> list[tuple[Path, int, int]]:
    """按页数切分，单分片超字节上限时递归对半切；返回 (part, start, end)。"""
    reader = PdfReader(str(path))
    total = len(reader.pages)
    if total == 0:
        raise IngestionError(f"PDF 没有页面: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    parts: list[tuple[Path, int, int]] = []
    counter = [0]
    for start in range(0, total, max_pages):
        _write_part(reader, output_dir, start, min(start + max_pages, total), max_bytes, parts, counter)
    return parts


def _write_part(
    reader: PdfReader,
    output_dir: Path,
    start: int,
    end: int,
    max_bytes: int,
    parts: list[tuple[Path, int, int]],
    counter: list[int],
) -> None:
    part_path = output_dir / f"part_{counter[0]:04d}.pdf"
    tmp_path = output_dir / f".part_{counter[0]:04d}.pdf.tmp"
    writer = PdfWriter()
    for page_index in range(start, end):
        writer.add_page(reader.pages[page_index])
    with tmp_path.open("wb") as fh:
        writer.write(fh)

    size = tmp_path.stat().st_size
    if size > max_bytes and end - start > 1:
        tmp_path.unlink()
        middle = (start + end) // 2
        _write_part(reader, output_dir, start, middle, max_bytes, parts, counter)
        _write_part(reader, output_dir, middle, end, max_bytes, parts, counter)
        return
    if size > max_bytes:
        tmp_path.unlink()
        raise IngestionError(f"PDF 单页超过 MinerU 大小限制: 第 {start + 1} 页")

    tmp_path.replace(part_path)
    parts.append((part_path, start, end))
    counter[0] += 1


def _extract_content_list(
    builder: DocumentBuilder,
    data: Any,
    artifact_dir: Path,
    asset_dir: Path,
    *,
    page_offset: int = 0,
) -> None:
    for item in _flatten_content_list(data):
        _add_item(builder, item, artifact_dir, asset_dir, page_offset=page_offset)


def _flatten_content_list(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, list):
        return []
    if data and isinstance(data[0], list):
        return [item for page in data for item in page if isinstance(item, dict)]
    return [item for item in data if isinstance(item, dict)]


def _add_item(
    builder: DocumentBuilder,
    item: dict[str, Any],
    artifact_dir: Path,
    asset_dir: Path,
    *,
    page_offset: int = 0,
) -> None:
    item_type = str(item.get("type") or "text")
    text = str(item.get("text") or "").strip()
    page_idx = _page_index(item.get("page_idx"), page_offset)
    bbox = _bbox(item.get("bbox"))

    # 页眉/页脚/页码/参考文献条目不属于正文，过滤掉避免污染 chunk。
    if item_type in {"header", "footer", "page_number", "ref_text"}:
        return

    if item_type == "text":
        level = _int_or_none(item.get("text_level"))
        if level is not None and 1 <= level <= 6 and text:
            builder.heading(text, level, page_idx=page_idx, bbox=bbox)
        elif text:
            builder.paragraph(text, page_idx=page_idx, bbox=bbox)
        return

    if item_type == "table":
        caption = _caption(item.get("table_caption"), item.get("table_footnote"))
        table_text, meta = _table_content(str(item.get("table_body") or ""))
        if table_text.strip():
            builder.table(table_text, caption=caption, page_idx=page_idx, bbox=bbox, meta=meta)
        return

    if item_type in {"image", "chart"}:
        caption_key = "chart_caption" if item_type == "chart" else "image_caption"
        footnote_key = "chart_footnote" if item_type == "chart" else "image_footnote"
        caption = _caption(item.get(caption_key), item.get(footnote_key))
        uri = _copy_image(str(item.get("img_path") or ""), artifact_dir, asset_dir)
        if uri:
            builder.image(uri, caption, page_idx=page_idx, bbox=bbox)
        elif caption:
            builder.paragraph(caption, page_idx=page_idx, bbox=bbox)
        return

    if item_type == "equation":
        formula = _equation_text(text or str(item.get("latex") or ""))
        if formula:
            builder.equation(formula, page_idx=page_idx, bbox=bbox)
        return

    if item_type == "code":
        language, code = _code_body(item)
        if code:
            builder.code(code, language, page_idx=page_idx, bbox=bbox)
        return

    if item_type == "list":
        if text:
            builder.list(text, page_idx=page_idx, bbox=bbox)
        return

    if item_type == "page_footnote":
        if text:
            builder.paragraph(text, page_idx=page_idx, bbox=bbox, meta={"source": "page_footnote"})
        return

    if text:
        builder.paragraph(text, page_idx=page_idx, bbox=bbox)


def _equation_text(text: str) -> str:
    stripped = text.strip()
    if len(stripped) >= 4 and stripped.startswith("$$") and stripped.endswith("$$"):
        return stripped[2:-2].strip()
    return stripped


def _code_body(item: dict[str, Any]) -> tuple[str, str]:
    body = str(item.get("code_body") or item.get("text") or "")
    match = re.match(r"^```(\w*)\n(.*?)\n?```$", body.strip(), re.DOTALL)
    if match:
        return (match.group(1) or "text", match.group(2).strip())
    return (str(item.get("language") or "text"), body.strip())


def _table_content(table_body: str) -> tuple[str, dict[str, Any]]:
    if not table_body.strip():
        return "", {"format": "text"}
    try:
        root = lxml_html.fromstring(table_body)
        table = root if getattr(root, "tag", None) == "table" else _first_table(root)
        if table is None:
            return table_body, {"format": "html", "raw_html": table_body}
        text, meta = html_table_content(table)
        caption = html_table_caption(table)
        if caption:
            meta["caption"] = caption
        return text, meta
    except (etree.XMLSyntaxError, etree.ParserError, ValueError):
        return table_body, {"format": "html", "raw_html": table_body}


def _first_table(root: Any) -> Any:
    tables = root.xpath(".//table")
    return tables[0] if tables else None


def _copy_image(img_path: str, artifact_dir: Path, asset_dir: Path) -> str:
    if not img_path:
        return ""
    if img_path.startswith(("http://", "https://")):
        return img_path
    source = artifact_dir / img_path
    if not source.is_file():
        return ""
    suffix = source.suffix or ".png"
    filename = f"img_{hashlib.sha1(source.read_bytes()).hexdigest()[:12]}{suffix}"
    asset_dir.mkdir(parents=True, exist_ok=True)
    target = asset_dir / filename
    if not target.exists():
        shutil.copyfile(source, target)
    return f"assets/{filename}"


def _caption(primary: Any, footnote: Any) -> str | None:
    parts: list[str] = []
    for value in (primary, footnote):
        parts.extend(_caption_values(value))
    return " ".join(part for part in parts if part) or None


def _caption_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            return [stripped]
        if isinstance(parsed, (list, tuple)):
            return [str(item).strip() for item in parsed if str(item).strip()]
        if isinstance(parsed, str):
            return [parsed.strip()] if parsed.strip() else []
        return [str(parsed)]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _page_index(value: Any, offset: int) -> int | None:
    local = _int_or_none(value)
    return None if local is None else offset + local


def _bbox(value: Any) -> tuple[float, float, float, float] | None:
    if isinstance(value, list) and len(value) == 4:
        try:
            return tuple(float(item) for item in value)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    return None
