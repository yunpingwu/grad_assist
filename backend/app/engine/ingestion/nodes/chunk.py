"""切分节点：IR → chunks.jsonl。

第一版只实现 heading / recursive 两种边界策略：
- 标题数 >= 3 → heading：按 heading path 分 section，超长 section 再按 token 预算递归细分；
- 否则 → recursive：全文按段落/标点递归。

代码/表格/图片/公式保持原子块；带行内图片的段落也不拆，保证图标记与
asset 元数据同 chunk。表格正文前加「【表: 表注】」（无表注用「【表】」），
Markdown/HTML/DOCX 的内联图统一成「【图: 图注】」。parent_child 暂不开启。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.engine.core import logger
from app.engine.ingestion.ir import Block, ParsedDocument, load_ir, write_json_atomic
from app.engine.ingestion.pipeline.state import IngestionState
from app.engine.ingestion.utils.tokens import TokenCounter, get_token_counter

_SEPARATORS = (
    r"\n\n+",
    r"\n",
    r"(?<=[。！？；])",
    r"(?<=[，、])",
    r"(?<=[.!?;] )",
    r"(?<= )",
)
_ATOMIC_BLOCKS = {"code", "table"}
# Markdown 内联图：只认本地注册过的 asset，外部图片链接原样保留
_MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(\s*([^)\s]+)(?:\s+[\"'][^)]*[\"'])?\s*\)")


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    max_tokens: int = 400
    min_tokens: int = 100
    overlap_tokens: int = 0
    strategy: str = "auto"
    heading_depth: int = 2  # 只用 1/2 级标题做边界；更深的标题文字留在正文里


def chunk_document(
    document: ParsedDocument,
    counter: TokenCounter,
    config: ChunkConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    strategy, reasons = _choose_strategy(document, config)
    sections = (
        _heading_sections(document, config.heading_depth)
        if strategy == "heading"
        else _recursive_section(document)
    )

    chunks: list[dict[str, Any]] = []
    for heading_path, blocks in sections:
        chunks.extend(_section_chunks(document, heading_path, blocks, counter, config, strategy))

    chunks = _merge_text_chunks(chunks, counter, config)
    chunks = _merge_small_sibling_text(chunks, counter, config)
    _assign_ids(chunks, document.doc_id, strategy, config)

    manifest = {
        "doc_id": document.doc_id,
        "title": document.title,
        "source_path": document.source_path,
        "source_type": document.source_type,
        "parser": document.parser,
        "strategy": strategy,
        "reasons": reasons,
        "token_counter": counter.name,
        "max_tokens": config.max_tokens,
        "min_tokens": config.min_tokens,
        "overlap_tokens": config.overlap_tokens,
        "heading_depth": config.heading_depth,
        "chunk_config_hash": _config_hash(strategy, counter, config),
        "chunk_count": len(chunks),
        "warnings": list(document.warnings),
    }
    return chunks, manifest


def _config_hash(strategy: str, counter: TokenCounter, config: ChunkConfig) -> str:
    """切分配置快照的摘要；同配置同 IR 必须得到同一 hash（重切幂等靠它）。"""
    payload = {
        "chunker_version": "2",
        "strategy": strategy,
        "max_tokens": config.max_tokens,
        "min_tokens": config.min_tokens,
        "overlap_tokens": config.overlap_tokens,
        "heading_depth": config.heading_depth,
        "token_counter": counter.name,
    }
    return hashlib.sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def chunk(state: IngestionState) -> dict:
    ir_paths = state.get("ir_paths") or []
    counter = get_token_counter()
    config = ChunkConfig()
    chunk_paths: list[str] = []
    results: list[dict[str, Any]] = []

    for ir_path_str in ir_paths:
        ir_path = Path(ir_path_str)
        doc_id = ir_path.parent.name
        try:
            document = load_ir(ir_path)
            chunks, manifest = chunk_document(document, counter, config)
            if not chunks:
                raise ValueError("未切出 chunk")
            chunk_path = ir_path.with_name("chunks.jsonl")
            _write_chunks(chunks, chunk_path)
            manifest_path = ir_path.with_name("chunk_manifest.json")
            write_json_atomic(manifest_path, manifest)
        except (OSError, ValueError, KeyError) as exc:
            logger.warning(f"切分失败: {ir_path}: {exc}")
            results.append(
                {
                    "doc_id": doc_id,
                    "status": "failed",
                    "chunk_path": None,
                    "manifest_path": None,
                    "chunk_count": 0,
                    "strategy": None,
                    "error": str(exc),
                }
            )
            continue

        chunk_paths.append(str(chunk_path))
        results.append(
            {
                "doc_id": doc_id,
                "status": "ok",
                "chunk_path": str(chunk_path),
                "manifest_path": str(manifest_path),
                "chunk_count": len(chunks),
                "strategy": manifest["strategy"],
                "error": None,
            }
        )

    status = _overall_status(state.get("results") or [], results)
    logger.info(f"chunk: {len(chunk_paths)} 份 chunk 文件, status={status}")
    return {"chunk_paths": chunk_paths, "chunk_results": results, "status": status}


def _choose_strategy(document: ParsedDocument, config: ChunkConfig) -> tuple[str, list[str]]:
    if config.strategy in {"heading", "recursive"}:
        return config.strategy, [f"explicit={config.strategy}"]
    if config.strategy != "auto":
        return "recursive", [f"unsupported_strategy={config.strategy}"]

    titles = [block for block in document.blocks if block.block_type == "title"]
    max_depth = max((block.level or 1) for block in titles) if titles else 0
    if len(titles) >= 2:
        return "heading", [f"title_count={len(titles)}", f"max_depth={max_depth}"]
    return "recursive", [f"title_count={len(titles)}", "no_heading_tree"]


def _heading_sections(
    document: ParsedDocument,
    max_level: int,
) -> list[tuple[tuple[str, ...], list[Block]]]:
    sections: list[tuple[tuple[str, ...], list[Block]]] = []
    stack: list[Block] = []
    current_path: tuple[str, ...] = ()
    current_blocks: list[Block] = []

    for block in document.blocks:
        if block.block_type == "title":
            level = block.level or 1
            if level <= max_level:
                if current_blocks:
                    sections.append((current_path, current_blocks))
                    current_blocks = []
                while stack and (stack[-1].level or 1) >= level:
                    stack.pop()
                stack.append(block)
                current_path = tuple(item.text for item in stack)
            else:
                # 更深层的标题不切边界，但标题文字保留在正文里，避免丢内容。
                current_blocks.append(block)
        else:
            current_blocks.append(block)

    if current_blocks:
        sections.append((current_path, current_blocks))
    return sections


def _recursive_section(document: ParsedDocument) -> list[tuple[tuple[str, ...], list[Block]]]:
    blocks: list[Block] = []
    for block in document.blocks:
        if block.block_type == "title":
            blocks.append(
                Block(
                    block_type="paragraph",
                    text=block.text,
                    page_idx=block.page_idx,
                    meta={"from_title": True},
                )
            )
        else:
            blocks.append(block)
    return [((), blocks)]


def _section_chunks(
    document: ParsedDocument,
    heading_path: tuple[str, ...],
    blocks: list[Block],
    counter: TokenCounter,
    config: ChunkConfig,
    strategy: str,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    buffer: list[str] = []
    buffer_images: list[dict[str, str]] = []
    buffer_pages: list[int] = []
    buffer_tokens = 0

    def flush_text() -> None:
        nonlocal buffer, buffer_images, buffer_pages, buffer_tokens
        text = "\n\n".join(buffer).strip()
        if text:
            chunks.append(
                _make_chunk(
                    document,
                    heading_path,
                    text,
                    "text",
                    strategy,
                    buffer_images,
                    buffer_pages,
                    {},
                )
            )
        buffer = []
        buffer_images = []
        buffer_pages = []
        buffer_tokens = 0

    for block in blocks:
        images = _images_for_block(document, block)

        if block.block_type == "image":
            marker = f"【图: {block.text}】" if block.text.strip() else "【图】"
            marker_tokens = counter.count(marker)
            if buffer and buffer_tokens + marker_tokens > config.max_tokens:
                flush_text()
            buffer.append(marker)
            buffer_tokens += marker_tokens
            buffer_images.extend(images)
            if block.page_idx is not None:
                buffer_pages.append(block.page_idx)
            continue

        if block.block_type == "equation":
            formula = block.text.strip()
            if formula:
                formula_tokens = counter.count(formula)
                if buffer and buffer_tokens + formula_tokens > config.max_tokens:
                    flush_text()
                buffer.append(formula)
                buffer_tokens += formula_tokens
                if block.page_idx is not None:
                    buffer_pages.append(block.page_idx)
            continue

        if block.block_type in _ATOMIC_BLOCKS:
            flush_text()
            if block.block_type == "table":
                raw_text = block.text.strip()
                # 表注进正文：模型检索到表格时能直接看到「这是一张表 + 表注」，
                # 也让表注进入 embed_text；没有表注时保留裸标记，避免空冒号。
                caption = str(block.meta.get("caption") or "").strip().replace("\n", " ")
                marker = f"【表: {caption}】" if caption else "【表】"
                text = f"{marker}\n{raw_text}" if raw_text else ""
                extra = {"table": _table_meta(block)}
            else:
                text = block.text.strip()
                extra = {"code": {"language": block.meta.get("language", "text")}}
            if text:
                chunks.append(
                    _make_chunk(
                        document,
                        heading_path,
                        text,
                        block.block_type,
                        strategy,
                        images,
                        [block.page_idx] if block.page_idx is not None else [],
                        extra,
                    )
                )
            continue

        pieces = (
            [_text_with_image_markers(block, document)]
            if block.asset_refs
            else _split_text(block.text, config.max_tokens, counter)
        )
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            piece_tokens = counter.count(piece)
            if buffer and buffer_tokens + piece_tokens > config.max_tokens:
                flush_text()
            buffer.append(piece)
            buffer_tokens += piece_tokens
            buffer_images.extend(images)
            if block.page_idx is not None:
                buffer_pages.append(block.page_idx)

    flush_text()
    return chunks


def _make_chunk(
    document: ParsedDocument,
    heading_path: tuple[str, ...],
    text: str,
    block_type: str,
    strategy: str,
    images: list[dict[str, str]],
    pages: list[int],
    extra: dict[str, Any],
) -> dict[str, Any]:
    path = list(heading_path)
    metadata: dict[str, Any] = {
        "strategy": strategy,
        "source_type": document.source_type,
        "parser": document.parser,
    }
    if images:
        metadata["images"] = _dedupe_images(images)
    metadata.update(extra)
    return {
        "chunk_id": "",
        "doc_id": document.doc_id,
        "text": text,
        "embed_text": _embed_text(path, text),
        "heading_path": path,
        "block_type": block_type,
        "parent_chunk_id": None,
        "chunk_index": 0,
        "total_chunks": 0,
        "page_start": min(pages) if pages else None,
        "page_end": max(pages) if pages else None,
        "metadata": metadata,
    }


def _merge_text_chunks(
    chunks: list[dict[str, Any]],
    counter: TokenCounter,
    config: ChunkConfig,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for chunk in chunks:
        if (
            merged
            and merged[-1]["block_type"] == "text"
            and chunk["block_type"] == "text"
            and merged[-1]["heading_path"] == chunk["heading_path"]
        ):
            combined = merged[-1]["text"] + "\n\n" + chunk["text"]
            if counter.count(combined) <= config.max_tokens:
                merged[-1]["text"] = combined
                merged[-1]["embed_text"] = _embed_text(merged[-1]["heading_path"], combined)
                merged[-1]["metadata"]["images"] = _dedupe_images(
                    merged[-1]["metadata"].get("images", []) + chunk["metadata"].get("images", [])
                )
                pages = [
                    page
                    for page in (merged[-1]["page_start"], merged[-1]["page_end"], chunk["page_start"], chunk["page_end"])
                    if page is not None
                ]
                merged[-1]["page_start"] = min(pages) if pages else None
                merged[-1]["page_end"] = max(pages) if pages else None
                continue
        merged.append(chunk)
    return merged


def _merge_small_sibling_text(
    chunks: list[dict[str, Any]],
    counter: TokenCounter,
    config: ChunkConfig,
) -> list[dict[str, Any]]:
    """把同一父 section 下过小的相邻文本 chunk 合并。

    不跨 code/table（它们保持原子），也不跨 chapter（parent 为空的 level-1 section）。
    """
    result: list[dict[str, Any]] = []
    index = 0
    while index < len(chunks):
        chunk = chunks[index]
        if chunk["block_type"] != "text" or len(chunk["heading_path"]) < 2:
            result.append(chunk)
            index += 1
            continue

        parent = chunk["heading_path"][:-1]
        group = [chunk]
        cursor = index + 1
        while cursor < len(chunks):
            nxt = chunks[cursor]
            if nxt["block_type"] != "text" or nxt["heading_path"][:-1] != parent:
                break
            group.append(nxt)
            cursor += 1

        result.extend(_merge_group_greedy(group, parent, counter, config))
        index = cursor
    return result


def _merge_group_greedy(
    group: list[dict[str, Any]],
    parent: list[str],
    counter: TokenCounter,
    config: ChunkConfig,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for chunk in group:
        if merged:
            previous = merged[-1]
            previous_tokens = counter.count(previous["text"])
            chunk_tokens = counter.count(chunk["text"])
            combined = previous["text"] + "\n\n" + chunk["text"]
            if (
                (previous_tokens < config.min_tokens or chunk_tokens < config.min_tokens)
                and counter.count(combined) <= config.max_tokens
            ):
                merged[-1] = _merge_pair(previous, chunk, parent)
                continue
        merged.append(chunk)
    return merged


def _merge_pair(first: dict[str, Any], second: dict[str, Any], parent: list[str]) -> dict[str, Any]:
    text = first["text"] + "\n\n" + second["text"]
    metadata = dict(first["metadata"])
    metadata["images"] = _dedupe_images(
        metadata.get("images", []) + second["metadata"].get("images", [])
    )
    sections = list(first["metadata"].get("merged_sections") or [])
    if not sections and first["heading_path"]:
        sections.append(first["heading_path"][-1])
    second_title = second["heading_path"][-1] if second["heading_path"] else ""
    if second_title and second_title not in sections:
        sections.append(second_title)
    if sections:
        metadata["merged_sections"] = sections
    pages = [
        page
        for page in (first["page_start"], first["page_end"], second["page_start"], second["page_end"])
        if page is not None
    ]
    return {
        **first,
        "text": text,
        "embed_text": _embed_text(parent, text),
        "heading_path": parent,
        "page_start": min(pages) if pages else None,
        "page_end": max(pages) if pages else None,
        "metadata": metadata,
    }


def _split_text(text: str, max_tokens: int, counter: TokenCounter, level: int = 0) -> list[str]:
    text = text.strip()
    if not text:
        return []
    max_tokens = max(1, max_tokens)
    if counter.count(text) <= max_tokens:
        return [text]
    if level >= len(_SEPARATORS):
        return _hard_split(text, max_tokens, counter)

    parts = [part for part in re.split(_SEPARATORS[level], text) if part and part.strip()]
    if len(parts) <= 1:
        return _split_text(text, max_tokens, counter, level + 1)

    chunks: list[str] = []
    buffer = ""
    for part in parts:
        candidate = f"{buffer}{part}" if buffer else part
        if buffer and counter.count(candidate) > max_tokens:
            chunks.extend(_split_text(buffer, max_tokens, counter, level + 1))
            buffer = part
        else:
            buffer = candidate
    if buffer:
        chunks.extend(_split_text(buffer, max_tokens, counter, level + 1))
    return chunks


def _hard_split(text: str, max_tokens: int, counter: TokenCounter) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        low = start + 1
        high = len(text)
        best = low
        while low <= high:
            middle = (low + high) // 2
            if counter.count(text[start:middle]) <= max_tokens:
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        chunks.append(text[start:best])
        start = best
    return [chunk for chunk in chunks if chunk]


def _assign_ids(chunks: list[dict[str, Any]], doc_id: str, strategy: str, config: ChunkConfig) -> None:
    total = len(chunks)
    for index, chunk in enumerate(chunks):
        chunk["chunk_index"] = index
        chunk["total_chunks"] = total
        payload = {
            "doc_id": doc_id,
            "index": index,
            "strategy": strategy,
            "max_tokens": config.max_tokens,
            "heading_path": chunk["heading_path"],
            "block_type": chunk["block_type"],
            "text": chunk["text"],
        }
        digest = hashlib.sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
        chunk["chunk_id"] = f"ch_{digest}"


def _text_with_image_markers(block: Block, document: ParsedDocument) -> str:
    """把段落里的内联图统一成「【图: 图注】」，保证图标记与 asset 元数据同块。

    Markdown/HTML 的段落可能保留原始图片语法，DOCX 的图片只挂在 asset_refs 上、
    正文里没有标记。这里按 asset uri 回绑：正文中能匹配的原地替换，匹配不到的
    在段末补标记——否则模型检索到这段只知道有图，却看不到位置和图注。
    """
    by_uri: dict[str, Any] = {}
    for ref in block.asset_refs:
        asset = document.assets.get(ref)
        if asset is not None:
            by_uri[asset.uri] = asset

    used: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        asset = by_uri.get(match.group(1))
        if asset is None:
            return match.group(0)
        used.add(asset.uri)
        return _image_marker(asset.caption)

    text = _MARKDOWN_IMAGE_RE.sub(replace, block.text)
    for uri, asset in by_uri.items():
        if uri not in used:
            text += f"\n{_image_marker(asset.caption)}"
    return text


def _image_marker(caption: str | None) -> str:
    caption = (caption or "").strip()
    return f"【图: {caption}】" if caption else "【图】"


def _images_for_block(document: ParsedDocument, block: Block) -> list[dict[str, str]]:
    images: list[dict[str, str]] = []
    for ref in block.asset_refs:
        asset = document.assets.get(ref)
        if asset is not None:
            images.append({"url": asset.uri, "description": asset.caption or ""})
    return images


def _table_meta(block: Block) -> dict[str, Any]:
    return {
        key: block.meta[key]
        for key in ("format", "caption", "raw_html", "n_rows", "n_cols")
        if key in block.meta
    }


def _dedupe_images(images: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    result: list[dict[str, str]] = []
    for image in images:
        url = image.get("url", "")
        if url and url not in seen:
            seen.add(url)
            result.append(image)
    return result


def _embed_text(heading_path: list[str], text: str) -> str:
    return f"{' > '.join(heading_path)}\n{text}" if heading_path else text


def _write_chunks(chunks: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def _overall_status(parse_results: list[dict[str, Any]], chunk_results: list[dict[str, Any]]) -> str:
    results = list(parse_results) + list(chunk_results)
    if not results:
        return "failed"
    if all(result["status"] == "ok" for result in results):
        return "ok"
    if any(result["status"] == "ok" for result in results):
        return "partial"
    return "failed"
