"""解析产物的唯一契约：ParsedDocument + DocumentBuilder。

parser 只负责「格式 → builder 调用」；block_id、标题树、parent_id、不变量校验
集中在 ``DocumentBuilder.build()``，避免每个格式重复实现。IR 落盘为 JSON，
state 只传路径，不把正文放进 LangGraph checkpoint。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.engine.ingestion.ir.errors import ParseError

IR_VERSION = "1"

BlockType = Literal["title", "paragraph", "list", "table", "image", "code", "equation", "qa"]
_BLOCK_TYPES = {"title", "paragraph", "list", "table", "image", "code", "equation", "qa"}


@dataclass(slots=True)
class Block:
    block_type: BlockType = "paragraph"
    text: str = ""
    block_id: str = ""
    level: int | None = None
    page_idx: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    parent_id: str | None = None
    asset_refs: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Asset:
    asset_id: str
    kind: str
    uri: str
    caption: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class HeadingNode:
    block_id: str | None
    title: str
    level: int
    page_idx: int | None = None
    children: list[HeadingNode] = field(default_factory=list)


@dataclass(slots=True)
class ParsedDocument:
    doc_id: str
    source_path: str
    source_type: str
    title: str
    blocks: list[Block]
    heading_tree: HeadingNode
    assets: dict[str, Asset]
    warnings: list[str] = field(default_factory=list)
    parser: str = ""
    ir_version: str = IR_VERSION
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParsedDocument:
        return cls(
            doc_id=data["doc_id"],
            source_path=data.get("source_path", ""),
            source_type=data.get("source_type", "unknown"),
            title=data.get("title", ""),
            blocks=[_block_from_dict(block) for block in data.get("blocks") or []],
            heading_tree=_heading_from_dict(
                data.get("heading_tree")
                or {"block_id": None, "title": data.get("title", ""), "level": 0, "children": []}
            ),
            assets={key: _asset_from_dict(value) for key, value in (data.get("assets") or {}).items()},
            warnings=list(data.get("warnings") or []),
            parser=data.get("parser", ""),
            ir_version=data.get("ir_version", IR_VERSION),
            meta=dict(data.get("meta") or {}),
        )


class DocumentBuilder:
    """按步骤构造 ParsedDocument；build() 时统一分配 ID/标题树并校验。"""

    def __init__(
        self,
        *,
        doc_id: str,
        source_path: str,
        source_type: str,
        title: str = "",
        parser: str = "",
    ) -> None:
        self.doc_id = doc_id
        self.source_path = source_path
        self.source_type = source_type
        self._title_explicit = bool(title)
        self.title = title or Path(source_path).stem
        self.parser = parser
        self.blocks: list[Block] = []
        self.assets: dict[str, Asset] = {}
        self.warnings: list[str] = []
        self.meta: dict[str, Any] = {}

    def heading(
        self,
        text: str,
        level: int,
        page_idx: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> DocumentBuilder:
        normalized = text.strip()
        if level == 1 and not self._title_explicit:
            self.title = normalized
        self.blocks.append(Block(block_type="title", text=normalized, level=level, page_idx=page_idx, bbox=bbox))
        return self

    def paragraph(
        self,
        text: str,
        asset_refs: list[str] | None = None,
        page_idx: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> DocumentBuilder:
        self.blocks.append(
            Block(
                block_type="paragraph",
                text=text,
                asset_refs=asset_refs or [],
                page_idx=page_idx,
                bbox=bbox,
                meta=meta or {},
            )
        )
        return self

    def list(
        self,
        text: str,
        ordered: bool | None = None,
        page_idx: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> DocumentBuilder:
        meta = {} if ordered is None else {"ordered": ordered}
        self.blocks.append(Block(block_type="list", text=text, page_idx=page_idx, bbox=bbox, meta=meta))
        return self

    def code(
        self,
        text: str,
        language: str = "text",
        page_idx: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> DocumentBuilder:
        self.blocks.append(
            Block(
                block_type="code",
                text=text,
                page_idx=page_idx,
                bbox=bbox,
                meta={"language": language or "text"},
            )
        )
        return self

    def table(
        self,
        text: str,
        caption: str | None = None,
        page_idx: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> DocumentBuilder:
        table_meta = {"format": "markdown", **(meta or {})}
        if caption:
            table_meta["caption"] = caption
        self.blocks.append(Block(block_type="table", text=text, page_idx=page_idx, bbox=bbox, meta=table_meta))
        return self

    def image(
        self,
        uri: str,
        caption: str | None = None,
        page_idx: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        meta: dict[str, Any] | None = None,
        asset_meta: dict[str, Any] | None = None,
    ) -> DocumentBuilder:
        asset = self.asset(uri, caption, asset_meta)
        block_meta = dict(meta or {})
        if caption:
            block_meta.setdefault("caption", caption)
        self.blocks.append(
            Block(
                block_type="image",
                text=caption or "",
                asset_refs=[asset.asset_id],
                page_idx=page_idx,
                bbox=bbox,
                meta=block_meta,
            )
        )
        return self

    def equation(
        self,
        text: str,
        latex: bool = True,
        page_idx: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> DocumentBuilder:
        self.blocks.append(
            Block(
                block_type="equation",
                text=text,
                page_idx=page_idx,
                bbox=bbox,
                meta={"format": "latex" if latex else "text"},
            )
        )
        return self

    def asset(self, uri: str, caption: str | None = None, meta: dict[str, Any] | None = None) -> Asset:
        asset_id = "img_" + hashlib.sha1(uri.encode()).hexdigest()[:12]
        asset = Asset(asset_id=asset_id, kind="image", uri=uri, caption=caption, meta=meta or {})
        self.assets[asset_id] = asset
        return asset

    def build(self) -> ParsedDocument:
        if not self.blocks:
            self.warnings.append("empty_document")
        if any(block.block_type == "code" and not block.text.strip() for block in self.blocks):
            self.warnings.append("empty_code_block")

        for index, block in enumerate(self.blocks):
            _validate_block(block, index, self.assets)
            block.block_id = _make_block_id(self.doc_id, index, block)
            block.parent_id = None

        heading_tree = _build_heading_tree(self.blocks, self.title)
        if not self.title:
            self.title = next(
                (block.text for block in self.blocks if block.block_type == "title" and block.level == 1),
                Path(self.source_path).stem,
            )
            heading_tree.title = self.title

        return ParsedDocument(
            doc_id=self.doc_id,
            source_path=self.source_path,
            source_type=self.source_type,
            title=self.title,
            blocks=self.blocks,
            heading_tree=heading_tree,
            assets=self.assets,
            warnings=self.warnings,
            parser=self.parser,
            meta=self.meta,
        )


def doc_id_for(path: Path, upload_dir: Path | None = None, kb_id: str = "") -> str:
    """``sha1(kb_id + 相对上传目录路径)``；不读内容，保证同一 KB 内稳定。

    必须把 kb_id 算进去：同一份文件灌进两个 KB 是两份文档，否则 PG 的 doc_id
    主键会让后一次登记命中前一个 KB 的行。
    """
    relative = Path(path.name)
    if upload_dir is not None:
        try:
            relative = path.resolve().relative_to(upload_dir.resolve())
        except ValueError:
            pass
    basis = f"{kb_id}:{relative.as_posix()}" if kb_id else relative.as_posix()
    return hashlib.sha1(basis.encode()).hexdigest()[:16]


def ok_result(path: str, doc_id: str, ir_path: Path) -> dict:
    return {
        "path": path,
        "doc_id": doc_id,
        "status": "ok",
        "ir_path": str(ir_path),
        "error": None,
    }


def failed_result(path: str, doc_id: str, error: str) -> dict:
    return {
        "path": path,
        "doc_id": doc_id,
        "status": "failed",
        "ir_path": None,
        "error": error,
    }


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def write_ir(document: ParsedDocument, path: Path) -> Path:
    write_json_atomic(path, document.to_dict())
    return path


def load_ir(path: Path) -> ParsedDocument:
    return ParsedDocument.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _validate_block(block: Block, index: int, assets: dict[str, Asset]) -> None:
    if block.block_type not in _BLOCK_TYPES:
        raise ParseError(f"第 {index} 个块的 block_type 非法: {block.block_type}")
    if block.page_idx is not None and block.page_idx < 0:
        raise ParseError(f"第 {index} 个块的 page_idx 非法: {block.page_idx}")
    if block.bbox is not None and len(block.bbox) != 4:
        raise ParseError(f"第 {index} 个块的 bbox 非法: {block.bbox}")

    if block.block_type == "title":
        if block.level is None or not 1 <= block.level <= 6:
            raise ParseError(f"第 {index} 个标题的 level 非法: {block.level}")
        if not block.text.strip():
            raise ParseError(f"第 {index} 个标题为空")
    elif block.block_type == "table":
        if not block.text.strip():
            raise ParseError(f"第 {index} 个表格为空")
        if block.meta.get("format", "markdown") not in {"markdown", "html", "text"}:
            raise ParseError(f"第 {index} 个表格的 format 非法: {block.meta.get('format')}")
    elif block.block_type == "code":
        block.meta.setdefault("language", "text")
    elif block.block_type == "image":
        if not block.asset_refs:
            raise ParseError(f"第 {index} 个图片块没有 asset_refs")
    elif block.block_type == "equation":
        if not block.text.strip():
            raise ParseError(f"第 {index} 个公式为空")
        block.meta.setdefault("format", "latex")

    for ref in block.asset_refs:
        if ref not in assets:
            raise ParseError(f"第 {index} 个块引用了不存在的 asset: {ref}")


def _build_heading_tree(blocks: list[Block], title: str) -> HeadingNode:
    root = HeadingNode(block_id=None, title=title, level=0)
    stack: list[HeadingNode] = [root]

    for block in blocks:
        if block.block_type == "title":
            level = block.level or 1
            while len(stack) > 1 and stack[-1].level >= level:
                stack.pop()
            parent = stack[-1]
            block.parent_id = parent.block_id
            node = HeadingNode(block_id=block.block_id, title=block.text, level=level, page_idx=block.page_idx)
            parent.children.append(node)
            stack.append(node)
        else:
            block.parent_id = stack[-1].block_id

    return root


def _make_block_id(doc_id: str, index: int, block: Block) -> str:
    basis = block.text or "|".join(block.asset_refs) or block.block_type
    normalized = re.sub(r"\s+", " ", basis).strip()
    digest = hashlib.sha1(f"{doc_id}|{index}|{block.block_type}|{normalized}".encode()).hexdigest()[:8]
    return f"blk_{index:05d}_{digest}"


def _block_from_dict(data: dict[str, Any]) -> Block:
    return Block(
        block_type=data.get("block_type", "paragraph"),
        text=data.get("text", ""),
        block_id=data.get("block_id", ""),
        level=data.get("level"),
        page_idx=data.get("page_idx"),
        bbox=tuple(data["bbox"]) if data.get("bbox") is not None else None,
        parent_id=data.get("parent_id"),
        asset_refs=list(data.get("asset_refs") or []),
        meta=dict(data.get("meta") or {}),
    )


def _asset_from_dict(data: dict[str, Any]) -> Asset:
    return Asset(
        asset_id=data["asset_id"],
        kind=data.get("kind", "image"),
        uri=data.get("uri", ""),
        caption=data.get("caption"),
        meta=dict(data.get("meta") or {}),
    )


def _heading_from_dict(data: dict[str, Any]) -> HeadingNode:
    return HeadingNode(
        block_id=data.get("block_id"),
        title=data.get("title", ""),
        level=int(data.get("level", 0)),
        page_idx=data.get("page_idx"),
        children=[_heading_from_dict(child) for child in data.get("children") or []],
    )
