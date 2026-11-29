"""纯文本并行解析节点：一批同格式文件，按空行切段落。"""

from __future__ import annotations

import re
from pathlib import Path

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


def parse_txt(state: ParserState) -> dict:
    work_dir = Path(state["work_dir"])
    upload_dir = Path(state["upload_dir"])
    kb_id = state.get("kb_id", "")
    ir_paths: list[str] = []
    results: list[dict] = []

    for raw_path in state["paths"]:
        path = Path(raw_path)
        doc_id = doc_id_for(path, upload_dir, kb_id)
        try:
            text = path.read_text(encoding="utf-8")
            if text.startswith("﻿"):
                text = text[1:]
            if not text.strip():
                raise IngestionError(f"纯文本为空: {path}")

            builder = DocumentBuilder(
                doc_id=doc_id,
                source_path=str(path),
                source_type="txt",
                parser="text",
            )
            for paragraph in re.split(r"\n\s*\n", text):
                if paragraph.strip():
                    builder.paragraph(paragraph.strip())
            document = builder.build()
            ir_path = write_ir(document, work_dir / doc_id / "ir.json")
        except (IngestionError, OSError, UnicodeDecodeError) as exc:
            logger.warning(f"纯文本解析失败: {path}: {exc}")
            results.append(failed_result(str(path), doc_id, f"纯文本解析失败: {exc}"))
            continue
        ir_paths.append(str(ir_path))
        results.append(ok_result(str(path), doc_id, ir_path))

    return {"ir_paths": ir_paths, "results": results}
