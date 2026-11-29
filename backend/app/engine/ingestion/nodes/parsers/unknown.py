"""未知格式兜底节点：按路径逐条失败，不静默跳过。"""

from __future__ import annotations

from pathlib import Path

from app.engine.ingestion.ir import doc_id_for, failed_result
from app.engine.ingestion.pipeline.state import ParserState


def parse_unknown(state: ParserState) -> dict:
    upload_dir = Path(state["upload_dir"])
    kb_id = state.get("kb_id", "")
    return {
        "results": [
            failed_result(
                str(path),
                doc_id_for(Path(path), upload_dir, kb_id),
                f"不支持的格式: {Path(path).suffix or '<无扩展名>'}",
            )
            for path in state["paths"]
        ]
    }
