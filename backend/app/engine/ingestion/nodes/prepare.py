"""入口节点：枚举一次上传目录，按后缀分组，产出文件路径。

不做内容读取/hash/语言判断；只看路径存在性与后缀。其余后缀一律 unknown。
"""

from __future__ import annotations

from pathlib import Path

from app.engine.core import logger
from app.engine.core.knowledge import knowledge_collection_name_for_kb
from app.engine.ingestion.ir import failed_result
from app.engine.ingestion.pipeline.state import IngestionState
from app.engine.ingestion.utils.formats import SUFFIX_TO_TYPE


def prepare(state: IngestionState) -> dict:
    raw_upload_dir = state.get("upload_dir") or ""
    upload_dir = Path(raw_upload_dir)
    kb_id = str(state.get("kb_id") or "")
    # 物理 collection 只由 kb_id 决定；没有绑定 KB 时留空，index 会明确失败
    collection = knowledge_collection_name_for_kb(kb_id) if kb_id else ""
    if not upload_dir.is_dir():
        return {
            "files_by_type": {},
            "knowledge_collection": collection,
            "results": [failed_result(raw_upload_dir, "", f"上传目录不存在: {raw_upload_dir}")],
        }

    work_dir = Path(state.get("work_dir") or upload_dir / "_ingest")
    work_dir.mkdir(parents=True, exist_ok=True)
    work_dir_resolved = work_dir.resolve()

    files_by_type: dict[str, list[str]] = {}
    for path in sorted(upload_dir.iterdir()):
        if not path.is_file():
            continue
        resolved = path.resolve()
        if resolved == work_dir_resolved or work_dir_resolved in resolved.parents:
            continue
        source_type = SUFFIX_TO_TYPE.get(path.suffix.lower(), "unknown")
        files_by_type.setdefault(source_type, []).append(str(path))

    if not files_by_type:
        return {
            "upload_dir": str(upload_dir),
            "work_dir": str(work_dir),
            "files_by_type": {},
            "knowledge_collection": collection,
            "results": [failed_result(str(upload_dir), "", "上传目录没有文件")],
        }

    logger.info(
        "prepare: " + ", ".join(f"{name}={len(paths)}" for name, paths in sorted(files_by_type.items()))
    )
    return {
        "upload_dir": str(upload_dir),
        "work_dir": str(work_dir),
        "files_by_type": files_by_type,
        "knowledge_collection": collection,
        "results": [],
    }
