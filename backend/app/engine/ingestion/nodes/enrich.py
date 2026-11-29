"""切分后的增强节点：当前只做确定性透传（校验 + 统计）。

为什么先占住这个位置：索引前需要一道「chunk 产物是否符合索引契约」的检查，
同时把增强配置与统计留痕到 ``enrich_manifest.json``；视觉/文本模型增强接入后
原地替换实现即可，图拓扑不变。

校验只覆盖 index 真正依赖的字段（chunk_id/doc_id/text/embed_text），不复制
chunk 的生成逻辑；任一字段缺失或 chunk_id 重复即整份文档 failed，并把它从
``enriched_chunk_paths`` 里剔除——index 只消费这份清单，坏文档不会白耗 embedding。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from app.engine.core import logger
from app.engine.ingestion.ir import write_json_atomic
from app.engine.ingestion.pipeline.state import IngestionState

_REQUIRED_FIELDS = ("chunk_id", "doc_id", "text", "embed_text")


def enrich(state: IngestionState) -> dict:
    chunk_paths = state.get("chunk_paths") or []
    enriched_paths: list[str] = []
    results: list[dict[str, Any]] = []

    for chunk_path_str in chunk_paths:
        chunk_path = Path(chunk_path_str)
        doc_id = chunk_path.parent.name
        try:
            chunks = _read_chunks(chunk_path)
            _validate_chunks(chunks)
            manifest = _manifest(doc_id, chunks)
            manifest_path = chunk_path.with_name("enrich_manifest.json")
            write_json_atomic(manifest_path, manifest)
        except (OSError, ValueError) as exc:
            logger.warning(f"增强失败: {chunk_path}: {exc}")
            results.append(
                {
                    "doc_id": doc_id,
                    "status": "failed",
                    "chunk_path": str(chunk_path),
                    "manifest_path": None,
                    "chunk_count": 0,
                    "image_count": 0,
                    "error": str(exc),
                }
            )
            continue

        enriched_paths.append(str(chunk_path))
        results.append(
            {
                "doc_id": doc_id,
                "status": "ok",
                "chunk_path": str(chunk_path),
                "manifest_path": str(manifest_path),
                "chunk_count": manifest["chunk_count"],
                "image_count": manifest["image_count"],
                "error": None,
            }
        )

    status = _overall_status(
        state.get("results") or [],
        state.get("chunk_results") or [],
        results,
    )
    logger.info(f"enrich: {len(results)} 份文档, status={status}")
    return {"enriched_chunk_paths": enriched_paths, "enrich_results": results, "status": status}


def _read_chunks(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _validate_chunks(chunks: list[dict[str, Any]]) -> None:
    if not chunks:
        raise ValueError("chunks.jsonl 为空")
    seen: set[str] = set()
    for index, chunk in enumerate(chunks):
        missing = [field for field in _REQUIRED_FIELDS if not str(chunk.get(field) or "").strip()]
        if missing:
            raise ValueError(f"第 {index} 个 chunk 缺少字段: {', '.join(missing)}")
        chunk_id = str(chunk["chunk_id"])
        if chunk_id in seen:
            raise ValueError(f"chunk_id 重复: {chunk_id}")
        seen.add(chunk_id)


def _manifest(doc_id: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    block_types = Counter(str(chunk.get("block_type") or "text") for chunk in chunks)
    image_count = sum(len((chunk.get("metadata") or {}).get("images") or []) for chunk in chunks)
    return {
        "doc_id": doc_id,
        "chunk_count": len(chunks),
        "block_types": dict(sorted(block_types.items())),
        "image_count": image_count,
        # 当前版本没有真正调用模型；字段留痕，方便后续区分「透传」与「已增强」
        "enrichment": "passthrough",
    }


def _overall_status(*result_groups: list[dict[str, Any]]) -> str:
    results = [result for group in result_groups for result in group]
    if not results:
        return "failed"
    if all(result["status"] == "ok" for result in results):
        return "ok"
    if any(result["status"] == "ok" for result in results):
        return "partial"
    return "failed"
