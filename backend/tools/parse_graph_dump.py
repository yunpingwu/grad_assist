"""调试探针：对一次上传目录跑摄入图，打印 IR / chunk / 索引摘要。

用法（在 backend/ 下）：
    uv run python -m tools.parse_graph_dump path/to/upload_dir --work-dir /tmp/ingest
    uv run python -m tools.parse_graph_dump path/to/upload_dir --work-dir /tmp/ingest --stage finalize
    uv run python -m tools.parse_graph_dump path/to/upload_dir --work-dir /tmp/ingest --stage index --kb-id <kb_id>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from app.engine.ingestion.ir import load_ir
from app.engine.ingestion.pipeline.graph import build_ingestion_graph


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upload_dir", help="一次上传的暂存目录")
    parser.add_argument("--work-dir", default=None, help="产物目录；缺省用临时目录")
    parser.add_argument("--kb-id", default=None, help="绑定知识库；index 阶段必须，决定物理 collection")
    parser.add_argument(
        "--stage",
        choices=("finalize", "chunk", "enrich", "index"),
        default="chunk",
        help="跑到哪一步：finalize=只解析；chunk=解析+切分；enrich=校验；index=写 Milvus",
    )
    args = parser.parse_args()
    if args.stage == "index" and not args.kb_id:
        parser.error("--stage index 必须指定 --kb-id（collection 由 kb_id 决定）")

    work_dir = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="ingestion-"))
    graph = build_ingestion_graph(stop_after=args.stage)
    inputs = {"upload_dir": args.upload_dir, "work_dir": str(work_dir)}
    if args.kb_id:
        inputs["kb_id"] = args.kb_id
    out = asyncio.run(graph.ainvoke(inputs))

    if args.stage == "finalize":
        for ir_path in out.get("ir_paths") or []:
            print(json.dumps(load_ir(Path(ir_path)).to_dict(), ensure_ascii=False, indent=2))
    else:
        result_key = {
            "chunk": "chunk_results",
            "enrich": "enrich_results",
            "index": "index_results",
        }[args.stage]
        for result in out.get(result_key) or []:
            print(json.dumps(result, ensure_ascii=False, indent=2))

    for result in out.get("results") or []:
        if result.get("status") != "ok":
            print(json.dumps(result, ensure_ascii=False, indent=2))

    print(
        f"status={out.get('status')} collection={out.get('knowledge_collection')} "
        f"kb_id={args.kb_id or '-'} work_dir={work_dir}"
    )
    return 0 if out.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
