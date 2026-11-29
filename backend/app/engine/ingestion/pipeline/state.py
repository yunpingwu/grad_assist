"""摄入流水线状态：只放路径和小结果，不放 IR/chunk 正文。

upload_dir 是一次上传暂存目录；files_by_type 是 prepare 按后缀分组后的路径；
parser 逐文件写 ir.json 并回传路径，state 里的数据量与文件大小无关。
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class ParserState(TypedDict):
    """Send 给格式节点的最小载荷：一批同格式文件路径 + 产物目录 + 所属 KB。"""

    paths: list[str]
    work_dir: str
    upload_dir: str
    kb_id: str


class IngestionState(TypedDict, total=False):
    upload_dir: str
    work_dir: str
    # 绑定的知识库；index 的硬前置，缺失时 collection 无法确定、节点直接失败
    kb_id: str

    # prepare 产出：{"md": [path, ...], "pdf": [...], "unknown": [...]}
    files_by_type: dict[str, list[str]]

    # parser 产出；并行分支用 reducer 合并
    ir_paths: Annotated[list[str], operator.add]
    results: Annotated[list[dict], operator.add]  # {path, doc_id, status, ir_path, error}

    # chunk 产出
    chunk_paths: Annotated[list[str], operator.add]
    chunk_results: Annotated[list[dict], operator.add]  # {doc_id, status, chunk_path, ...}

    # enrich 产出：校验通过的 chunk 文件；index 优先读它，缺失时回退 chunk_paths
    enriched_chunk_paths: list[str]
    enrich_results: Annotated[list[dict], operator.add]

    # index 产出
    knowledge_collection: str
    index_results: Annotated[list[dict], operator.add]

    status: str
