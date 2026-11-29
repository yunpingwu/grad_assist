"""摄入 IR 契约：解析产物的数据结构、构造器与读取/落盘函数。

`document.py` 负责数据契约，`errors.py` 放解析/IR 校验异常；节点与 parser
从这里导入，不直接依赖内部文件名，方便后续继续拆分 IR 子结构。
"""

from app.engine.ingestion.ir.document import (
    Asset,
    Block,
    DocumentBuilder,
    HeadingNode,
    ParsedDocument,
    doc_id_for,
    failed_result,
    load_ir,
    ok_result,
    write_ir,
    write_json_atomic,
)
from app.engine.ingestion.ir.errors import IngestionError, ParseError

__all__ = [
    "Asset",
    "Block",
    "DocumentBuilder",
    "HeadingNode",
    "IngestionError",
    "ParseError",
    "ParsedDocument",
    "doc_id_for",
    "failed_result",
    "load_ir",
    "ok_result",
    "write_ir",
    "write_json_atomic",
]
