"""未知格式：按路径逐条失败，不静默跳过。"""

from __future__ import annotations

from app.engine.ingestion.nodes.parsers.unknown import parse_unknown


def test_unknown_parser_reports_suffix(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.bin"
    path.write_bytes(b"x")
    out = parse_unknown(parser_state(upload_dir, work_dir, [path]))
    assert out["results"][0]["status"] == "failed"
    assert ".bin" in out["results"][0]["error"]
