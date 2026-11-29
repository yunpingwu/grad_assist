"""finalize：只汇总状态，不读 IR。"""

from __future__ import annotations

from app.engine.ingestion.nodes.finalize import finalize


def _result(status: str) -> dict:
    return {"path": "x", "doc_id": "d", "status": status, "ir_path": None, "error": None}


def test_all_ok() -> None:
    assert finalize({"results": [_result("ok"), _result("ok")], "ir_paths": ["a", "b"]})["status"] == "ok"


def test_partial() -> None:
    assert finalize({"results": [_result("ok"), _result("failed")]})["status"] == "partial"


def test_all_failed() -> None:
    assert finalize({"results": [_result("failed")]})["status"] == "failed"


def test_no_results() -> None:
    assert finalize({})["status"] == "failed"
