"""prepare：枚举一次上传目录、按后缀分组，不读文件内容。"""

from __future__ import annotations

from pathlib import Path

from app.engine.ingestion.nodes.prepare import prepare


def test_prepare_groups_by_suffix(upload_dir, work_dir) -> None:
    (upload_dir / "a.md").write_text("# A\n", encoding="utf-8")
    (upload_dir / "b.txt").write_text("正文\n", encoding="utf-8")
    (upload_dir / "c.bin").write_bytes(b"\x00")

    out = prepare({"upload_dir": str(upload_dir), "work_dir": str(work_dir)})

    assert out["files_by_type"] == {
        "md": [str(upload_dir / "a.md")],
        "txt": [str(upload_dir / "b.txt")],
        "unknown": [str(upload_dir / "c.bin")],
    }
    assert out["results"] == []
    assert Path(out["work_dir"]).is_dir()
    # 没有绑定 KB 时 collection 留空；index 会明确失败，不做上传目录 hash 兜底
    assert out["knowledge_collection"] == ""


def test_prepare_uses_kb_collection(upload_dir, work_dir) -> None:
    from app.engine.core.knowledge import knowledge_collection_name_for_kb

    (upload_dir / "a.md").write_text("# A\n", encoding="utf-8")

    out = prepare({"upload_dir": str(upload_dir), "work_dir": str(work_dir), "kb_id": "kb_test"})

    assert out["knowledge_collection"] == knowledge_collection_name_for_kb("kb_test")


def test_prepare_missing_upload_dir() -> None:
    out = prepare({"upload_dir": "/does/not/exist"})
    assert out["files_by_type"] == {}
    assert out["results"][0]["status"] == "failed"


def test_prepare_empty_upload_dir(upload_dir, work_dir) -> None:
    out = prepare({"upload_dir": str(upload_dir), "work_dir": str(work_dir)})
    assert out["files_by_type"] == {}
    assert out["results"][0]["error"] == "上传目录没有文件"


def test_prepare_skips_work_dir_inside_upload_dir(upload_dir) -> None:
    (upload_dir / "a.md").write_text("# A\n", encoding="utf-8")
    work_dir = upload_dir / "_ingest"
    work_dir.mkdir()
    (work_dir / "ignored.md").write_text("# ignored\n", encoding="utf-8")

    out = prepare({"upload_dir": str(upload_dir), "work_dir": str(work_dir)})

    assert out["files_by_type"] == {"md": [str(upload_dir / "a.md")]}
