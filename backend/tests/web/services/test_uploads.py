"""上传目录清理：删 task/KB 目录，拒绝上传根之外的路径。"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.web.services.ingest import uploads


def test_remove_task_and_kb_dirs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(uploads, "UPLOAD_ROOT", tmp_path)
    task_files = tmp_path / "1" / "kb_x" / "t1" / "files"
    task_files.mkdir(parents=True)
    (task_files / "a.md").write_text("x", encoding="utf-8")

    uploads.remove_task_files(task_files)
    assert not (tmp_path / "1" / "kb_x" / "t1").exists()
    # 最后一个任务删完后，空的 kb/owner 目录也一并清掉
    assert not (tmp_path / "1" / "kb_x").exists()

    kb_dir = tmp_path / "1" / "kb_y"
    (kb_dir / "t2" / "files").mkdir(parents=True)
    uploads.remove_kb_files(1, "kb_y")
    assert not kb_dir.exists()


def test_remove_rejects_path_outside_upload_root(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(uploads, "UPLOAD_ROOT", tmp_path / "uploads")

    with pytest.raises(ValueError):
        uploads.remove_task_files(tmp_path / "elsewhere" / "files")
