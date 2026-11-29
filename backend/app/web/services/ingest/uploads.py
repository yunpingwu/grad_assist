"""知识库上传目录布局与清理。

布局：``{UPLOAD_ROOT}/{owner_id}/{kb_id}/{task_id}/{files,work}``。
删除 KB / 清空 KB 时按 KB 目录整棵删；成功任务只删自己的 task 目录，失败/部分
成功保留给重试。所有删除都先确认路径在上传根下，避免 DB 里的脏路径误删。
"""

from __future__ import annotations

import shutil
from pathlib import Path

from app.engine.core.paths import UPLOAD_ROOT


def remove_task_files(upload_dir: str | Path) -> None:
    """删除一个任务的 files/work 目录（upload_dir 是 .../task_id/files）。"""
    task_root = Path(upload_dir).resolve().parent
    _ensure_within_root(task_root)
    shutil.rmtree(task_root, ignore_errors=True)
    _remove_empty_parents(task_root.parent)


def remove_kb_files(owner_id: int, kb_id: str) -> None:
    """删除某个 KB 的全部上传与摄入产物。"""
    kb_root = (UPLOAD_ROOT / str(owner_id) / kb_id).resolve()
    _ensure_within_root(kb_root)
    shutil.rmtree(kb_root, ignore_errors=True)
    _remove_empty_parents(kb_root.parent)


def _remove_empty_parents(path: Path) -> None:
    """任务/KB 删完后顺手清空掉的 owner/kb 目录，避免 uploads 里堆空壳。"""
    root = UPLOAD_ROOT.resolve()
    while path != root and path.is_relative_to(root):
        try:
            path.rmdir()
        except OSError:
            return
        path = path.parent


def _ensure_within_root(path: Path) -> None:
    root = UPLOAD_ROOT.resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"上传目录越界: {path}")
