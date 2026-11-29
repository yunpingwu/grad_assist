"""任务产物文件浏览：目录列表与沙箱内文件读取。"""

from __future__ import annotations

from pathlib import Path

from app.engine.core.paths import MATERIAL_ROOT


def files(task_id: str, textbook_name: str) -> list[dict]:
    """列出某任务的全部落盘文件。"""
    root = (MATERIAL_ROOT / textbook_name / task_id).resolve()
    if not root.is_dir():
        return []
    return [
        {"filename": p.name, "rel_path": p.relative_to(root).as_posix(), "size": p.stat().st_size}
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.name.endswith(".tmp")
    ]


def read_file(task_id: str, textbook_name: str, path: str) -> dict:
    """读取文件内容供前端预览；路径校验与 ``tools/files.py`` 同一策略。"""
    root = (MATERIAL_ROOT / textbook_name / task_id).resolve()
    # 路径防线：拒绝绝对路径 / `..` 逃逸 / symlink 逃逸（与 tools/files.py 同一策略）
    if not path or "\x00" in path or Path(path).is_absolute():
        raise ValueError(f"文件名非法（须为非空相对路径）: {path!r}")
    target = root
    for part in Path(path).parts:
        if part in ("", ".", ".."):
            raise ValueError(f"非法路径片段: {path!r}")
        target = (target / part).resolve(strict=False)
        if target != root and not target.is_relative_to(root):
            raise ValueError(f"路径越出任务沙箱: {path!r}")
    if not target.is_file():
        raise FileNotFoundError(f"文件不存在: {path}")
    return {"path": path, "content": target.read_text(encoding="utf-8")}
