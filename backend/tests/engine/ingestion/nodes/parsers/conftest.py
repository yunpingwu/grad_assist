"""parser 节点测试夹具：构造 Send 给格式节点的最小载荷。"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def parser_state():
    def _make(upload_dir: Path, work_dir: Path, paths: list[Path]) -> dict:
        return {
            "paths": [str(path) for path in paths],
            "work_dir": str(work_dir),
            "upload_dir": str(upload_dir),
        }

    return _make
