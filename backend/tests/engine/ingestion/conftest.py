"""ingestion 测试共享夹具：所有测试只用 tmp_path，不依赖外部服务。"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def upload_dir(tmp_path: Path) -> Path:
    path = tmp_path / "upload"
    path.mkdir()
    return path


@pytest.fixture
def work_dir(tmp_path: Path) -> Path:
    return tmp_path / "work"
