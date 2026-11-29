"""Web 测试默认关闭限流，避免用例之间共享计数；限流专项用例自行开启。"""

from __future__ import annotations

import pytest

from app.web.core import rate_limit


@pytest.fixture(autouse=True)
def _disable_rate_limit():
    rate_limit.limiter.enabled = False
    yield
    rate_limit.limiter.enabled = False
