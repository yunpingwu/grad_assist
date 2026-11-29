"""请求体预检：超过 Content-Length 上限直接 413，小请求放行。"""

from __future__ import annotations

import asyncio

from starlette.requests import Request
from starlette.responses import Response

from app.engine.config import knowledge_config
from app.web.core.limits import enforce_request_size


def _request(content_length: str | None) -> Request:
    headers = []
    if content_length is not None:
        headers.append((b"content-length", content_length.encode()))
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/upload",
            "headers": headers,
            "query_string": b"",
        }
    )


async def _ok(_request: Request) -> Response:
    return Response(status_code=200)


def test_rejects_oversized_content_length(monkeypatch) -> None:
    monkeypatch.setattr(knowledge_config, "max_request_mb", 1)

    response = asyncio.run(enforce_request_size(_request(str(2 * 1024 * 1024)), _ok))

    assert response.status_code == 413
    assert "请求体超过" in response.body.decode()


def test_allows_small_and_missing_content_length(monkeypatch) -> None:
    monkeypatch.setattr(knowledge_config, "max_request_mb", 1)

    assert asyncio.run(enforce_request_size(_request("1024"), _ok)).status_code == 200
    assert asyncio.run(enforce_request_size(_request(None), _ok)).status_code == 200


def test_malformed_content_length_is_ignored(monkeypatch) -> None:
    monkeypatch.setattr(knowledge_config, "max_request_mb", 1)

    assert asyncio.run(enforce_request_size(_request("not-a-number"), _ok)).status_code == 200
