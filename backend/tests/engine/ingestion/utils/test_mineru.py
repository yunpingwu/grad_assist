"""MinerU 客户端：上传/轮询/下载解压/幂等/失败与 zip-slip。"""

from __future__ import annotations

import asyncio
import io
import zipfile

import httpx
import pytest

from app.engine.ingestion.utils.mineru import MineruClient, MineruError


def _zip_bytes(entries: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def _handler(calls: dict, zip_payload: bytes, fail_first_poll: bool = False):
    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/v4/file-urls/batch":
            calls["post"] = calls.get("post", 0) + 1
            batch = calls["post"]
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {"batch_id": f"b{batch}", "file_urls": [f"https://upload.test/{batch}"]},
                },
            )
        if request.method == "PUT" and request.url.host == "upload.test":
            return httpx.Response(200)
        if request.method == "GET" and request.url.path.startswith("/api/v4/extract-results/batch/"):
            calls["poll"] = calls.get("poll", 0) + 1
            if fail_first_poll and calls["poll"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "extract_result": [
                                {"file_name": "a.pdf", "state": "failed", "err_msg": "mock failure"}
                            ]
                        },
                    },
                )
            batch = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "extract_result": [
                            {
                                "file_name": "a.pdf",
                                "state": "done",
                                "full_zip_url": f"https://download.test/{batch}.zip",
                            }
                        ]
                    },
                },
            )
        if request.method == "GET" and request.url.host == "download.test":
            return httpx.Response(200, content=zip_payload)
        return httpx.Response(404)

    return handle


def test_parse_batch_downloads_and_extracts(tmp_path) -> None:
    calls: dict = {}
    client = MineruClient(
        base_url="https://mineru.test",
        token="t",
        transport=httpx.MockTransport(_handler(calls, _zip_bytes({"full.md": "# parsed"}))),
    )
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.7")

    out = asyncio.run(client.parse_batch([pdf], tmp_path / "out", names=["a"]))

    assert out == [str(tmp_path / "out" / "a")]
    assert (tmp_path / "out" / "a" / "full.md").read_text(encoding="utf-8") == "# parsed"
    assert calls["post"] == 1


def test_parse_batch_skips_existing_output(tmp_path) -> None:
    calls: dict = {}
    client = MineruClient(
        base_url="https://mineru.test",
        token="t",
        transport=httpx.MockTransport(_handler(calls, _zip_bytes({"full.md": "# parsed"}))),
    )
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.7")
    (tmp_path / "out" / "a").mkdir(parents=True)
    (tmp_path / "out" / "a" / "full.md").write_text("# cached", encoding="utf-8")

    out = asyncio.run(client.parse_batch([pdf], tmp_path / "out", names=["a"]))

    assert out == [str(tmp_path / "out" / "a")]
    assert calls.get("post", 0) == 0


def test_parse_batch_retries_failed_file(tmp_path) -> None:
    calls: dict = {}
    client = MineruClient(
        base_url="https://mineru.test",
        token="t",
        transport=httpx.MockTransport(
            _handler(calls, _zip_bytes({"full.md": "# parsed"}), fail_first_poll=True)
        ),
    )
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.7")

    out = asyncio.run(client.parse_batch([pdf], tmp_path / "out", names=["a"], max_retries=2))

    assert out == [str(tmp_path / "out" / "a")]
    assert calls["post"] == 2


def test_missing_full_md_raises(tmp_path) -> None:
    calls: dict = {}
    client = MineruClient(
        base_url="https://mineru.test",
        token="t",
        transport=httpx.MockTransport(_handler(calls, _zip_bytes({"other.txt": "x"}))),
    )
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.7")

    with pytest.raises(MineruError, match="缺少 full.md"):
        asyncio.run(client.parse_batch([pdf], tmp_path / "out", names=["a"]))
    assert not (tmp_path / "out" / "a").exists()


def test_zip_slip_is_rejected(tmp_path) -> None:
    calls: dict = {}
    client = MineruClient(
        base_url="https://mineru.test",
        token="t",
        transport=httpx.MockTransport(_handler(calls, _zip_bytes({"../evil.md": "x"}))),
    )
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.7")

    with pytest.raises(MineruError, match="非法路径"):
        asyncio.run(client.parse_batch([pdf], tmp_path / "out", names=["a"]))
    assert not (tmp_path / "evil.md").exists()
