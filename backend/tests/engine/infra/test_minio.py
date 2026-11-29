"""MinIO 通用对象操作：infra 只负责连接与无领域语义的读写。"""

from __future__ import annotations

from app.engine.infra import minio_client


def test_put_file_streams_to_object_key(tmp_path, monkeypatch) -> None:
    image = tmp_path / "source.jpg"
    image.write_bytes(b"jpeg-bytes")
    calls: list[dict] = []

    class FakeClient:
        def fput_object(self, **kwargs):
            calls.append(kwargs)
            return None

    monkeypatch.setattr(minio_client, "get_client", lambda: FakeClient())

    result = minio_client.put_file(image, "kb/kb_a/doc1/images/a.jpg", content_type="image/jpeg")

    assert result == "kb/kb_a/doc1/images/a.jpg"
    assert calls[0]["object_name"] == "kb/kb_a/doc1/images/a.jpg"
    assert calls[0]["file_path"] == str(image)
    assert calls[0]["content_type"] == "image/jpeg"
