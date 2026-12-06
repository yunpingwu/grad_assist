"""知识库图片领域逻辑：内容 hash 命名、幂等上传与后缀白名单。"""

from __future__ import annotations

import pytest

from app.engine.ingestion.utils import images


def test_build_kb_image_key() -> None:
    assert images.build_kb_image_key("kb_a", "doc1", "abc.jpg") == "kb/kb_a/doc1/images/abc.jpg"


def test_build_kb_image_url() -> None:
    assert images.build_kb_image_url("kb_a", "doc1", "abc.jpg") == "/kb-images/kb_a/doc1/abc.jpg"


def test_upload_kb_image_names_by_content_hash(tmp_path, monkeypatch) -> None:
    image = tmp_path / "source.jpg"
    image.write_bytes(b"jpeg-bytes")
    calls: list[dict] = []

    def fake_put(local_path, object_name, content_type="application/octet-stream"):
        calls.append(
            {"local_path": str(local_path), "object_name": object_name, "content_type": content_type}
        )
        return object_name

    monkeypatch.setattr(images.minio_client, "ensure_bucket", lambda: False)
    monkeypatch.setattr(images.minio_client, "exists", lambda key: False)
    monkeypatch.setattr(images.minio_client, "put_file", fake_put)

    metadata = images.upload_kb_image(image, "kb_a", "doc1")

    assert metadata["filename"].endswith(".jpg")
    assert len(metadata["filename"].removesuffix(".jpg")) == 16
    assert metadata["object_key"] == images.build_kb_image_key("kb_a", "doc1", metadata["filename"])
    assert metadata["url"] == images.build_kb_image_url("kb_a", "doc1", metadata["filename"])
    assert metadata["mime"] == "image/jpeg"
    assert calls[0]["object_name"] == metadata["object_key"]
    assert calls[0]["content_type"] == "image/jpeg"


def test_upload_kb_image_skips_existing_object(tmp_path, monkeypatch) -> None:
    image = tmp_path / "source.png"
    image.write_bytes(b"png-bytes")
    def fail_put(*args, **kwargs):
        raise AssertionError("不应重复上传")

    monkeypatch.setattr(images.minio_client, "ensure_bucket", lambda: False)
    monkeypatch.setattr(images.minio_client, "exists", lambda key: True)
    monkeypatch.setattr(images.minio_client, "put_file", fail_put)

    metadata = images.upload_kb_image(image, "kb_a", "doc1")

    assert metadata["filename"].endswith(".png")


def test_upload_kb_image_rejects_non_image_suffix(tmp_path, monkeypatch) -> None:
    image = tmp_path / "source.svg"
    image.write_bytes(b"<svg/>")
    monkeypatch.setattr(images.minio_client, "ensure_bucket", lambda: False)

    with pytest.raises(ValueError, match="不支持的图片后缀"):
        images.upload_kb_image(image, "kb_a", "doc1")


def test_prune_delegates_with_image_prefix(monkeypatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(
        images.minio_client,
        "prune_prefix",
        lambda prefix, keep: calls.append(("prune", prefix, keep)) or 1,
    )

    assert images.prune_doc_images("kb_a", "doc1", {"keep.jpg"}) == 1
    assert calls == [("prune", "kb/kb_a/doc1/images/", {"keep.jpg"})]
