"""知识库表格资产：完整表 JSON 落 MinIO，Milvus 侧只留引用。"""

from __future__ import annotations

import json

from app.engine.ingestion.utils import table_assets


def _chunk() -> dict:
    return {
        "chunk_id": "ch_table",
        "doc_id": "doc1",
        "text": "【表: 表1.1】\n| a | b |",
        "heading_path": ["Ch"],
        "block_type": "table",
        "page_start": 1,
        "page_end": 1,
        "metadata": {
            "table": {
                "format": "html",
                "caption": "表1.1",
                "raw_html": "<table><tr><td>1</td></tr></table>",
                "n_rows": 2,
                "n_cols": 2,
            }
        },
    }


def test_build_table_key_and_id() -> None:
    table_id = table_assets.table_id_for("kb_a", "doc1", "ch_table")
    assert table_id.startswith("tbl_")
    assert table_assets.build_table_key("kb_a", "doc1", table_id) == f"kb/kb_a/doc1/tables/{table_id}.json"


def test_upload_table_writes_full_payload(monkeypatch) -> None:
    written: list[tuple] = []
    monkeypatch.setattr(table_assets.minio_client, "ensure_bucket", lambda: False)
    monkeypatch.setattr(table_assets.minio_client, "exists", lambda key: False)
    monkeypatch.setattr(
        table_assets.minio_client,
        "put_bytes",
        lambda data, key, content_type: written.append((json.loads(data), key, content_type)),
    )

    ref = table_assets.upload_table(_chunk(), "kb_a", "doc1")

    payload, key, content_type = written[0]
    assert ref["table_id"] == payload["table_id"]
    assert ref["object_key"] == key
    assert content_type.startswith("application/json")
    assert payload["text"].startswith("【表: 表1.1】")
    assert payload["raw_html"].startswith("<table>")
    assert payload["caption"] == "表1.1"


def test_upload_table_is_idempotent(monkeypatch) -> None:
    def fail_put(*args, **kwargs):
        raise AssertionError("不应重复上传")

    monkeypatch.setattr(table_assets.minio_client, "ensure_bucket", lambda: False)
    monkeypatch.setattr(table_assets.minio_client, "exists", lambda key: True)
    monkeypatch.setattr(table_assets.minio_client, "put_bytes", fail_put)

    ref = table_assets.upload_table(_chunk(), "kb_a", "doc1")

    assert ref["table_id"].startswith("tbl_")


def test_load_table_reads_json(monkeypatch) -> None:
    class FakeObject:
        def read(self):
            return b'{"table_id": "tbl_x"}'

        def close(self):
            pass

        def release_conn(self):
            pass

    monkeypatch.setattr(table_assets.minio_client, "open_object", lambda key: FakeObject())

    assert table_assets.load_table("kb/kb_a/doc1/tables/tbl_x.json") == {"table_id": "tbl_x"}
