"""知识库资产清理：图片与表格共用一个 KB 前缀。"""

from app.engine.ingestion.utils import asset_cleanup


def test_delete_kb_assets_deletes_whole_kb_prefix(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        asset_cleanup.minio_client,
        "delete_prefix",
        lambda prefix: calls.append(prefix) or 3,
    )

    assert asset_cleanup.delete_kb_assets("kb_a") == 3
    assert calls == ["kb/kb_a/"]
