"""知识库对账：清理 PG 已删、Milvus/磁盘还留着的孤儿。

用法（在 backend/ 下）：
    uv run python -m tools.kb_reconcile                  # 只报告
    uv run python -m tools.kb_reconcile --drop --delete-files

对账口径：
- Milvus 里以 ``kb_`` 开头、但不属于任何 ``knowledge_bases.collection_name`` 的 collection；
- ``uploads/{owner_id}/{kb_id}`` 里没有对应 PG KB 行的目录。

默认只报告；--drop / --delete-files 才执行删除，避免误伤。
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
from pathlib import Path

from sqlalchemy import select

from app.engine.core.paths import UPLOAD_ROOT
from app.engine.infra import milvus_client
from app.web.db import postgres
from app.web.models import KnowledgeBase


async def run(*, drop: bool, delete_files: bool) -> int:
    postgres.init_engine()
    async with postgres.get_session_factory()() as session:
        rows = (
            await session.execute(
                select(
                    KnowledgeBase.kb_id,
                    KnowledgeBase.owner_id,
                    KnowledgeBase.collection_name,
                )
            )
        ).all()

    known_collections = {row.collection_name for row in rows}
    known_dirs = {(str(row.owner_id), row.kb_id) for row in rows}

    collections = [
        name
        for name in milvus_client.get_client().list_collections()
        if name.startswith("kb_")
    ]
    orphan_collections = sorted(name for name in collections if name not in known_collections)

    orphan_dirs: list[Path] = []
    if UPLOAD_ROOT.is_dir():
        for owner_dir in sorted(UPLOAD_ROOT.iterdir()):
            if not owner_dir.is_dir():
                continue
            for kb_dir in sorted(owner_dir.iterdir()):
                if kb_dir.is_dir() and (owner_dir.name, kb_dir.name) not in known_dirs:
                    orphan_dirs.append(kb_dir)

    print(f"PG KB: {len(rows)}")
    print(f"孤儿 collection: {len(orphan_collections)}")
    for name in orphan_collections:
        print(f"  {name}")
    print(f"孤儿上传目录: {len(orphan_dirs)}")
    for path in orphan_dirs:
        print(f"  {path}")

    if drop:
        for name in orphan_collections:
            milvus_client.drop_collection(name)
    if delete_files:
        for path in orphan_dirs:
            shutil.rmtree(path, ignore_errors=True)
        # 顺手清空空掉的 owner 目录
        if UPLOAD_ROOT.is_dir():
            for owner_dir in UPLOAD_ROOT.iterdir():
                if owner_dir.is_dir():
                    try:
                        owner_dir.rmdir()
                    except OSError:
                        pass

    await postgres.dispose_engine()
    milvus_client.disconnect_milvus()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drop", action="store_true", help="drop 孤儿 Milvus collection")
    parser.add_argument("--delete-files", action="store_true", help="删除孤儿上传目录")
    args = parser.parse_args()
    return asyncio.run(run(drop=args.drop, delete_files=args.delete_files))


if __name__ == "__main__":
    raise SystemExit(main())
