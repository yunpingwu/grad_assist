"""知识库 Milvus 集合 schema 与索引：摄入域持有，连接仍走 ``infra.milvus_client``。

集合的物理字段是摄入契约的一部分（index 写入什么、检索以后读什么），
所以 schema 定义放在 ingestion；infra 只提供客户端与通用 CRUD。
"""

from __future__ import annotations

from pymilvus import CollectionSchema, DataType, FieldSchema
from pymilvus.milvus_client.index import IndexParams

from app.engine.config import embedding_config
from app.engine.core import logger
from app.engine.infra import milvus_client


def create_knowledge_collection(collection_name: str) -> None:
    """创建通用知识库 collection（与教材 schema 分离）。"""
    if milvus_client.collection_exists(collection_name):
        logger.info(f"知识库集合 {collection_name} 已存在，跳过创建")
        return

    fields = [
        FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=256),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=embedding_config.dim),
        FieldSchema(name="sparse_embedding", dtype=DataType.SPARSE_FLOAT_VECTOR),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="source_type", dtype=DataType.VARCHAR, max_length=32),
        FieldSchema(name="block_type", dtype=DataType.VARCHAR, max_length=20),
        FieldSchema(name="heading_path", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="chunk_index", dtype=DataType.INT64),
        FieldSchema(name="total_chunks", dtype=DataType.INT64),
        FieldSchema(name="page_start", dtype=DataType.INT64),
        FieldSchema(name="page_end", dtype=DataType.INT64),
        FieldSchema(name="parent_chunk_id", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="metadata_json", dtype=DataType.VARCHAR, max_length=65535),
    ]
    schema = CollectionSchema(fields, description="通用知识库 chunk 集合")
    milvus_client.get_client().create_collection(collection_name, schema=schema)
    logger.info(f"知识库集合 {collection_name} 创建成功")


def create_knowledge_indexes(collection_name: str) -> None:
    client = milvus_client.get_client()
    params = IndexParams()
    params.add_index(
        field_name="embedding",
        index_type="IVF_FLAT",
        metric_type="COSINE",
        index_name="idx_embedding",
        params={"nlist": 128},
    )
    params.add_index(
        field_name="sparse_embedding",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
        index_name="idx_sparse",
        params={"drop_ratio_build": 0.2},
    )
    params.add_index(field_name="doc_id", index_type="TRIE", index_name="idx_doc_id")
    params.add_index(field_name="source_type", index_type="TRIE", index_name="idx_source_type")
    params.add_index(field_name="block_type", index_type="TRIE", index_name="idx_block_type")
    client.create_index(collection_name, params)
    client.load_collection(collection_name)
    logger.info(f"知识库集合 {collection_name} 索引创建完成，已加载")


def ensure_knowledge_collection(collection_name: str) -> None:
    """幂等创建/加载通用知识库集合。"""
    if not milvus_client.collection_exists(collection_name):
        create_knowledge_collection(collection_name)
        create_knowledge_indexes(collection_name)
        return
    if not milvus_client.list_indexes(collection_name):
        create_knowledge_indexes(collection_name)
    else:
        milvus_client.load_collection(collection_name)
