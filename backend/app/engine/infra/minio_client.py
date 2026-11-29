"""MinIO 连接与通用对象操作：连接、上传/下载/列举/删除。

图片的对象命名、内容 hash 与知识库前缀等业务规则在
``engine.ingestion.utils.images``；这里不感知教材/KB 语义。
"""

import io
import threading
from pathlib import Path
from typing import Any

from minio import Minio
from minio.error import S3Error

from app.engine.config import minio_config
from app.engine.core import logger

_client: Minio | None = None
_client_lock = threading.Lock()
# bucket 存在性只探测一次；并发上传时避免多个线程同时 make_bucket
_bucket_ready = False
_bucket_lock = threading.Lock()


def get_client() -> Minio:
    """延迟初始化进程级 MinIO 客户端单例（公共访问器）。"""
    global _client
    if _client is not None:
        return _client
    with _client_lock:
        if _client is None:
            _client = Minio(
                endpoint=minio_config.endpoint,
                access_key=minio_config.access_key,
                secret_key=minio_config.secret_key,
                secure=minio_config.secure,
            )
            logger.info(f"MinIO 已连接: {minio_config.endpoint}")
    return _client


def disconnect_minio() -> None:
    """断开 MinIO。

    Minio SDK 无显式 close()（底层 urllib3 连接池由进程退出时 OS 回收），
    此处仅释放单例引用，与 milvus/postgres 的 disconnect 保持对称语义。
    """
    global _client, _bucket_ready
    with _client_lock:
        if _client is not None:
            _client = None
            _bucket_ready = False
            logger.info("MinIO 已断开")


def ensure_bucket() -> bool:
    """确保目标 bucket 存在；成功后进程内记住，避免每张图都探测一次。"""
    global _bucket_ready
    if _bucket_ready:
        return False
    with _bucket_lock:
        if _bucket_ready:
            return False
        client = get_client()
        bucket = minio_config.bucket
        created = not client.bucket_exists(bucket)
        if created:
            client.make_bucket(bucket)
            logger.info(f"MinIO bucket 已创建: {bucket}")
        else:
            logger.debug(f"MinIO bucket 已存在: {bucket}")
        _bucket_ready = True
        return created


def upload_file(local_path: Path | str, object_name: str | None = None) -> str:
    """上传本地文件到 MinIO，返回 object_name"""
    client = get_client()
    local_path = Path(local_path)
    object_name = object_name or local_path.name

    client.fput_object(
        bucket_name=minio_config.bucket,
        object_name=object_name,
        file_path=str(local_path),
    )
    logger.debug(f"上传成功: {local_path.name} → {object_name}")
    return object_name


def put_file(
    local_path: Path | str,
    object_name: str,
    content_type: str = "application/octet-stream",
) -> str:
    """流式上传本地文件到指定 object key，返回 object_name。"""
    get_client().fput_object(
        bucket_name=minio_config.bucket,
        object_name=object_name,
        file_path=str(local_path),
        content_type=content_type,
    )
    return object_name


def put_bytes(
    data: bytes,
    object_name: str,
    content_type: str = "application/octet-stream",
) -> str:
    """上传内存中的字节到指定 object key，返回 object_name。"""
    get_client().put_object(
        bucket_name=minio_config.bucket,
        object_name=object_name,
        data=io.BytesIO(data),
        length=len(data),
        content_type=content_type,
    )
    return object_name


def download_file(object_name: str, local_path: Path | str) -> Path:
    """从 MinIO 下载文件到本地，返回本地路径"""
    client = get_client()
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)

    client.fget_object(
        bucket_name=minio_config.bucket,
        object_name=object_name,
        file_path=str(local_path),
    )
    logger.debug(f"下载成功: {object_name} → {local_path}")
    return local_path


def list_objects(prefix: str = "", *, recursive: bool = False) -> list[str]:
    """列出指定前缀下的 object 名称；删前缀时用 recursive=True。"""
    client = get_client()
    objects = client.list_objects(minio_config.bucket, prefix=prefix, recursive=recursive)
    return [obj.object_name for obj in objects]


def delete_object(object_name: str) -> None:
    """删除指定 object"""
    client = get_client()
    client.remove_object(minio_config.bucket, object_name)
    logger.debug(f"已删除: {object_name}")


def exists(object_name: str) -> bool:
    """检查 object 是否存在"""
    client = get_client()
    try:
        client.stat_object(minio_config.bucket, object_name)
        return True
    except S3Error:
        return False


# ── 通用对象读取与清理 ──────────────────────────────────────


def open_object(object_name: str) -> Any | None:
    """打开 MinIO 对象供流式响应；对象不存在返回 None，其他错误继续抛出。"""
    try:
        return get_client().get_object(minio_config.bucket, object_name)
    except S3Error as exc:
        if exc.code in {"NoSuchKey", "NoSuchObject", "NoSuchBucket"}:
            return None
        raise


def delete_prefix(prefix: str) -> int:
    """删除指定前缀下的全部对象，返回删除数量（清理 KB 用）。"""
    names = list_objects(prefix, recursive=True)
    for name in names:
        delete_object(name)
    return len(names)


def prune_prefix(prefix: str, keep: set[str]) -> int:
    """删除前缀下不在 ``keep`` 里的对象，返回删除数量（重灌时清理旧图）。"""
    removed = 0
    for name in list_objects(prefix, recursive=True):
        if name not in keep:
            delete_object(name)
            removed += 1
    return removed
