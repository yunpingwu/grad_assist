"""知识库图片的领域逻辑：object key、内容 hash 上传与清理。

连接与通用对象操作归 ``engine.infra.minio_client``；这里只决定「图片叫什么、
放哪个前缀、何时删」，供摄入、Web 图片路由和清理复用。
"""

from __future__ import annotations

import hashlib
import mimetypes
from pathlib import Path

from app.engine.infra import minio_client

_KB_IMAGE_PREFIX = "kb"
# 浏览器/模型可见的路由前缀，必须与 app/web/api/ingest/images.py 的 router prefix 一致
_KB_IMAGE_URL_PREFIX = "/kb-images"
# 允许代理展示的图片后缀；SVG 可携带脚本，不做直出
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff"}


def build_kb_image_key(kb_id: str, doc_id: str, filename: str) -> str:
    """知识库图片 object key：``kb/{kb_id}/{doc_id}/images/{文件名}``。"""
    return f"{_KB_IMAGE_PREFIX}/{kb_id}/{doc_id}/images/{filename}"


def build_kb_image_url(kb_id: str, doc_id: str, filename: str) -> str:
    """知识库图片的受保护 HTTP 路径；检索侧把它回绑到正文图标记，前端再补 API 源。"""
    return f"{_KB_IMAGE_URL_PREFIX}/{kb_id}/{doc_id}/{filename}"


def _file_sha1(path: Path) -> str:
    """分块算内容 sha1，避免把大图一次性读进内存。"""
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def upload_kb_image(local_path: Path | str, kb_id: str, doc_id: str) -> dict[str, str]:
    """把一张知识库图片上传到 MinIO，返回 metadata 片段。

    文件名用内容 sha1 前 16 位，保证「内容不变 → 路径稳定、可长缓存；内容变化 →
    新路径，不覆盖历史回答里的旧图」。同内容重复上传时靠 ``exists`` 幂等跳过。
    不支持的后缀（如 SVG）直接拒绝，避免把可执行内容代理给浏览器。
    """
    path = Path(local_path)
    suffix = path.suffix.lower()
    if suffix not in _IMAGE_SUFFIXES:
        raise ValueError(f"不支持的图片后缀: {suffix or '(无)'}")

    digest = _file_sha1(path)
    filename = f"{digest}{suffix}"
    object_key = build_kb_image_key(kb_id, doc_id, filename)
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"

    minio_client.ensure_bucket()
    if not minio_client.exists(object_key):
        # fput_object 流式上传，避免把整张图读进内存
        minio_client.put_file(path, object_key, content_type=mime)

    image_id = "img_" + hashlib.sha1(f"{kb_id}:{doc_id}:{filename}".encode()).hexdigest()[:16]
    return {
        "image_id": image_id,
        "object_key": object_key,
        # 检索侧只认 url；object_key 仅用于 MinIO 运维与旧数据反推
        "url": build_kb_image_url(kb_id, doc_id, filename),
        "filename": filename,
        "mime": mime,
    }


def prune_doc_images(kb_id: str, doc_id: str, keep: set[str]) -> int:
    """重灌后删除该 doc 下不再被引用的旧图。"""
    return minio_client.prune_prefix(
        f"{_KB_IMAGE_PREFIX}/{kb_id}/{doc_id}/images/", keep
    )
