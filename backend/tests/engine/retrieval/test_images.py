"""检索侧图片渲染：只拼根相对路径，不把路径写回 embedding。"""

from __future__ import annotations

from app.engine.retrieval.images import build_image_path, render_image_markers


def test_build_image_path() -> None:
    assert build_image_path("kb_test", "doc1", "abc.jpg") == "/kb-images/kb_test/doc1/abc.jpg"


def test_render_image_markers_replaces_matching_caption() -> None:
    text = "正文\n【图: 图 1 结构图】\n继续"
    images = [
        {
            "image_id": "img_x",
            "object_key": "kb/kb_test/doc1/images/abc.jpg",
            "filename": "abc.jpg",
            "description": "图 1 结构图",
        }
    ]

    rendered = render_image_markers(text, images, "kb_test", "doc1")

    assert rendered == "正文\n![图 1 结构图](/kb-images/kb_test/doc1/abc.jpg)\n继续"


def test_render_image_markers_keeps_unknown_and_unavailable() -> None:
    text = "【图: 不存在的图】【图】"
    images = [
        {"object_key": "kb/kb_test/doc1/images/abc.jpg", "filename": "abc.jpg", "description": "另一张"},
        {"description": "上传失败", "available": False},
    ]

    rendered = render_image_markers(text, images, "kb_test", "doc1")

    assert rendered == text


def test_empty_caption_is_not_guessed() -> None:
    text = "【图】【图】"
    images = [{"object_key": "kb/kb_test/doc1/images/abc.jpg", "filename": "abc.jpg", "description": ""}]

    assert render_image_markers(text, images, "kb_test", "doc1") == text
