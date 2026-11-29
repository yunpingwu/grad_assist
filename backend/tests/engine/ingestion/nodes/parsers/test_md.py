"""Markdown parser：标题/围栏/表格/图片/确定性。"""

from __future__ import annotations

from pathlib import Path

from app.engine.ingestion.ir import load_ir
from app.engine.ingestion.nodes.parsers.md import parse_md


def _write(upload_dir, text: str) -> Path:
    path = upload_dir / "a.md"
    path.write_text(text, encoding="utf-8")
    return path


def test_markdown_extracts_headings_code_table_and_images(upload_dir, work_dir, parser_state) -> None:
    path = _write(
        upload_dir,
        """# 第 1 章

正文 ![](images/inline.png)

```python
## 不是标题
print(1)
```

| a | b |
|---|---|
| 1 | 2 |

![图](images/a.png)
""",
    )
    out = parse_md(parser_state(upload_dir, work_dir, [path]))

    assert out["results"][0]["status"] == "ok"
    document = load_ir(Path(out["ir_paths"][0]))
    assert document.title == "第 1 章"
    assert [block.block_type for block in document.blocks] == ["title", "paragraph", "code", "table", "image"]

    blocks = document.blocks
    assert blocks[0].level == 1
    assert blocks[1].asset_refs and "![](" in blocks[1].text
    assert blocks[2].meta["language"] == "python"
    assert "## 不是标题" in blocks[2].text
    assert blocks[3].meta["format"] == "markdown"
    assert blocks[3].meta["n_rows"] == 2
    assert blocks[3].meta["n_cols"] == 2
    assert blocks[4].asset_refs
    assert blocks[4].text == "图"
    assert len(document.assets) == 2


def test_markdown_is_deterministic(upload_dir, work_dir, parser_state) -> None:
    path = _write(upload_dir, "# A\n\n正文\n")
    state = parser_state(upload_dir, work_dir, [path])
    first = load_ir(Path(parse_md(state)["ir_paths"][0]))
    second = load_ir(Path(parse_md(state)["ir_paths"][0]))
    assert first.to_dict() == second.to_dict()


def test_empty_markdown_fails(upload_dir, work_dir, parser_state) -> None:
    path = _write(upload_dir, "   \n")
    out = parse_md(parser_state(upload_dir, work_dir, [path]))
    assert out["results"][0]["status"] == "failed"
    assert "为空" in out["results"][0]["error"]


def test_non_utf8_markdown_fails(upload_dir, work_dir, parser_state) -> None:
    path = upload_dir / "a.md"
    path.write_bytes(b"\xff\xfe\x00")
    out = parse_md(parser_state(upload_dir, work_dir, [path]))
    assert out["results"][0]["status"] == "failed"
