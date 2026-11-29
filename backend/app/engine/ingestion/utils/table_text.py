"""表格处理：简单表转 Markdown，复杂表保留 HTML。

HTML/PDF 的表格是 HTML 字符串；DOCX/PPTX 的表格是行列结构。两种来源都先
归一化成 rows，再由这里决定 canonical text 与 meta.format。
"""

from __future__ import annotations

import re
from typing import Any

from lxml import html as lxml_html


def normalize_cell(text: str) -> str:
    return re.sub(r"\s+", " ", text).replace("|", "\\|").strip()


def rows_to_markdown(rows: list[list[str]]) -> str:
    """把行列转成 Markdown 表格；首行作为表头。"""
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    cleaned = [[normalize_cell(cell) for cell in row] + [""] * (width - len(row)) for row in rows]
    header = cleaned[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in cleaned[1:])
    return "\n".join(lines)


def plain_table_text(rows: list[list[str]]) -> str:
    """复杂表的 embedding 兜底文本。"""
    return "\n".join(" | ".join(normalize_cell(cell) for cell in row) for row in rows)


def html_table_rows(table: Any) -> tuple[list[list[str]], bool]:
    """从 lxml 表格节点取 rows；返回 (rows, 是否复杂表)。

    复杂表判据：colspan/rowspan > 1、单元格里还有嵌套 table。复杂表不强行
    转 Markdown，调用方保留 raw_html 并用 plain_table_text 作为 embedding 文本。
    """
    rows: list[list[str]] = []
    complex_table = False
    for tr in table.xpath(".//tr"):
        cells: list[str] = []
        for cell in tr.xpath("./th|./td"):
            if _span(cell.get("colspan")) > 1 or _span(cell.get("rowspan")) > 1:
                complex_table = True
            if cell.xpath(".//table"):
                complex_table = True
            cells.append(normalize_cell(cell.text_content()))
        if cells:
            rows.append(cells)
    return rows, complex_table


def html_table_content(table: Any) -> tuple[str, dict[str, Any]]:
    """HTML 表格 → (canonical text, meta)。caption 由调用方补充。"""
    rows, complex_table = html_table_rows(table)
    raw_html = lxml_html.tostring(table, encoding="unicode")
    if complex_table or not rows:
        return plain_table_text(rows), {"format": "html", "raw_html": raw_html}
    return rows_to_markdown(rows), {"format": "markdown"}


def html_table_caption(table: Any) -> str | None:
    captions = table.xpath("./caption")
    if not captions:
        return None
    text = normalize_cell(captions[0].text_content())
    return text or None


def _span(value: str | None) -> int:
    try:
        return int(value or "1")
    except ValueError:
        return 1
