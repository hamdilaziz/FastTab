"""Draw predicted or ground-truth structures on table images."""

from __future__ import annotations

from PIL import Image, ImageDraw

from fasttab.structure import TableStructure


def draw_structure(image: Image.Image, table: TableStructure, width: int = 2) -> Image.Image:
    """Overlay the cells of ``table`` (merged cells in orange, header rows in blue)."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    boxes = table.cell_boxes(canvas.width, canvas.height)
    for cell, (x0, y0, x1, y1) in zip(table.cells, boxes, strict=True):
        merged = cell.rowspan > 1 or cell.colspan > 1
        if merged:
            draw.rectangle((x0, y0, x1, y1), fill=(255, 140, 0, 40))
        elif cell.row < table.header_rows:
            draw.rectangle((x0, y0, x1, y1), fill=(30, 110, 255, 30))
        draw.rectangle((x0, y0, x1, y1), outline=(220, 40, 40, 255) if not merged else (255, 120, 0, 255),
                       width=width)
    return canvas
