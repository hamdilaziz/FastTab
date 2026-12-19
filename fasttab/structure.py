"""Table structure representation shared by ground truth, predictions and metrics.

FastTab describes a table as a logical grid of ``R x C`` slots delimited by ``R + 1`` row
separators and ``C + 1`` column separators, plus a rowspan/colspan for every slot. Only the
spans of *anchors* (top-left slot of each logical cell) matter. Spans are turned into a
non-overlapping list of cells with a deterministic greedy placement, the same for the
ground truth and the predictions, so that the HTML of both sides is produced by one code path.
"""

from __future__ import annotations

import html as html_lib
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Cell:
    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1
    text: str = ""

    @property
    def row_end(self) -> int:
        return self.row + self.rowspan

    @property
    def col_end(self) -> int:
        return self.col + self.colspan


@dataclass
class TableStructure:
    n_rows: int
    n_cols: int
    cells: list[Cell]
    header_rows: int = 0
    row_lines: np.ndarray | None = None
    """``n_rows + 1`` separators, normalised to [0, 1] (image height)."""
    col_lines: np.ndarray | None = None
    """``n_cols + 1`` separators, normalised to [0, 1] (image width)."""
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_span_maps(
        cls,
        rowspan: np.ndarray,
        colspan: np.ndarray,
        header_rows: int = 0,
        row_lines: np.ndarray | None = None,
        col_lines: np.ndarray | None = None,
        texts: dict[tuple[int, int], str] | None = None,
    ) -> TableStructure:
        """Place cells greedily (row-major) from per-slot span maps.

        Spans are clipped to the grid and shrunk until they fit in the free area, so the
        result is always a valid, non-overlapping table.
        """
        rowspan = np.asarray(rowspan, dtype=np.int64)
        colspan = np.asarray(colspan, dtype=np.int64)
        n_rows, n_cols = rowspan.shape if rowspan.ndim == 2 else (0, 0)
        occupied = np.zeros((n_rows, n_cols), dtype=bool)
        cells: list[Cell] = []
        for r in range(n_rows):
            for c in range(n_cols):
                if occupied[r, c]:
                    continue
                rs = int(min(max(rowspan[r, c], 1), n_rows - r))
                cs = int(min(max(colspan[r, c], 1), n_cols - c))
                while occupied[r : r + rs, c : c + cs].any():
                    # Shrink the dimension that removes the most area first.
                    if cs > 1 and rs * (cs - 1) >= (rs - 1) * cs:
                        cs -= 1
                    elif rs > 1:
                        rs -= 1
                    else:  # unreachable: (r, c) itself is free
                        break
                occupied[r : r + rs, c : c + cs] = True
                text = texts.get((r, c), "") if texts else ""
                cells.append(Cell(r, c, rs, cs, text))
        return cls(
            n_rows=int(n_rows),
            n_cols=int(n_cols),
            cells=cells,
            header_rows=int(min(max(header_rows, 0), n_rows)),
            row_lines=None if row_lines is None else np.asarray(row_lines, dtype=np.float32),
            col_lines=None if col_lines is None else np.asarray(col_lines, dtype=np.float32),
        )

    @classmethod
    def from_html(cls, html: str) -> TableStructure:
        from fasttab.data.html_parsing import parse_table_html

        parsed = parse_table_html(html)
        cells = [Cell(c.row, c.col, c.rowspan, c.colspan, c.text) for c in parsed.cells]
        return cls(parsed.n_rows, parsed.n_cols, cells, header_rows=parsed.header_rows)

    # ------------------------------------------------------------------ views
    def span_maps(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-slot rowspan/colspan maps (1 at covered, non-anchor slots)."""
        rs = np.ones((self.n_rows, self.n_cols), dtype=np.int64)
        cs = np.ones((self.n_rows, self.n_cols), dtype=np.int64)
        for cell in self.cells:
            if cell.row < self.n_rows and cell.col < self.n_cols:
                rs[cell.row, cell.col] = cell.rowspan
                cs[cell.row, cell.col] = cell.colspan
        return rs, cs

    def anchor_mask(self) -> np.ndarray:
        mask = np.zeros((self.n_rows, self.n_cols), dtype=bool)
        for cell in self.cells:
            if cell.row < self.n_rows and cell.col < self.n_cols:
                mask[cell.row, cell.col] = True
        return mask

    def relspan_grid(self) -> np.ndarray:
        """GriTS topology grid: for every slot, the box of its cell relative to the slot,
        ``[x0, y0, x1, y1]`` = ``[c0 - c, r0 - r, c1 - c, r1 - r]``. Shape ``[R, C, 4]``."""
        grid = np.zeros((self.n_rows, self.n_cols, 4), dtype=np.float64)
        for cell in self.cells:
            for r in range(cell.row, min(cell.row_end, self.n_rows)):
                for c in range(cell.col, min(cell.col_end, self.n_cols)):
                    grid[r, c] = (cell.col - c, cell.row - r, cell.col_end - c, cell.row_end - r)
        return grid

    def cell_boxes(self, width: float = 1.0, height: float = 1.0) -> list[tuple[float, float, float, float]]:
        """Box ``(x0, y0, x1, y1)`` of every cell (same order as ``cells``), from the separators."""
        if self.row_lines is None or self.col_lines is None:
            raise ValueError("This structure has no separators.")
        boxes = []
        for cell in self.cells:
            boxes.append(
                (
                    float(self.col_lines[cell.col] * width),
                    float(self.row_lines[cell.row] * height),
                    float(self.col_lines[cell.col_end] * width),
                    float(self.row_lines[cell.row_end] * height),
                )
            )
        return boxes

    def to_html(self, with_text: bool = False, header_tag: str = "td") -> str:
        """Render the structure as HTML (``<thead>``/``<tbody>`` split by ``header_rows``)."""
        rows: list[list[str]] = [[] for _ in range(self.n_rows)]
        for cell in sorted(self.cells, key=lambda c: (c.row, c.col)):
            tag = header_tag if cell.row < self.header_rows else "td"
            attrs = ""
            if cell.rowspan > 1:
                attrs += f' rowspan="{cell.rowspan}"'
            if cell.colspan > 1:
                attrs += f' colspan="{cell.colspan}"'
            content = html_lib.escape(cell.text) if with_text else ""
            rows[cell.row].append(f"<{tag}{attrs}>{content}</{tag}>")
        trs = ["<tr>" + "".join(r) + "</tr>" for r in rows]
        if 0 < self.header_rows < self.n_rows:
            body = (
                "<thead>" + "".join(trs[: self.header_rows]) + "</thead>"
                "<tbody>" + "".join(trs[self.header_rows :]) + "</tbody>"
            )
        else:
            body = "<tbody>" + "".join(trs) + "</tbody>"
        return "<table>" + body + "</table>"

    def __repr__(self) -> str:
        merged = sum(1 for c in self.cells if c.rowspan > 1 or c.colspan > 1)
        return (
            f"TableStructure({self.n_rows}x{self.n_cols}, cells={len(self.cells)}, "
            f"merged={merged}, header_rows={self.header_rows})"
        )
