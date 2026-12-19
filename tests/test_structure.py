import numpy as np

from fasttab.structure import TableStructure


def test_greedy_placement_resolves_overlaps():
    rowspan = np.array([[2, 1, 1], [1, 1, 1], [1, 1, 1]])
    colspan = np.array([[1, 1, 1], [3, 1, 1], [1, 1, 1]])  # (1,0) would overlap the rowspan above
    table = TableStructure.from_span_maps(rowspan, colspan)
    covered = np.zeros((3, 3), dtype=int)
    for cell in table.cells:
        covered[cell.row : cell.row_end, cell.col : cell.col_end] += 1
    assert (covered == 1).all(), "every slot is covered exactly once"


def test_spans_are_clipped_to_the_grid():
    table = TableStructure.from_span_maps(np.full((2, 2), 9), np.full((2, 2), 9))
    assert len(table.cells) == 1 and table.cells[0].rowspan == 2 and table.cells[0].colspan == 2


def test_html_round_trip():
    html = (
        "<table><thead><tr><td rowspan=\"2\"></td><td colspan=\"2\"></td></tr>"
        "<tr><td></td><td></td></tr></thead><tbody><tr><td></td><td></td><td></td></tr></tbody></table>"
    )
    table = TableStructure.from_html(html)
    assert (table.n_rows, table.n_cols, table.header_rows) == (3, 3, 2)
    assert table.to_html() == html


def test_relspan_grid_of_merged_cell():
    table = TableStructure.from_span_maps(np.array([[1, 1]]), np.array([[2, 1]]))
    grid = table.relspan_grid()
    assert grid[0, 0].tolist() == [0, 0, 2, 1]
    assert grid[0, 1].tolist() == [-1, 0, 1, 1]


def test_cell_boxes_from_separators():
    table = TableStructure.from_span_maps(
        np.ones((2, 2)), np.array([[2, 1], [1, 1]]),
        row_lines=np.array([0.0, 0.5, 1.0]), col_lines=np.array([0.0, 0.25, 1.0]),
    )
    assert table.cell_boxes(100, 10)[0] == (0.0, 0.0, 100.0, 5.0)
