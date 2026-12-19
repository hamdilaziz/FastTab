from fasttab.data.html_parsing import parse_table_html, strip_location_tokens

TOKENS = (
    "<table><thead><tr><td><x_0><y_2>Location &amp; State<x_124><y_14></td>"
    "<td colspan=\"2\"><x_355><y_2>Square Feet<x_470><y_14></td></tr></thead>"
    "<tbody><tr><td rowspan=\"2\"><x_2><y_22>A & B<x_60><y_34></td><td>1</td><td>2</td></tr>"
    "<tr><td>3</td></tr></tbody></table>"
)


def test_parse_tokens_spans_and_header():
    table = parse_table_html(TOKENS)
    assert (table.n_rows, table.n_cols, table.header_rows) == (3, 3, 1)
    first = table.cells[0]
    assert first.text == "Location & State"
    assert first.bbox == (0.0, 2.0, 124.0, 14.0)
    merged = [c for c in table.cells if c.colspan == 2][0]
    assert (merged.row, merged.col) == (0, 1)
    # the cell after the rowspan is shifted to the free column
    three = [c for c in table.cells if c.text == "3"][0]
    assert (three.row, three.col) == (2, 1)
    # the missing slot of the ragged last row is filled with an empty cell
    assert any(c.row == 2 and c.col == 2 and c.text == "" for c in table.cells)


def test_strip_location_tokens():
    assert strip_location_tokens("<td><x_1><y_2>a<x_3><y_4></td>") == "<td>a</td>"
