import numpy as np
import pytest

from fasttab.metrics import compute_metrics, grits_top, s_teds
from fasttab.structure import TableStructure

GT = TableStructure.from_span_maps(np.ones((3, 3)), np.array([[2, 1, 1], [1, 1, 1], [1, 1, 1]]), header_rows=1)
OTHER = TableStructure.from_span_maps(np.ones((3, 3)), np.ones((3, 3)), header_rows=1)


def test_identical_tables_score_one():
    assert s_teds(GT.to_html(), GT.to_html()) == pytest.approx(1.0)
    assert grits_top(GT, GT) == pytest.approx(1.0)


def test_errors_are_penalised():
    assert 0.0 < s_teds(GT.to_html(), OTHER.to_html()) < 1.0
    assert 0.0 < grits_top(GT, OTHER) < 1.0


def test_location_tokens_are_ignored_by_teds():
    tokenised = GT.to_html().replace("<td>", "<td><x_1><y_2>txt<x_3><y_4>", 1)
    assert s_teds(tokenised, GT.to_html()) == pytest.approx(1.0)


def test_grits_extra_row_matches_reference_formula():
    gt = TableStructure.from_span_maps(np.ones((2, 2)), np.ones((2, 2)))
    pred = TableStructure.from_span_maps(np.ones((3, 2)), np.ones((3, 2)))
    # 4 slots match perfectly; precision 4/6, recall 1 -> F = 0.8
    assert grits_top(gt, pred) == pytest.approx(0.8)


def test_compute_metrics_never_raises():
    scores = compute_metrics(["S-TEDS", "GriTS_Top"], "<table><tr><td", GT)
    assert set(scores) == {"S-TEDS", "GriTS_Top"}
