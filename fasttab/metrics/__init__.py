"""Evaluation metrics.

``compute_metrics`` is the single entry point used by training and evaluation; available
names are listed in :data:`METRICS`.
"""

from __future__ import annotations

from collections.abc import Callable

from fasttab.metrics.grits import grits_top
from fasttab.metrics.teds import s_teds, teds
from fasttab.structure import TableStructure

METRICS: dict[str, Callable[[str, TableStructure], float]] = {
    "S-TEDS": lambda gt_html, pred: s_teds(gt_html, pred.to_html()),
    "GriTS_Top": lambda gt_html, pred: grits_top(gt_html, pred),
}


def check_metric_names(names: list[str]) -> None:
    unknown = [n for n in names if n not in METRICS]
    if unknown:
        raise ValueError(f"Unknown metric(s) {unknown}; available: {sorted(METRICS)}")


def compute_metrics(names: list[str], gt_html: str, pred: TableStructure) -> dict[str, float]:
    """Score one prediction against the ground-truth HTML. A metric that fails scores 0."""
    scores = {}
    for name in names:
        try:
            scores[name] = float(METRICS[name](gt_html, pred))
        except Exception:  # malformed table: count as a total failure, never crash an evaluation
            scores[name] = 0.0
    return scores


__all__ = ["METRICS", "check_metric_names", "compute_metrics", "grits_top", "s_teds", "teds"]
