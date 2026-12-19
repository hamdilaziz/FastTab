"""Evaluation loop: predictions, metrics and throughput."""

from __future__ import annotations

import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from fasttab.metrics import compute_metrics
from fasttab.models import FastTab
from fasttab.structure import TableStructure


@dataclass
class EvalResult:
    metrics: dict[str, float]
    per_sample: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        return " | ".join(f"{k}: {v:.4f}" for k, v in self.metrics.items())


def autocast_context(device: torch.device, amp: str):
    if device.type != "cuda" or amp == "none":
        return nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _score(args):
    names, gt_html, pred = args
    return compute_metrics(names, gt_html, pred)


def _is_complex(html: str) -> bool:
    return "rowspan" in html or "colspan" in html


@torch.no_grad()
def evaluate(
    model: FastTab,
    loader: DataLoader,
    device: torch.device,
    metric_names: list[str],
    amp: str = "none",
    workers: int = 0,
    keep_predictions: bool = False,
    progress: bool = True,
) -> EvalResult:
    """Predict every table of ``loader`` and score it against its ground-truth HTML.

    Reported speed follows the paper's protocol: the timed region covers the host-to-device
    copy, the forward pass and the construction of the predicted structure/HTML, and excludes
    data loading and metric computation.
    """
    model.eval()
    gts, preds, names = [], [], []
    counts = defaultdict(list)
    elapsed, n_images = 0.0, 0
    for batch in tqdm(loader, desc="evaluate", disable=not progress, leave=False):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        images = batch.images.to(device, non_blocking=True)
        sizes = batch.image_sizes.to(device, non_blocking=True)
        with autocast_context(device, amp):
            out = model(images, sizes)
        tables = model.decode(out)
        html = [t.to_html() for t in tables]  # part of the timed protocol
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        n_images += len(batch)
        del html

        preds.extend(tables)
        gts.extend(batch.gt_html)
        names.extend(batch.filenames)
        if batch.has_targets:
            counts["rows_acc"] += (out.n_rows.cpu() == batch.n_rows).tolist()
            counts["cols_acc"] += (out.n_cols.cpu() == batch.n_cols).tolist()
            counts["header_acc"] += (out.header_rows.cpu() == batch.header_rows).tolist()

    jobs = [(metric_names, g, p) for g, p in zip(gts, preds, strict=True)]
    if workers > 1 and len(jobs) > 64:
        with ProcessPoolExecutor(workers) as pool:
            scores = list(pool.map(_score, jobs, chunksize=16))
    else:
        scores = [_score(job) for job in jobs]

    metrics: dict[str, float] = {}
    for name in metric_names:
        values = np.array([s[name] for s in scores])
        metrics[name] = float(values.mean()) if len(values) else 0.0
        complex_mask = np.array([_is_complex(g) for g in gts], dtype=bool)
        if complex_mask.any() and (~complex_mask).any():
            metrics[f"{name}/simple"] = float(values[~complex_mask].mean())
            metrics[f"{name}/complex"] = float(values[complex_mask].mean())
    for key, values in counts.items():
        metrics[key] = float(np.mean(values))
    metrics["fps"] = n_images / max(elapsed, 1e-9)

    per_sample = []
    if keep_predictions:
        for name, gt, pred, score in zip(names, gts, preds, scores, strict=True):
            per_sample.append({"filename": name, "gt_html": gt, **prediction_record(pred), **score})
    return EvalResult(metrics, per_sample)


def prediction_record(table: TableStructure) -> dict:
    """JSON-serialisable view of a prediction."""
    return {
        "pred_html": table.to_html(),
        "n_rows": table.n_rows,
        "n_cols": table.n_cols,
        "header_rows": table.header_rows,
        "row_lines": None if table.row_lines is None else [round(float(v), 5) for v in table.row_lines],
        "col_lines": None if table.col_lines is None else [round(float(v), 5) for v in table.col_lines],
        "cells": [[c.row, c.col, c.rowspan, c.colspan] for c in table.cells],
    }
