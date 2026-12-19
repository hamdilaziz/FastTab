"""GriTS_Top (Smock et al., 2023): grid table similarity on the cell topology.

Every grid slot holds the box of its cell relative to the slot (``relspan`` grid); the
score is the F-score of the factored two-dimensional most-similar-substructures alignment of
the two grids, with IoU as the slot similarity. This is a vectorised re-implementation of the
reference algorithm: the inner 1D alignments of all row pairs are computed at once.
"""

from __future__ import annotations

import numpy as np

from fasttab.structure import TableStructure


def _iou_matrix(true_grid: np.ndarray, pred_grid: np.ndarray) -> np.ndarray:
    """IoU between every true slot and every predicted slot: ``[Rt, Ct, Rp, Cp]``."""
    t = true_grid[:, :, None, None, :]
    p = pred_grid[None, None, :, :, :]
    ix = np.clip(np.minimum(t[..., 2], p[..., 2]) - np.maximum(t[..., 0], p[..., 0]), 0, None)
    iy = np.clip(np.minimum(t[..., 3], p[..., 3]) - np.maximum(t[..., 1], p[..., 1]), 0, None)
    inter = ix * iy
    area_t = (t[..., 2] - t[..., 0]) * (t[..., 3] - t[..., 1])
    area_p = (p[..., 2] - p[..., 0]) * (p[..., 3] - p[..., 1])
    union = area_t + area_p - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def _batched_align_1d(rewards: np.ndarray) -> np.ndarray:
    """Best 1D alignment score for a batch of sequence pairs.

    rewards ``[..., n, m]`` -> scores ``[...]`` (monotone alignment, gaps cost nothing).
    """
    *batch, n, m = rewards.shape
    dp = np.zeros((*batch, n + 1, m + 1))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[..., i, j] = np.maximum(
                dp[..., i - 1, j - 1] + rewards[..., i - 1, j - 1],
                np.maximum(dp[..., i - 1, j], dp[..., i, j - 1]),
            )
    return dp[..., n, m]


def _align_outer(pair_scores: np.ndarray) -> tuple[list[int], list[int], float]:
    """2D outer alignment given the score of matching every true row with every predicted row."""
    n, m = pair_scores.shape
    dp = np.zeros((n + 1, m + 1))
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    ptr[1:, 0] = -1
    ptr[0, 1:] = 1
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = dp[i - 1, j - 1] + pair_scores[i - 1, j - 1]
            up, left = dp[i - 1, j], dp[i, j - 1]
            best = max(diag, up, left)
            dp[i, j] = best
            ptr[i, j] = 0 if diag == best else (-1 if up == best else 1)
    i, j = n, m
    true_idx, pred_idx = [], []
    while i > 0 or j > 0:
        if ptr[i, j] == -1:
            i -= 1
        elif ptr[i, j] == 1:
            j -= 1
        else:
            i, j = i - 1, j - 1
            true_idx.append(i)
            pred_idx.append(j)
    return true_idx[::-1], pred_idx[::-1], float(dp[n, m])


def _fscore(match: float, n_true: int, n_pred: int) -> tuple[float, float, float]:
    precision = match / n_pred if n_pred > 0 else 1.0
    recall = match / n_true if n_true > 0 else 1.0
    f = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return f, precision, recall


def grits_top_from_grids(true_grid: np.ndarray, pred_grid: np.ndarray) -> dict[str, float]:
    if true_grid.size == 0 or pred_grid.size == 0:
        return {"grits_top": 0.0, "precision": 0.0, "recall": 0.0, "upper_bound": 0.0}
    rewards = _iou_matrix(true_grid, pred_grid)  # [Rt, Ct, Rp, Cp]
    # rows: score of aligning true row i with predicted row j = best 1D alignment of their columns
    row_pair = _batched_align_1d(rewards.transpose(0, 2, 1, 3))  # [Rt, Rp, Ct, Cp] -> [Rt, Rp]
    col_pair = _batched_align_1d(rewards.transpose(1, 3, 0, 2))  # [Ct, Cp, Rt, Rp] -> [Ct, Cp]
    t_rows, p_rows, row_score = _align_outer(row_pair)
    t_cols, p_cols, col_score = _align_outer(col_pair)

    n_true = true_grid.shape[0] * true_grid.shape[1]
    n_pred = pred_grid.shape[0] * pred_grid.shape[1]
    upper, _, _ = _fscore(min(row_score, col_score), n_true, n_pred)
    match = 0.0
    if t_rows and t_cols:
        tr, pr = np.array(t_rows)[:, None], np.array(p_rows)[:, None]
        tc, pc = np.array(t_cols)[None, :], np.array(p_cols)[None, :]
        match = float(rewards[tr, tc, pr, pc].sum())
    f, precision, recall = _fscore(match, n_true, n_pred)
    return {"grits_top": f, "precision": precision, "recall": recall, "upper_bound": upper}


def grits_top(gt: TableStructure | str, pred: TableStructure | str) -> float:
    """GriTS_Top between two tables given as structures or HTML strings."""
    gt = TableStructure.from_html(gt) if isinstance(gt, str) else gt
    pred = TableStructure.from_html(pred) if isinstance(pred, str) else pred
    return grits_top_from_grids(gt.relspan_grid(), pred.relspan_grid())["grits_top"]
