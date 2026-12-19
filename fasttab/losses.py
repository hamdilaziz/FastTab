"""FastTab training objective (paper §3.5), fully vectorised over the batch.

``L = w_count (CE_R + CE_C) + w_header CE_hdr + w_lines (MSE_rows + MSE_cols)
      + w_span (CE_rowspan + CE_colspan) + w_textcut L_textcut``

- counts / header rows: cross-entropy;
- separators: mean squared error on the cumulative separator positions;
- spans: cross-entropy at anchor slots only, merged cells up-weighted by ``w_merge``;
- text-cut (optional): soft penalty for a separator that crosses a text box it should not cross.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from fasttab.config import LossConfig
from fasttab.data.dataset import TableBatch
from fasttab.models.fasttab import FastTabOutput


def line_targets(lines: torch.Tensor, counts: torch.Tensor, margins: bool) -> torch.Tensor:
    """Ground-truth separators in the model parametrisation.

    ``margins=True``: image coordinates as is. ``margins=False`` (paper): table coordinates,
    ``u_k = (y_k - y_0) / (y_K - y_0)`` so that ``u_0 = 0`` and ``u_K = 1``.
    """
    if margins:
        return lines
    first = lines[:, :1]
    last = lines.gather(1, counts[:, None])
    return ((lines - first) / (last - first).clamp_min(1e-6)).clamp(0.0, 1.0)


class FastTabLoss(nn.Module):
    def __init__(self, cfg: LossConfig, max_rows: int, max_cols: int, max_rowspan: int, max_colspan: int,
                 margins: bool):
        super().__init__()
        self.cfg = cfg
        self.max_rows, self.max_cols = max_rows, max_cols
        self.max_rowspan, self.max_colspan = max_rowspan, max_colspan
        self.margins = margins

    def forward(self, out: FastTabOutput, batch: TableBatch) -> tuple[torch.Tensor, dict[str, float]]:
        cfg = self.cfg
        n_rows, n_cols = batch.n_rows, batch.n_cols

        l_count = F.cross_entropy(out.row_count_logits.float(), (n_rows.clamp(1, self.max_rows) - 1)) + F.cross_entropy(
            out.col_count_logits.float(), (n_cols.clamp(1, self.max_cols) - 1)
        )
        l_header = F.cross_entropy(out.header_logits.float(), batch.header_rows.clamp(0, self.max_rows))
        l_lines = self._lines_loss(out.row_logits, batch.row_lines, n_rows) + self._lines_loss(
            out.col_logits, batch.col_lines, n_cols
        )
        l_span = self._span_loss(out, batch)
        l_textcut = (
            self._textcut_loss(out, batch)
            if cfg.w_textcut > 0 and batch.text_boxes is not None
            else out.row_logits.new_zeros(())
        )

        total = (
            cfg.w_count * l_count + cfg.w_header * l_header + cfg.w_lines * l_lines
            + cfg.w_span * l_span + cfg.w_textcut * l_textcut
        )
        parts = {
            "count": l_count.detach(), "header": l_header.detach(), "lines": l_lines.detach(),
            "span": l_span.detach(), "textcut": l_textcut.detach(),
        }
        return total, parts

    # ------------------------------------------------------------------ separators
    def _predicted_lines(self, logits: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        from fasttab.models.heads import lines_from_logits

        return lines_from_logits(logits, counts, self.margins)

    def _lines_loss(self, logits: torch.Tensor, gt_lines: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """MSE between predicted and GT separators, averaged per table then over the batch.

        With the paper parametrisation ``y_0 = 0`` is fixed, so only ``y_1..y_K`` are supervised
        (as in the original implementation); with margins all ``K + 1`` separators are.
        """
        counts = counts.clamp(1, logits.shape[1] - (2 if self.margins else 1))
        pred = self._predicted_lines(logits, counts)
        target = line_targets(gt_lines.float(), counts, self.margins)
        width = min(pred.shape[1], target.shape[1])
        k = torch.arange(width, device=logits.device)[None]
        first = 0 if self.margins else 1
        mask = (k >= first) & (k <= counts[:, None])
        err = (pred[:, :width] - target[:, :width]).pow(2) * mask
        per_table = err.sum(1) / mask.sum(1).clamp_min(1)
        return per_table.mean()

    # ------------------------------------------------------------------ spans
    def _span_loss(self, out: FastTabOutput, batch: TableBatch) -> torch.Tensor:
        """CE at GT anchors that fall inside the grid the span head saw (predicted or teacher-forced)."""
        rs_logits, cs_logits = out.rowspan_logits.float(), out.colspan_logits.float()
        Rg, Cg = rs_logits.shape[1:3]
        Rt, Ct = batch.anchors.shape[1:]
        R, C = min(Rg, Rt), min(Cg, Ct)
        rs_logits, cs_logits = rs_logits[:, :R, :C], cs_logits[:, :R, :C]
        rows = torch.arange(R, device=rs_logits.device)[None, :, None]
        cols = torch.arange(C, device=rs_logits.device)[None, None, :]
        inside = (rows < out.grid_rows[:, None, None]) & (cols < out.grid_cols[:, None, None])
        mask = batch.anchors[:, :R, :C] & inside
        if not mask.any():
            return rs_logits.sum() * 0.0
        rs_gt = batch.rowspan[:, :R, :C].clamp(1, self.max_rowspan) - 1
        cs_gt = batch.colspan[:, :R, :C].clamp(1, self.max_colspan) - 1
        weight = torch.where((rs_gt > 0) | (cs_gt > 0), self.cfg.w_merge, 1.0) * mask

        ce_r = F.cross_entropy(rs_logits.permute(0, 3, 1, 2), rs_gt, reduction="none")
        ce_c = F.cross_entropy(cs_logits.permute(0, 3, 1, 2), cs_gt, reduction="none")
        # weighted mean per table, then mean over the tables that have supervised anchors
        w_sum = weight.flatten(1).sum(1)
        has = w_sum > 0
        per_table = ((ce_r + ce_c) * weight).flatten(1).sum(1) / w_sum.clamp_min(1.0)
        return per_table[has].mean()

    # ------------------------------------------------------------------ text-cut penalty
    def _textcut_loss(self, out: FastTabOutput, batch: TableBatch) -> torch.Tensor:
        """Soft count of internal separators that fall inside a text box they should not cross.

        A separator ``k`` is allowed inside a box when the box's cell spans across it.
        Row separators are weighted by box width, column separators by box height.
        """
        cfg = self.cfg
        boxes = batch.text_boxes.float()  # [B, N, 4] normalised x0 y0 x1 y1
        cells = batch.text_cells  # [B, N, 4] row, rowspan, col, colspan
        valid_box = batch.text_mask
        m = cfg.textcut_margin
        x0, y0 = (boxes[..., 0] - m).clamp(0, 1), (boxes[..., 1] - m).clamp(0, 1)
        x1, y1 = (boxes[..., 2] + m).clamp(0, 1), (boxes[..., 3] + m).clamp(0, 1)

        def axis_penalty(logits, counts, lo, hi, start, span, weight):
            counts = counts.clamp(1, logits.shape[1] - (2 if self.margins else 1))
            lines = self._predicted_lines(logits, counts)  # [B, S]
            k = torch.arange(lines.shape[1], device=lines.device)[None]
            internal = (k >= 1) & (k < counts[:, None])  # separators 1..K-1
            pos = lines[:, :, None]  # [B, S, 1]
            inside = torch.sigmoid((pos - lo[:, None]) / cfg.textcut_tau) * torch.sigmoid(
                (hi[:, None] - pos) / cfg.textcut_tau
            )  # [B, S, N]
            kk = k[:, :, None]
            crossed_by_cell = (kk > start[:, None]) & (kk < (start + span)[:, None])
            allowed = internal[:, :, None] & valid_box[:, None] & ~crossed_by_cell
            penalty = (inside * allowed * weight[:, None]).sum(2)  # [B, S]
            n_internal = internal.sum(1)
            per_table = (penalty * internal).sum(1) / n_internal.clamp_min(1)
            return per_table, n_internal > 0

        row_pen, row_has = axis_penalty(out.row_logits, batch.n_rows, y0, y1, cells[..., 0], cells[..., 1],
                                        (x1 - x0).clamp_min(0))
        col_pen, col_has = axis_penalty(out.col_logits, batch.n_cols, x0, x1, cells[..., 2], cells[..., 3],
                                        (y1 - y0).clamp_min(0))
        has_boxes = valid_box.any(1)
        per_table = row_pen + col_pen
        keep = has_boxes & (row_has | col_has)
        if not keep.any():
            return per_table.sum() * 0.0
        return per_table[keep].mean()
