"""The FastTab model: encoder -> Tiny Recursive Module -> Lines Head -> Spanning Head.

Everything is predicted in one forward pass (no autoregressive decoding):

1. the encoder produces a feature map ``F`` (``d_model x H/16 x W/8``);
2. the TRM refines a latent ``z`` from the global descriptor ``GAP(F)``;
3. the Lines Head predicts the number of rows/columns, the header rows and the separators;
4. the grid defined by the separators is ROI-aligned on ``F`` and the Spanning Head classifies
   the rowspan/colspan of every slot;
5. :meth:`FastTab.decode` turns the outputs into :class:`~fasttab.structure.TableStructure`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torchvision.ops import roi_align

from fasttab.config import ModelConfig
from fasttab.models.encoder import FCNEncoder
from fasttab.models.heads import LatentRecursion, LinesHead, SpanHead, length_mask, lines_from_logits, masked_mean
from fasttab.structure import TableStructure


@dataclass
class FastTabOutput:
    row_count_logits: torch.Tensor  # [B, max_rows]      class k -> k+1 rows
    col_count_logits: torch.Tensor  # [B, max_cols]
    header_logits: torch.Tensor  # [B, max_rows+1]    class k -> k header rows
    row_logits: torch.Tensor  # [B, row_slots]
    col_logits: torch.Tensor  # [B, col_slots]
    n_rows: torch.Tensor  # [B] predicted counts
    n_cols: torch.Tensor
    header_rows: torch.Tensor  # [B]
    row_lines: torch.Tensor  # [B, row_slots] predicted separators, [:, k] = y_k ([:R+1] valid)
    col_lines: torch.Tensor
    grid_rows: torch.Tensor  # [B] rows of the grid used for the span head (predicted or teacher-forced)
    grid_cols: torch.Tensor
    rowspan_logits: torch.Tensor  # [B, Rg, Cg, max_rowspan]
    colspan_logits: torch.Tensor  # [B, Rg, Cg, max_colspan]


class FastTab(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = FCNEncoder(
            cfg.in_channels, tuple(cfg.encoder_channels), tuple(cfg.encoder_dsc_channels),
            cfg.encoder_dropout, cfg.encoder_fp32_tail,
        )
        d_model = self.encoder.out_channels
        self.recursion = LatentRecursion(d_model, cfg.d_latent, cfg.recursion_steps)
        self.lines = LinesHead(
            d_model, cfg.d_latent, cfg.max_rows, cfg.max_cols, n_extra_slots=2 if cfg.line_margins else 1,
            d_axis=cfg.d_axis, layers=cfg.axis_layers, heads=cfg.axis_heads, d_ff=cfg.axis_ff,
            dropout=cfg.axis_dropout, max_len=cfg.axis_max_len, count_hidden=cfg.count_hidden,
        )
        self.span = SpanHead(
            d_model, cfg.max_rowspan, cfg.max_colspan, cfg.span_hidden, cfg.span_dropout,
            context_layers=cfg.span_context_layers, max_grid=max(cfg.max_rows, cfg.max_cols),
        )

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        images: torch.Tensor,
        image_sizes: torch.Tensor | None = None,
        teacher_lines: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> FastTabOutput:
        """
        images: ``[B, 3, H, W]`` (zero padded); image_sizes: ``[B, 2]`` valid ``(h, w)``.
        teacher_lines: optional ``(row_lines, col_lines, n_rows, n_cols)`` used instead of the
        predictions to build the ROI grid (teacher forcing during training).
        """
        B = images.shape[0]
        if image_sizes is None:
            image_sizes = torch.tensor([images.shape[2:]] * B, device=images.device)
        fmap = self.encoder(images, image_sizes)
        valid_h, valid_w = self.encoder.feature_size(image_sizes[:, 0], image_sizes[:, 1])
        valid_h = valid_h.clamp(1, fmap.shape[2])
        valid_w = valid_w.clamp(1, fmap.shape[3])
        fmask = length_mask(valid_h, fmap.shape[2])[:, :, None] & length_mask(valid_w, fmap.shape[3])[:, None, :]

        g = masked_mean(fmap.flatten(2), fmask.flatten(1)[:, None], dim=2)
        z = self.recursion(g)
        heads = self.lines(z, fmap, valid_h, valid_w)

        n_rows = heads["row_count_logits"].argmax(-1) + 1
        n_cols = heads["col_count_logits"].argmax(-1) + 1
        header_rows = torch.minimum(heads["header_logits"].argmax(-1), n_rows)
        row_lines = lines_from_logits(heads["row_logits"], n_rows, self.cfg.line_margins)
        col_lines = lines_from_logits(heads["col_logits"], n_cols, self.cfg.line_margins)

        if teacher_lines is not None:
            grid_row_lines, grid_col_lines, grid_rows, grid_cols = teacher_lines
        else:
            grid_row_lines, grid_col_lines, grid_rows, grid_cols = row_lines, col_lines, n_rows, n_cols

        roi, grid_mask = self.pool_grid(fmap, valid_h, valid_w, grid_row_lines, grid_col_lines, grid_rows, grid_cols)
        rowspan_logits, colspan_logits = self.span(roi, grid_mask)

        return FastTabOutput(
            row_count_logits=heads["row_count_logits"], col_count_logits=heads["col_count_logits"],
            header_logits=heads["header_logits"], row_logits=heads["row_logits"], col_logits=heads["col_logits"],
            n_rows=n_rows, n_cols=n_cols, header_rows=header_rows, row_lines=row_lines, col_lines=col_lines,
            grid_rows=grid_rows, grid_cols=grid_cols,
            rowspan_logits=rowspan_logits, colspan_logits=colspan_logits,
        )

    @staticmethod
    def pool_grid(fmap, valid_h, valid_w, row_lines, col_lines, n_rows, n_cols):
        """ROI-align (1x1) every slot of every grid. Returns ``[B, Rg, Cg, D]`` and the slot mask."""
        B, D = fmap.shape[:2]
        Rg = max(int(n_rows.max()), 1)
        Cg = max(int(n_cols.max()), 1)
        r = torch.arange(Rg, device=fmap.device)
        c = torch.arange(Cg, device=fmap.device)
        grid_mask = (r[None, :, None] < n_rows[:, None, None]) & (c[None, None, :] < n_cols[:, None, None])

        # separators in feature-map units; positions beyond a sample's own count are masked out
        ys = row_lines[:, : Rg + 1].float() * valid_h[:, None].float()
        xs = col_lines[:, : Cg + 1].float() * valid_w[:, None].float()
        y0, y1 = ys[:, :-1, None].expand(B, Rg, Cg), ys[:, 1:, None].expand(B, Rg, Cg)
        x0, x1 = xs[:, None, :-1].expand(B, Rg, Cg), xs[:, None, 1:].expand(B, Rg, Cg)
        y1 = torch.maximum(y1, y0 + 1e-3)
        x1 = torch.maximum(x1, x0 + 1e-3)
        fmap = _replicate_padding(fmap, valid_h, valid_w)
        batch_idx = torch.arange(B, device=fmap.device, dtype=torch.float32)[:, None, None].expand(B, Rg, Cg)
        boxes = torch.stack([batch_idx, x0, y0, x1, y1], dim=-1)[grid_mask]  # [N, 5]
        pooled = roi_align(fmap.float(), boxes, output_size=(1, 1), aligned=True).flatten(1)  # [N, D]
        roi = fmap.new_zeros((B, Rg, Cg, D), dtype=pooled.dtype)
        roi[grid_mask] = pooled
        return roi, grid_mask

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def decode(self, out: FastTabOutput) -> list[TableStructure]:
        """Turn raw outputs into table structures (anchors placed greedily, see
        :meth:`TableStructure.from_span_maps`). Uses the grid the span head saw."""
        rs = (out.rowspan_logits.argmax(-1) + 1).cpu().numpy()
        cs = (out.colspan_logits.argmax(-1) + 1).cpu().numpy()
        n_rows, n_cols = out.n_rows.cpu().tolist(), out.n_cols.cpu().tolist()
        headers = out.header_rows.cpu().tolist()
        row_lines, col_lines = out.row_lines.float().cpu().numpy(), out.col_lines.float().cpu().numpy()
        tables = []
        for b in range(len(n_rows)):
            R, C = n_rows[b], n_cols[b]
            tables.append(
                TableStructure.from_span_maps(
                    rs[b, :R, :C], cs[b, :R, :C], header_rows=headers[b],
                    row_lines=row_lines[b, : R + 1],
                    col_lines=col_lines[b, : C + 1],
                )
            )
        return tables

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _replicate_padding(fmap: torch.Tensor, valid_h: torch.Tensor, valid_w: torch.Tensor) -> torch.Tensor:
    """Fill the padded area with the border values of each sample, so bilinear sampling at the
    edge of a table behaves exactly as for an unpadded image (where ROI Align clamps to the
    last row/column)."""
    B, D, H, W = fmap.shape
    if bool((valid_h == H).all() and (valid_w == W).all()):
        return fmap
    rows = torch.minimum(torch.arange(H, device=fmap.device)[None], valid_h[:, None] - 1)  # [B, H]
    cols = torch.minimum(torch.arange(W, device=fmap.device)[None], valid_w[:, None] - 1)  # [B, W]
    fmap = fmap.gather(2, rows[:, None, :, None].expand(B, D, H, W))
    return fmap.gather(3, cols[:, None, None, :].expand(B, D, H, W))
