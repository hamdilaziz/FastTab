"""FastTab heads: Tiny Recursive Module, Lines Head and Spanning Head (paper §3.2–3.4).

All modules accept padded batches: ``lengths`` / ``mask`` arguments describe the valid part
of every sample so that padding never leaks into the predictions.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Mean of ``x`` over ``dim`` restricted to ``mask`` (broadcastable to ``x``)."""
    mask = mask.to(x.dtype)
    return (x * mask).sum(dim) / mask.sum(dim).clamp_min(1.0)


def length_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """``[B, max_len]`` boolean mask, True on valid positions."""
    return torch.arange(max_len, device=lengths.device)[None] < lengths[:, None]


def adaptive_avg_pool1d_varlen(x: torch.Tensor, lengths: torch.Tensor, out_size: int) -> torch.Tensor:
    """``F.adaptive_avg_pool1d`` applied to the first ``lengths[b]`` positions of each sample.

    x: ``[B, D, L]`` -> ``[B, D, out_size]``. Bin ``i`` averages ``[floor(i*L/S), ceil((i+1)*L/S))``,
    exactly like PyTorch's implementation for a single sample of length ``L``.
    """
    idx = torch.arange(out_size, device=x.device)[None]
    n = lengths[:, None]
    start = torch.div(idx * n, out_size, rounding_mode="floor")
    end = torch.div((idx + 1) * n + out_size - 1, out_size, rounding_mode="floor")
    pos = torch.arange(x.shape[-1], device=x.device)[None, None]
    weights = ((pos >= start[..., None]) & (pos < end[..., None])).to(x.dtype)  # [B, S, L]
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1.0)
    return torch.einsum("bdl,bsl->bds", x, weights)


class LatentRecursion(nn.Module):
    """Tiny Recursive Module: ``z_{t+1} = z_t + W_out GELU(W_in [LN(z_t), g])``, ``T`` times,
    with shared weights, starting from a learned ``z_0``."""

    def __init__(self, d_model: int, d_latent: int, steps: int):
        super().__init__()
        self.steps = steps
        self.z0 = nn.Parameter(torch.zeros(d_latent))
        self.norm_z = nn.LayerNorm(d_latent)
        self.fc_in = nn.Linear(d_latent + d_model, d_latent)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(d_latent, d_latent)

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        z = self.z0.unsqueeze(0).expand(g.shape[0], -1)
        for _ in range(self.steps):
            z = z + self.fc_out(self.act(self.fc_in(torch.cat([self.norm_z(z), g], dim=-1))))
        return z


class AxisTransformer(nn.Module):
    """1D sequence model along one axis: 1x1 projection, learned positions, a tiny PreNorm
    transformer and a depthwise/pointwise convolution for local smoothness.

    ``[B, d_in, L]`` -> ``[B, d_seq, L]``.
    """

    def __init__(self, d_in: int, d_seq: int = 256, layers: int = 2, heads: int = 4, d_ff: int = 512,
                 dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.max_len = max_len
        self.proj_in = nn.Conv1d(d_in, d_seq, kernel_size=1, bias=False)
        self.pos = nn.Embedding(max_len, d_seq)
        self.pos_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_seq, heads, d_ff, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.post_dw = nn.Conv1d(d_seq, d_seq, kernel_size=3, padding=1, groups=d_seq, bias=False)
        self.post_pw = nn.Conv1d(d_seq, d_seq, kernel_size=1, bias=False)
        self.post_act = nn.GELU()

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        length = x.shape[-1]
        positions = torch.arange(length, device=x.device).clamp_max(self.max_len - 1)
        h = self.proj_in(x).transpose(1, 2) + self.pos(positions)[None]
        h = self.enc(self.pos_dropout(h), src_key_padding_mask=~valid)
        h = h.transpose(1, 2) * valid[:, None].to(h.dtype)
        return self.post_act(self.post_pw(self.post_dw(h)))


class LinesHead(nn.Module):
    """Predicts row/column counts, header rows and separator logits.

    Separators: the contextualised axis sequence is pooled to a fixed number of slots and a
    shared linear layer gives one logit per slot. The slots of a table with ``K`` bands are
    turned into separators by :func:`lines_from_logits`.
    """

    def __init__(self, d_model: int, d_latent: int, max_rows: int, max_cols: int, n_extra_slots: int,
                 d_axis: int = 256, layers: int = 2, heads: int = 4, d_ff: int = 512, dropout: float = 0.1,
                 max_len: int = 512, count_hidden: int = 512):
        super().__init__()
        self.max_rows, self.max_cols = max_rows, max_cols
        self.row_slots = max_rows + n_extra_slots
        self.col_slots = max_cols + n_extra_slots
        self.row_ctx = AxisTransformer(d_model, d_axis, layers, heads, d_ff, dropout, max_len)
        self.col_ctx = AxisTransformer(d_model, d_axis, layers, heads, d_ff, dropout, max_len)
        self.row_proj = nn.Linear(d_axis, 1)
        self.col_proj = nn.Linear(d_axis, 1)
        summary = d_latent + 2 * d_axis
        self.fc_cnt = nn.Sequential(
            nn.Linear(summary, count_hidden), nn.GELU(), nn.Linear(count_hidden, max_rows + max_cols)
        )
        self.fc_header = nn.Sequential(
            nn.Linear(summary, count_hidden), nn.GELU(), nn.Linear(count_hidden, max_rows + 1)
        )

    def forward(self, z: torch.Tensor, fmap: torch.Tensor, valid_h: torch.Tensor, valid_w: torch.Tensor):
        _, _, hf, wf = fmap.shape
        mask_h = length_mask(valid_h, hf)  # [B, Hf]
        mask_w = length_mask(valid_w, wf)  # [B, Wf]
        rows = masked_mean(fmap, mask_w[:, None, None, :], dim=3)  # [B, D, Hf]
        cols = masked_mean(fmap, mask_h[:, None, :, None], dim=2)  # [B, D, Wf]
        rows = self.row_ctx(rows, mask_h)
        cols = self.col_ctx(cols, mask_w)
        row_global = masked_mean(rows, mask_h[:, None], dim=2)
        col_global = masked_mean(cols, mask_w[:, None], dim=2)

        row_logits = self.row_proj(adaptive_avg_pool1d_varlen(rows, valid_h, self.row_slots).transpose(1, 2))
        col_logits = self.col_proj(adaptive_avg_pool1d_varlen(cols, valid_w, self.col_slots).transpose(1, 2))

        summary = torch.cat([z, row_global, col_global], dim=-1)
        row_count_logits, col_count_logits = self.fc_cnt(summary).split([self.max_rows, self.max_cols], -1)
        return {
            "row_count_logits": row_count_logits,
            "col_count_logits": col_count_logits,
            "header_logits": self.fc_header(summary),
            "row_logits": row_logits.squeeze(-1),
            "col_logits": col_logits.squeeze(-1),
        }


def lines_from_logits(logits: torch.Tensor, counts: torch.Tensor, margins: bool) -> torch.Tensor:
    """Monotone separators from slot logits.

    - ``margins=False`` (paper, Eq. 8): slot 0 is unused, a softmax over slots ``1..K`` gives
      the band sizes and ``y_k = sum_{i<=k} p_i`` (``y_0 = 0``, ``y_K = 1``).
    - ``margins=True``: a softmax over slots ``0..K+1`` where slot 0 / ``K+1`` are the leading /
      trailing margins, so ``y_0 = p_0`` and ``y_K = 1 - p_{K+1}``.

    logits ``[B, S]``, counts ``[B]`` -> lines ``[B, S]`` (``lines[b, :K+1]`` are valid).
    """
    slots = torch.arange(logits.shape[1], device=logits.device)[None]
    k = counts[:, None]
    valid = (slots <= k + 1) if margins else ((slots >= 1) & (slots <= k))
    probs = logits.float().masked_fill(~valid, float("-inf")).softmax(-1)
    return probs.cumsum(-1)


class SpanHead(nn.Module):
    """Classifies rowspan/colspan of every grid slot from its ROI-aligned feature."""

    def __init__(self, d_model: int, max_rowspan: int, max_colspan: int, hidden: int = 512,
                 dropout: float = 0.1, context_layers: int = 0, d_context: int = 256, max_grid: int = 128):
        super().__init__()
        self.context = (
            GridContext(d_model, d_context, context_layers, max_grid) if context_layers > 0 else None
        )
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(),
        )
        self.out_r = nn.Linear(hidden // 2, max_rowspan)
        self.out_c = nn.Linear(hidden // 2, max_colspan)

    def forward(self, roi: torch.Tensor, grid_mask: torch.Tensor):
        """roi ``[B, R, C, D]``, grid_mask ``[B, R, C]`` -> two ``[B, R, C, n_classes]`` tensors."""
        if self.context is not None:
            roi = self.context(roi, grid_mask)
        h = self.mlp(roi)
        return self.out_r(h), self.out_c(h)


class GridContext(nn.Module):
    """Optional extension: lets grid slots exchange information (a slot can see that its
    neighbour has no text, which is a strong cue for merged cells). Residual and
    zero-initialised, so a model fine-tuned from a paper checkpoint starts unchanged."""

    def __init__(self, d_model: int, d: int, layers: int, max_grid: int):
        super().__init__()
        self.proj_in = nn.Linear(d_model, d)
        self.row_emb = nn.Embedding(max_grid, d)
        self.col_emb = nn.Embedding(max_grid, d)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.proj_out = nn.Linear(d, d_model)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, roi: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, R, C, D = roi.shape
        rows = torch.arange(R, device=roi.device).clamp_max(self.row_emb.num_embeddings - 1)
        cols = torch.arange(C, device=roi.device).clamp_max(self.col_emb.num_embeddings - 1)
        h = self.proj_in(roi) + self.row_emb(rows)[None, :, None] + self.col_emb(cols)[None, None, :]
        flat_mask = mask.reshape(B, R * C)
        h = self.enc(h.reshape(B, R * C, -1), src_key_padding_mask=~flat_mask)
        return roi + self.proj_out(h).reshape(B, R, C, D) * mask[..., None].to(roi.dtype)
