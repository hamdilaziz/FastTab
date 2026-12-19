import torch

from fasttab.checkpoint import convert_legacy_state_dict
from fasttab.data.dataset import TableSample, collate_tables
from fasttab.losses import FastTabLoss
from fasttab.models import FastTab
from fasttab.models.heads import adaptive_avg_pool1d_varlen, lines_from_logits


def _model(cfg):
    torch.manual_seed(0)
    return FastTab(cfg.model).eval()


def test_forward_shapes_and_decoding(tiny_cfg):
    model = _model(tiny_cfg)
    images = torch.rand(2, 3, 96, 160)
    out = model(images)
    m = tiny_cfg.model
    assert out.row_count_logits.shape == (2, m.max_rows)
    assert out.row_logits.shape == (2, m.max_rows + 1)
    assert out.rowspan_logits.shape[-1] == m.max_rowspan
    for table, R, C in zip(model.decode(out), out.n_rows.tolist(), out.n_cols.tolist(), strict=True):
        assert (table.n_rows, table.n_cols) == (R, C)
        assert len(table.row_lines) == R + 1 and table.row_lines[0] == 0.0
        assert abs(table.row_lines[-1] - 1.0) < 1e-5
        assert (table.row_lines[1:] >= table.row_lines[:-1]).all()
        table.to_html()


def test_padding_does_not_change_predictions(tiny_cfg):
    """A table must get the same prediction alone or padded in a batch with a larger image."""
    model = _model(tiny_cfg)
    small, large = torch.rand(3, 64, 120), torch.rand(3, 112, 200)
    alone = model(small[None])
    batch = collate_tables([TableSample(small, "a"), TableSample(large, "b")])
    together = model(batch.images, batch.image_sizes)
    R, C = int(alone.n_rows[0]), int(alone.n_cols[0])
    assert torch.equal(alone.n_rows[:1], together.n_rows[:1])
    torch.testing.assert_close(alone.row_lines[0, : R + 1], together.row_lines[0, : R + 1], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        alone.rowspan_logits[0, :R, :C], together.rowspan_logits[0, :R, :C], atol=1e-4, rtol=1e-4
    )


def test_varlen_pool_matches_pytorch():
    x = torch.rand(1, 4, 37)
    ref = torch.nn.functional.adaptive_avg_pool1d(x, 11)
    got = adaptive_avg_pool1d_varlen(torch.cat([x, torch.rand(1, 4, 9)], -1), torch.tensor([37]), 11)
    torch.testing.assert_close(got, ref)


def test_line_parametrisations():
    logits = torch.zeros(1, 6)
    paper = lines_from_logits(logits, torch.tensor([4]), margins=False)[0, :5]
    torch.testing.assert_close(paper, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    margins = lines_from_logits(logits, torch.tensor([4]), margins=True)[0, :5]
    torch.testing.assert_close(margins, torch.tensor([1, 2, 3, 4, 5]) / 6.0)


def _toy_batch():
    sample = TableSample(
        image=torch.rand(3, 64, 96), filename="x", n_rows=3, n_cols=2,
        row_lines=torch.tensor([0.05, 0.3, 0.6, 0.95]), col_lines=torch.tensor([0.02, 0.5, 0.98]),
        rowspan=torch.tensor([[1, 1], [2, 1], [1, 1]]), colspan=torch.tensor([[2, 1], [1, 1], [1, 1]]),
        anchors=torch.tensor([[True, False], [True, True], [False, True]]), header_rows=1,
        text_boxes=torch.tensor([[0.1, 0.1, 0.9, 0.25]]), text_cells=torch.tensor([[0, 1, 0, 2]]),
        gt_html="",
    )
    return collate_tables([sample, sample])


def test_loss_is_finite_and_differentiable(tiny_cfg):
    model = _model(tiny_cfg).train()
    batch = _toy_batch()
    m = tiny_cfg.model
    criterion = FastTabLoss(tiny_cfg.loss, m.max_rows, m.max_cols, m.max_rowspan, m.max_colspan, m.line_margins)
    for teacher in (None, (batch.row_lines, batch.col_lines, batch.n_rows, batch.n_cols)):
        model.zero_grad()
        loss, parts = criterion(model(batch.images, batch.image_sizes, teacher), batch)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(v) for v in parts.values())
        assert model.lines.row_proj.weight.grad.abs().sum() > 0


def test_span_context_extension_starts_as_identity(tiny_cfg):
    base = _model(tiny_cfg)
    tiny_cfg.model.span_context_layers = 1
    extended = _model(tiny_cfg)
    extended.load_state_dict(base.state_dict(), strict=False)
    images = torch.rand(1, 3, 64, 96)
    torch.testing.assert_close(base(images).rowspan_logits, extended(images).rowspan_logits)


def test_legacy_checkpoint_keys(tiny_cfg):
    model = _model(tiny_cfg)
    legacy = {}
    for key, value in model.state_dict().items():
        key = key.replace("recursion.z0", "z0").replace("recursion.", "trm.")
        key = key.replace("_ctx.pos.weight", "_ctx.pos.pe.weight")
        legacy[key] = value
    legacy["encoder.feature_updater.dummy"] = torch.zeros(1)
    FastTab(tiny_cfg.model).load_state_dict(convert_legacy_state_dict(legacy), strict=True)
