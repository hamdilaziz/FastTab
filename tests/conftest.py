import pytest

from fasttab.config import ExperimentConfig, load_config


def tiny_config(**overrides) -> ExperimentConfig:
    cfg = load_config(None, [
        "model.max_rows=12", "model.max_cols=8", "model.max_rowspan=12", "model.max_colspan=8",
        "model.encoder_channels=[4,8,8,16,16,16]", "model.encoder_dsc_channels=[16,16,16,32]",
        "model.encoder_dropout=0.0", "model.d_latent=16", "model.d_axis=16", "model.axis_ff=32",
        "model.axis_heads=2", "model.count_hidden=16", "model.span_hidden=16",
        "model.axis_dropout=0.0", "model.span_dropout=0.0",
        "data.num_workers=0", "train.device=cpu", "train.amp=none",
    ])
    for key, value in overrides.items():
        section, name = key.split("__")
        setattr(getattr(cfg, section), name, value)
    return cfg


@pytest.fixture
def tiny_cfg() -> ExperimentConfig:
    return tiny_config()
