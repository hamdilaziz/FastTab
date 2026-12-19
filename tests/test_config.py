from pathlib import Path

import pytest

from fasttab.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("name", ["pubtabnet", "fintabnet", "pubtables1m", "scitsr", "synthetic"])
def test_dataset_configs_load(name):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    assert cfg.model.recursion_steps == 6
    assert cfg.train.output_dir.startswith("runs/")


def test_paper_caps_and_batch_sizes():
    expected = {
        "pubtabnet": ((50, 30, 10, 10), 16),
        "fintabnet": ((85, 30, 10, 25), 10),
        "pubtables1m": ((85, 52, 55, 40), 10),
        "scitsr": ((60, 66, 17, 17), 8),
    }
    for name, (caps, batch) in expected.items():
        m = load_config(CONFIGS / f"{name}.yaml").model
        assert (m.max_rows, m.max_cols, m.max_rowspan, m.max_colspan) == caps
        assert load_config(CONFIGS / f"{name}.yaml").train.batch_size == batch


def test_overrides_are_typed_and_validated():
    cfg = load_config(CONFIGS / "fintabnet.yaml", ["train.lr=3e-5", "model.recursion_steps=4"])
    assert cfg.train.lr == pytest.approx(3e-5)
    assert cfg.model.recursion_steps == 4
    with pytest.raises(KeyError):
        load_config(None, ["model.does_not_exist=1"])
