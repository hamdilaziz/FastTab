"""End-to-end: synthetic data -> prepare -> train -> evaluate -> predict."""

import json

import numpy as np
import pytest
from PIL import Image

from fasttab.cli import main
from fasttab.data.annotations import build_record, validate_record
from fasttab.data.synthetic import random_structure, render_table, write_synthetic_dataset

from .conftest import tiny_config


def test_targets_from_synthetic_table():
    import random

    rng = random.Random(3)
    for _ in range(20):
        table = random_structure(rng)
        image, html = render_table(table, rng)
        record = build_record(html, image, "x.png")
        assert not validate_record(record)
        assert (record["R"], record["C"]) == (table.n_rows, table.n_cols)
        # separators never cut through the text of single-span cells
        rows = np.array(record["row_lines01"]) * image.height
        for (x0, y0, x1, y1), (r, c) in zip(record["text_boxes_xyxy"], record["text_boxes_rc"], strict=True):
            if record["rowspan"][r][c] == 1:
                assert rows[r] <= y0 + 2.5 and rows[r + 1] >= y1 - 2.5


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    main(["synth", "--out", str(root), "--train", "24", "--valid", "8", "--test", "8"])
    return root


def test_prepare_writes_records(synthetic_root):
    lines = (synthetic_root / "train.jsonl").read_text().splitlines()
    assert len(lines) == 24
    assert {"row_lines01", "rowspan", "html", "text_boxes_rc"} <= set(json.loads(lines[0]))


def test_train_evaluate_predict(synthetic_root, tmp_path):
    from fasttab.checkpoint import load_model
    from fasttab.data import build_dataset, build_loader
    from fasttab.engine import Predictor, Trainer, evaluate

    cfg = tiny_config()
    cfg.data.root = str(synthetic_root)
    cfg.train.output_dir = str(tmp_path / "run")
    cfg.train.batch_size = 4
    cfg.train.max_steps = 6
    cfg.train.eval_every = 3
    cfg.train.save_every = 3
    cfg.train.log_every = 2
    cfg.train.lr = 1e-3
    cfg.train.ema_decay = 0.9
    cfg.train.metrics = ["S-TEDS", "GriTS_Top"]
    metrics = Trainer(cfg).train()
    assert 0.0 <= metrics["S-TEDS"] <= 1.0 and metrics["fps"] > 0
    assert (tmp_path / "run" / "best.pt").exists() and (tmp_path / "run" / "last.pt").exists()

    # resuming continues from the saved step
    trainer = Trainer(cfg)
    assert trainer.step == 6

    model, loaded_cfg = load_model(tmp_path / "run" / "best.pt")
    loader = build_loader(loaded_cfg, build_dataset(loaded_cfg, "test"), 4, train=False)
    result = evaluate(model, loader, model.recursion.z0.device, ["S-TEDS"], keep_predictions=True)
    assert len(result.per_sample) == 8

    predictor = Predictor.from_checkpoint(tmp_path / "run" / "best.pt", device="cpu")
    image = Image.open(next((synthetic_root / "test").iterdir()))
    table = predictor(image)
    assert len(table.cell_boxes(image.width, image.height)) == len(table.cells)
