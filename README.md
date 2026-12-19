# FastTab

**A fast table recognizer with a Tiny Recursive Module and 1D Transformers** — official implementation of
[FastTab (ICDAR 2026)](https://link.springer.com/chapter/10.1007/978-3-032-36042-7_4) · [arXiv:2605.22422](https://arxiv.org/abs/2605.22422)

FastTab predicts the full structure of a table image (rows, columns, separators, merged cells,
header rows) in **one forward pass**, with no autoregressive decoding. It runs at ~40 FPS
on an A100 and ~5 FPS on a CPU.

```
image ─► FCN encoder ─► F (1024 × H/16 × W/8)
                         ├─ GAP ─► Tiny Recursive Module: z ← z + ψ([LN(z), g])  (T = 6)
                         ├─ mean over W ─► 1D transformer ─┐
                         └─ mean over H ─► 1D transformer ─┴─► Lines Head: #rows, #cols, header rows,
                                                                monotone separators (softmax + cumsum)
                         grid ─► ROI Align (1×1 per slot) ─► Spanning Head: rowspan / colspan per anchor
```

| Dataset      | Metric       | FastTab | FPS (A100) |
|--------------|--------------|---------|-----------:|
| PubTabNet    | S-TEDS       | 96.8    | 44.9 |
| FinTabNet    | S-TEDS       | 98.2    | 41.8 |
| PubTables-1M | GriTS_Top    | 98.27   | 39.5 |
| SciTSR       | CAR F1       | 99.5    | 35.5 |

*(numbers from the paper)*

---

## Installation

```bash
git clone https://github.com/hamdilaziz/FastTab && cd FastTab
pip install -e ".[dev]"          # add ,wandb for Weights & Biases logging
pytest                           # ~1 min on CPU, no dataset needed
```

## Five-minute tour (no dataset needed)

```bash
fasttab synth --out data/synthetic                 # renders 640 random tables + annotations
fasttab train -c configs/synthetic.yaml            # tiny model, trains on a laptop CPU
fasttab evaluate --checkpoint runs/synthetic/best.pt --split test
fasttab predict  --checkpoint runs/synthetic/best.pt data/synthetic/test --draw overlays/
```

From Python:

```python
from fasttab import Predictor

predictor = Predictor.from_checkpoint("runs/fintabnet/best.pt")
table = predictor("table.png")          # -> TableStructure
print(table)                            # TableStructure(12x5, cells=58, merged=2, header_rows=1)
html = table.to_html()                  # <table><thead>...</thead><tbody>...</tbody></table>
boxes = table.cell_boxes(width, height) # pixel box of every cell, from the predicted separators
```

## Data

FastTab is trained on table crops annotated with HTML whose cells carry the text box as
location tokens: `<td><x_36><y_36>Revenue<x_137><y_52></td>`. `fasttab prepare` turns these
labels into training records: it parses the grid, then estimates the row/column
separators from the text boxes in three passes (band extents → gap refinement → global
dynamic-programming snapping that avoids text and follows ruling lines).

```
data/fintabnet/
├── train/  valid/  test/        # images
└── train.jsonl valid.jsonl test.jsonl
```

```bash
fasttab prepare --labels labels.pkl --split train --images data/fintabnet/train --out data/fintabnet/train.jsonl
```

`--labels` accepts the project's `labels.pkl` (`{"ground_truth": {split: {filename: {"text": html}}}}`)
or a JSONL of `{"filename", "html"}`. Files produced by the original exploration code
(`processed_<split>_annotations_new.jsonl`) can be used as they are:
`--set data.annotation_pattern=processed_{split}_annotations_new.jsonl`.

Each record also stores the structure-only HTML of the **complete** table, which is the
reference used by the evaluation (predictions are never compared to a ground truth truncated
to the model's grid capacity).

## Training

```bash
fasttab train -c configs/pubtabnet.yaml
fasttab train -c configs/fintabnet.yaml   --set train.init_from=runs/pubtabnet/best.pt
fasttab train -c configs/pubtables1m.yaml --set data.root=/data/pubtables train.batch_size=16
```

Configs are plain YAML (`configs/base.yaml` holds the paper's recipe, dataset files only set
the grid caps, image scale and batch size). Any value can be overridden with `--set key=value`.
Training resumes automatically from `<output_dir>/last.pt`; the best checkpoint on the
monitored metric is `<output_dir>/best.pt`, and `log.jsonl` holds every logged value.

| Dataset | (R_max, C_max, RS_max, CS_max) | batch | image scale | metric |
|---|---|---|---|---|
| PubTabNet    | (50, 30, 10, 10) | 16 | 1.5 | S-TEDS |
| FinTabNet    | (85, 30, 10, 25) | 10 | 1.0 | S-TEDS |
| PubTables-1M | (85, 52, 55, 40) | 10 | 1.5 | GriTS_Top |
| SciTSR       | (60, 66, 17, 17) |  8 | 1.0 | GriTS_Top / S-TEDS |

Recipe: AdamW, lr 1e-5 with warmup and cosine decay, bf16 autocast; the Spanning Head sees
ground-truth separators (with noise) for a fraction of the batches, annealed from 100 % to 20 %.

## Evaluation and speed

```bash
fasttab evaluate --checkpoint runs/fintabnet/best.pt --split test --metrics S-TEDS GriTS_Top --out results.json
```

Prints the metrics (overall and on simple / complex tables), the count and header accuracies,
and the throughput. As in the paper, the timed region covers the host→device copy, the
forward pass and the construction of the predicted HTML (batch size 11, no resizing), and
excludes data loading and metrics. `--out` saves every prediction with its per-table scores.

## Checkpoints of the original code

Checkpoints produced by the exploration code (`outputs/TRR_fintabnet/best_19.pt`, …) load
directly — give the config of the dataset they were trained on so the grid caps match:

```bash
fasttab evaluate --checkpoint outputs/TRR_fintabnet/best_19.pt -c configs/fintabnet.yaml --split test
fasttab convert  --checkpoint outputs/TRR_fintabnet/best_19.pt -c configs/fintabnet.yaml --out fintabnet.pt
```

## What changed compared to the exploration code

Same architecture and weights layout, with these fixes and additions:

- **Batching is exact.** Instance norms ignore padding and padded areas stay at zero, axis
  pooling and the global descriptor are masked, and separators are mapped to each image's own
  extent. Before, a table padded in a batch saw a stretched grid and different features.
  `tests/test_model.py::test_padding_does_not_change_predictions` guards this.
- **Training recipe.** The training set is shuffled (it was not), the cosine schedule spans
  the actual run (it was spread over 5000 epochs, i.e. constant), there is a warmup and no
  weight decay on norms/embeddings; batches are bucketed by image size.
- **Honest evaluation.** The whole validation split can be used (it was cut to 1000 tables),
  the reference is the full ground-truth table, and a malformed prediction scores 0 instead of
  being dropped from the average.
- **Speed.** The losses, ROI grid and decoding are vectorised (no per-cell Python loops or
  `.item()` syncs on the GPU); GriTS and the data preparation are vectorised too.
- **Optional extensions** (off by default, paper setting = defaults):
  `model.line_margins=true` predicts the margins around the table, so separators are in exact
  image coordinates (for loose crops); `model.span_context_layers=N` lets grid slots attend to
  each other before span classification (zero-initialised, safe to fine-tune from a paper
  checkpoint); `train.ema_decay=0.999` evaluates an exponential moving average of the weights.

## Repository layout

```
fasttab/
├── structure.py          # TableStructure: the one representation for GT, predictions, HTML, metrics
├── config.py             # typed configs, YAML inheritance, --set overrides
├── data/
│   ├── html_parsing.py   # tokenised HTML -> logical cells
│   ├── geometry.py       # separator estimation (first pass, refinement, DP snapping)
│   ├── annotations.py    # record building (the `prepare` command)
│   ├── dataset.py        # datasets, padding-aware collation, size-bucketed batches
│   ├── transforms.py     # resizing, text anonymisation
│   └── synthetic.py      # random table renderer
├── models/
│   ├── encoder.py        # FCN encoder, 2D positional encoding
│   ├── heads.py          # Tiny Recursive Module, Lines Head, Spanning Head
│   └── fasttab.py        # the model and its decoding
├── losses.py
├── metrics/              # S-TEDS, GriTS_Top
├── engine/               # Trainer, evaluate(), Predictor
├── checkpoint.py         # I/O, legacy checkpoint conversion
└── cli.py
```

## Citation

```bibtex
@inproceedings{hamdi2026fasttab,
  title     = {FastTab: A Fast Table Recognizer with a Tiny Recursive Module and 1D Transformers},
  author    = {Hamdi, Laziz and Tamasna, Amine and Boisson, Pascal and Paquet, Thierry},
  booktitle = {Document Analysis and Recognition -- ICDAR 2026},
  year      = {2026},
  doi       = {10.1007/978-3-032-36042-7_4}
}
```

## License

Apache 2.0, see [LICENSE](LICENSE).
