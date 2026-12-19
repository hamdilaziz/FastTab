"""Typed experiment configuration.

A configuration is a tree of dataclasses, loaded from YAML. YAML files may inherit from
another file with ``_base_: other.yaml`` and every field can be overridden from the
command line with dotted keys (``--set train.lr=3e-5 model.recursion_steps=4``).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    root: str = "data/fintabnet"
    """Dataset root. Images live in ``<root>/<split>/`` and annotations in ``<root>/<split>.jsonl``."""
    train_split: str = "train"
    valid_split: str = "valid"
    test_split: str = "test"
    annotation_pattern: str = "{split}.jsonl"
    """Annotation file name, relative to ``root``. ``{split}`` is replaced by the split name."""
    image_pattern: str = "{split}"
    """Image directory, relative to ``root``."""
    scale: float = 1.0
    """Images are resized by this factor before entering the network (1.5 on PubTabNet / PubTables)."""
    max_side: int | None = None
    """Optional cap on the longest image side (after ``scale``)."""
    max_valid_samples: int | None = None
    """Evaluate on a random-but-fixed subset of the validation set during training (``None`` = all)."""
    num_workers: int = 4
    bucket_by_size: bool = True
    """Group images of similar size in the same batch to reduce padding."""
    # Text anonymisation (paper §4.1): hide the text with one of several methods.
    anonymize_prob: float = 0.0
    anonymize_methods: list[str] = field(
        default_factory=lambda: ["black", "blur", "pixelate", "median", "noise", "gray", "mean"]
    )


@dataclass
class ModelConfig:
    max_rows: int = 85
    max_cols: int = 30
    max_rowspan: int = 10
    max_colspan: int = 25
    # Encoder
    in_channels: int = 3
    encoder_channels: list[int] = field(default_factory=lambda: [32, 64, 128, 256, 512, 512])
    encoder_dsc_channels: list[int] = field(default_factory=lambda: [512, 512, 512, 1024])
    encoder_dropout: float = 0.5
    encoder_fp32_tail: bool = True
    """Run the deepest encoder blocks in fp32 under AMP (they overflow in fp16)."""
    # Tiny Recursive Module
    d_latent: int = 1024
    recursion_steps: int = 6
    # Lines head (axial 1D transformers)
    d_axis: int = 256
    axis_layers: int = 2
    axis_heads: int = 4
    axis_ff: int = 512
    axis_dropout: float = 0.1
    axis_max_len: int = 512
    count_hidden: int = 512
    line_margins: bool = False
    """``False``: the paper's parametrisation (lines are a cumsum of R softmax slots, y_0=0, y_R=1).
    ``True``: two extra slots predict the top/bottom (left/right) margins, so lines are in exact
    image coordinates. Useful when images are not tight table crops."""
    # Span head
    span_hidden: int = 512
    span_dropout: float = 0.1
    span_context_layers: int = 0
    """Number of transformer layers that let grid cells see each other before span classification
    (0 = paper; >0 is an extension, zero-initialised so it starts as the identity)."""

    @property
    def d_model(self) -> int:
        return self.encoder_dsc_channels[-1]


@dataclass
class LossConfig:
    w_count: float = 1.0
    w_lines: float = 100.0
    w_span: float = 2.0
    w_header: float = 1.0
    w_merge: float = 10.0
    """Up-weight of anchors that are merged cells (rowspan>1 or colspan>1)."""
    w_textcut: float = 0.05
    """Penalty for separators that cross text boxes (0 disables it)."""
    textcut_tau: float = 0.002
    textcut_margin: float = 0.0


@dataclass
class TrainConfig:
    output_dir: str = "runs/fasttab"
    init_from: str | None = None
    """Checkpoint used to initialise the weights (transfer learning). Shapes that differ are skipped."""
    resume: bool = True
    """Resume from ``output_dir/last.pt`` when it exists."""
    seed: int = 1234
    device: str = "auto"
    batch_size: int = 10
    eval_batch_size: int = 16
    grad_accum_steps: int = 1
    epochs: int = 30
    max_steps: int | None = None
    lr: float = 1e-5
    weight_decay: float = 1e-5
    warmup_steps: int = 1000
    min_lr_ratio: float = 0.01
    max_grad_norm: float = 1.0
    amp: str = "bf16"
    """``bf16``, ``fp16`` or ``none``. Ignored on CPU."""
    ema_decay: float = 0.0
    """Exponential moving average of the weights (0 disables it). The EMA weights are evaluated/saved."""
    # Teacher forcing of the separators for ROI generation (paper §3.4).
    teacher_forcing_start: float = 1.0
    teacher_forcing_end: float = 0.2
    teacher_forcing_steps: int = 20000
    line_noise_std: float = 0.01
    # Monitoring
    log_every: int = 50
    eval_every: int = 2000
    save_every: int = 1000
    metrics: list[str] = field(default_factory=lambda: ["S-TEDS"])
    monitor: str = "S-TEDS"
    wandb_project: str | None = None


@dataclass
class ExperimentConfig:
    name: str = "fasttab"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def _deep_update(base: dict, update: dict) -> dict:
    out = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def _load_yaml_tree(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    base = raw.pop("_base_", None)
    if base is None:
        return raw
    return _deep_update(_load_yaml_tree((path.parent / base).resolve()), raw)


def _build(cls: type, values: dict, where: str):
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(names)
    if unknown:
        raise KeyError(f"Unknown config key(s) in '{where}': {sorted(unknown)}. Valid: {sorted(names)}")
    kwargs = {}
    for name, value in values.items():
        default = getattr(cls(), name) if name in names else None
        if dataclasses.is_dataclass(default) and isinstance(value, dict):
            value = _build(type(default), value, f"{where}.{name}")
        elif isinstance(default, float) and isinstance(value, (int, str)) and not isinstance(value, bool):
            value = float(value)  # YAML 1.1 reads "3e-5" as a string
        kwargs[name] = value
    return cls(**kwargs)


def _parse_scalar(text: str) -> Any:
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            return float(value)  # "3e-5"
        except ValueError:
            pass
    return value


def apply_overrides(tree: dict, overrides: list[str] | None) -> dict:
    """Apply ``a.b.c=value`` overrides (values are parsed as YAML)."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got '{item}'")
        key, value = item.split("=", 1)
        node = tree
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_scalar(value)
    return tree


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> ExperimentConfig:
    tree = _load_yaml_tree(Path(path).resolve()) if path else {}
    tree = apply_overrides(tree, overrides)
    return _build(ExperimentConfig, tree, "config")


def config_from_dict(tree: dict) -> ExperimentConfig:
    return _build(ExperimentConfig, dict(tree), "config")


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
