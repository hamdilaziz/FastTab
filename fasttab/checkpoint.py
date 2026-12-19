"""Checkpoint I/O, model construction and conversion of the original exploration checkpoints."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import torch

from fasttab.config import ExperimentConfig, ModelConfig, config_from_dict
from fasttab.models import FastTab

log = logging.getLogger(__name__)

# Original code (VisionTRMTable) -> this implementation.
_LEGACY_RENAMES = [
    (re.compile(r"^z0$"), "recursion.z0"),
    (re.compile(r"^trm\."), "recursion."),
    (re.compile(r"^lines\.(row|col)_ctx\.pos\.pe\.weight$"), r"lines.\1_ctx.pos.weight"),
]
_LEGACY_DROP = re.compile(r"^encoder\.feature_updater\.")


def convert_legacy_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename the parameters of a checkpoint produced by the exploration code
    (``OCR/document_OCR/TRM``) so it loads in :class:`FastTab` with ``line_margins=False``."""
    out = {}
    for key, value in state.items():
        key = key.removeprefix("module.")
        if _LEGACY_DROP.match(key):
            continue
        for pattern, replacement in _LEGACY_RENAMES:
            key = pattern.sub(replacement, key)
        out[key] = value
    return out


def is_legacy_checkpoint(ckpt: dict[str, Any]) -> bool:
    return "model_state_dict" in ckpt and "config" not in ckpt


def save_checkpoint(path: str | Path, cfg: ExperimentConfig, model: torch.nn.Module, **extra: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": cfg.to_dict(), "model": model.state_dict(), **extra}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # atomic: an interrupted save never corrupts the previous checkpoint


def load_state_dict_flexible(model: torch.nn.Module, state: dict[str, torch.Tensor], strict: bool = True) -> None:
    """Load weights; with ``strict=False`` tensors whose shape differs are skipped (transfer learning
    between datasets with different grid caps)."""
    if strict:
        model.load_state_dict(state, strict=True)
        return
    own = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    skipped = sorted(set(state) - set(compatible))
    missing = sorted(set(own) - set(compatible))
    model.load_state_dict(compatible, strict=False)
    log.info("Loaded %d tensors (%d skipped, %d left at initialisation)", len(compatible), len(skipped), len(missing))
    for key in skipped[:10]:
        log.info("  skipped: %s", key)


def load_model(
    path: str | Path,
    cfg: ExperimentConfig | None = None,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> tuple[FastTab, ExperimentConfig]:
    """Build a model from a checkpoint.

    New checkpoints embed their configuration. Original (legacy) checkpoints do not: pass the
    ``cfg`` matching the dataset they were trained on (grid caps), e.g. ``configs/fintabnet.yaml``.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if is_legacy_checkpoint(ckpt):
        if cfg is None:
            raise ValueError(f"{path} is a legacy checkpoint: a config with the matching grid caps is required.")
        cfg.model.line_margins = False
        cfg.model.span_context_layers = 0
        state = convert_legacy_state_dict(ckpt["model_state_dict"])
    else:
        cfg = cfg or config_from_dict(ckpt["config"])
        if cfg is not None and ckpt.get("config"):
            cfg.model = config_from_dict(ckpt["config"]).model  # architecture always comes from the checkpoint
        state = ckpt["ema"] if use_ema and ckpt.get("ema") is not None else ckpt["model"]
    model = FastTab(cfg.model)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), cfg


def build_model(cfg: ModelConfig) -> FastTab:
    return FastTab(cfg)
