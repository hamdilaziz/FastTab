"""High-level inference API.

>>> from fasttab import Predictor
>>> predictor = Predictor.from_checkpoint("runs/fintabnet/best.pt")
>>> table = predictor("table.png")
>>> table.to_html(), table.cell_boxes(*image.size)
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
from PIL import Image

from fasttab.checkpoint import load_model
from fasttab.config import ExperimentConfig
from fasttab.data.dataset import TableSample, collate_tables
from fasttab.data.transforms import resize_image, to_tensor
from fasttab.engine.evaluation import autocast_context
from fasttab.models import FastTab
from fasttab.structure import TableStructure


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class Predictor:
    def __init__(self, model: FastTab, cfg: ExperimentConfig, device: str | torch.device = "auto", amp: str = "none"):
        self.device = resolve_device(device) if isinstance(device, str) else device
        self.model = model.to(self.device).eval()
        self.cfg = cfg
        self.amp = amp

    @classmethod
    def from_checkpoint(cls, path: str | Path, cfg: ExperimentConfig | None = None, device: str = "auto",
                        amp: str = "none") -> Predictor:
        device_ = resolve_device(device)
        model, cfg = load_model(path, cfg, device_)
        return cls(model, cfg, device_, amp)

    def _prepare(self, image: Image.Image | str | Path) -> torch.Tensor:
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = resize_image(image.convert("RGB"), self.cfg.data.scale, self.cfg.data.max_side)
        return to_tensor(image)

    @torch.no_grad()
    def predict(self, images: Sequence[Image.Image | str | Path], batch_size: int = 8) -> list[TableStructure]:
        """Predict the structure of every image. Separators are normalised to the image size,
        so ``table.cell_boxes(width, height)`` gives pixel boxes in the original image."""
        results: list[TableStructure] = []
        for start in range(0, len(images), batch_size):
            chunk = [TableSample(self._prepare(im), filename=str(i)) for i, im in enumerate(images[start : start + batch_size])]
            batch = collate_tables(chunk)
            with autocast_context(self.device, self.amp):
                out = self.model(batch.images.to(self.device), batch.image_sizes.to(self.device))
            results.extend(self.model.decode(out))
        return results

    def __call__(self, image: Image.Image | str | Path) -> TableStructure:
        return self.predict([image])[0]

    def predict_iter(self, images: Iterable[Image.Image | str | Path], batch_size: int = 8):
        buffer = []
        for image in images:
            buffer.append(image)
            if len(buffer) == batch_size:
                yield from self.predict(buffer, batch_size)
                buffer = []
        if buffer:
            yield from self.predict(buffer, batch_size)
