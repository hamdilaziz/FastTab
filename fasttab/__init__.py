"""FastTab: a fast table recognizer with a Tiny Recursive Module and 1D transformers."""

from fasttab.config import ExperimentConfig, load_config
from fasttab.structure import Cell, TableStructure

__version__ = "1.0.0"


def __getattr__(name):  # lazy: importing the package does not import torch
    if name in ("FastTab",):
        from fasttab.models import FastTab

        return FastTab
    if name in ("Predictor", "Trainer", "evaluate"):
        import fasttab.engine as engine

        return getattr(engine, name)
    raise AttributeError(name)


__all__ = ["Cell", "ExperimentConfig", "FastTab", "Predictor", "TableStructure", "Trainer", "evaluate", "load_config"]
