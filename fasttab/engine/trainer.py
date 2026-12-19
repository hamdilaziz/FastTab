"""Training loop."""

from __future__ import annotations

import copy
import json
import logging
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fasttab.checkpoint import (
    convert_legacy_state_dict,
    is_legacy_checkpoint,
    load_state_dict_flexible,
    save_checkpoint,
)
from fasttab.config import ExperimentConfig, save_config
from fasttab.data import TableBatch, build_dataset, build_loader
from fasttab.engine.evaluation import autocast_context, evaluate
from fasttab.engine.predictor import resolve_device
from fasttab.losses import FastTabLoss
from fasttab.metrics import check_metric_names
from fasttab.models import FastTab

log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """Exponential moving average of the weights (buffers are copied)."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ema_v, v in zip(self.module.state_dict().values(), model.state_dict().values(), strict=True):
            if ema_v.dtype.is_floating_point:
                ema_v.lerp_(v.detach(), 1.0 - self.decay)
            else:
                ema_v.copy_(v)


def cosine_with_warmup(step: int, warmup: int, total: int, min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def parameter_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """No weight decay on biases, norms, embeddings and the latent init vector."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        embedding = name.endswith(("pos.weight", "emb.weight"))
        (no_decay if p.ndim <= 1 or embedding else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


class Trainer:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        tc = cfg.train
        check_metric_names(tc.metrics)
        set_seed(tc.seed)
        self.device = resolve_device(tc.device)
        self.out_dir = Path(tc.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, self.out_dir / "config.yaml")

        self.train_set = build_dataset(cfg, cfg.data.train_split, train=True)
        self.valid_set = build_dataset(cfg, cfg.data.valid_split, max_samples=cfg.data.max_valid_samples)
        self.train_loader = build_loader(cfg, self.train_set, tc.batch_size, train=True)
        self.valid_loader = build_loader(cfg, self.valid_set, tc.eval_batch_size, train=False)

        self.model = FastTab(cfg.model).to(self.device)
        if tc.init_from:
            self._init_weights(tc.init_from)
        self.ema = ModelEMA(self.model, tc.ema_decay) if tc.ema_decay > 0 else None
        m = cfg.model
        self.criterion = FastTabLoss(cfg.loss, m.max_rows, m.max_cols, m.max_rowspan, m.max_colspan, m.line_margins)
        self.optimizer = torch.optim.AdamW(parameter_groups(self.model, tc.weight_decay), lr=tc.lr)
        steps_per_epoch = math.ceil(len(self.train_loader) / tc.grad_accum_steps)
        self.total_steps = tc.max_steps or tc.epochs * steps_per_epoch
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda s: cosine_with_warmup(s, tc.warmup_steps, self.total_steps, tc.min_lr_ratio),
        )
        use_fp16 = self.device.type == "cuda" and tc.amp == "fp16"
        self.scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
        self.step = 0
        self.epoch = 0
        self.best = -math.inf
        if tc.resume and (self.out_dir / "last.pt").exists():
            self._resume(self.out_dir / "last.pt")
        self._wandb = None
        if tc.wandb_project:
            import wandb

            self._wandb = wandb.init(project=tc.wandb_project, name=cfg.name, config=cfg.to_dict(),
                                     dir=str(self.out_dir), resume="allow", id=cfg.name)

    # ------------------------------------------------------------------ state
    def _init_weights(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if is_legacy_checkpoint(ckpt):
            state = convert_legacy_state_dict(ckpt["model_state_dict"])
        else:
            state = ckpt.get("ema") or ckpt["model"]
        load_state_dict_flexible(self.model, state, strict=False)
        log.info("Initialised weights from %s", path)

    def _resume(self, path: Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        if self.ema is not None and ckpt.get("ema") is not None:
            self.ema.module.load_state_dict(ckpt["ema"])
        self.step, self.epoch, self.best = ckpt["step"], ckpt["epoch"], ckpt["best"]
        log.info("Resumed from %s (step %d, epoch %d, best %.4f)", path, self.step, self.epoch, self.best)

    def save(self, name: str) -> None:
        save_checkpoint(
            self.out_dir / name, self.cfg, self.model,
            ema=None if self.ema is None else self.ema.module.state_dict(),
            optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
            scaler=self.scaler.state_dict(), step=self.step, epoch=self.epoch, best=self.best,
        )

    @property
    def eval_model(self) -> FastTab:
        return self.ema.module if self.ema is not None else self.model

    # ------------------------------------------------------------------ teacher forcing
    def teacher_forcing_prob(self) -> float:
        tc = self.cfg.train
        progress = min(1.0, self.step / max(1, tc.teacher_forcing_steps))
        return tc.teacher_forcing_start + (tc.teacher_forcing_end - tc.teacher_forcing_start) * progress

    def teacher_lines(self, batch: TableBatch):
        """Ground-truth separators, with Gaussian noise on the internal ones (robustness to
        boundary errors at inference, paper §3.4)."""
        std = self.cfg.train.line_noise_std

        def perturb(lines, counts):
            if std <= 0:
                return lines
            k = torch.arange(lines.shape[1], device=lines.device)[None]
            internal = (k >= 1) & (k < counts[:, None])
            noisy = (lines + torch.randn_like(lines) * std * internal).clamp(0.0, 1.0)
            return torch.cummax(noisy, dim=1).values

        return (perturb(batch.row_lines, batch.n_rows), perturb(batch.col_lines, batch.n_cols),
                batch.n_rows, batch.n_cols)

    # ------------------------------------------------------------------ loop
    def train(self) -> dict[str, float]:
        tc = self.cfg.train
        log.info("FastTab: %.1fM parameters, %d train / %d valid tables, %d optimisation steps on %s",
                 self.model.count_parameters() / 1e6, len(self.train_set), len(self.valid_set),
                 self.total_steps, self.device)
        running: dict[str, list[float]] = defaultdict(list)
        timer = time.perf_counter()
        last_metrics: dict[str, float] = {}
        while self.step < self.total_steps:
            for holder in (self.train_loader.batch_sampler, self.train_set):
                if hasattr(holder, "set_epoch"):
                    holder.set_epoch(self.epoch)
            self.model.train()
            for i, batch in enumerate(self.train_loader):
                batch = batch.to(self.device)
                use_tf = random.random() < self.teacher_forcing_prob()
                with autocast_context(self.device, tc.amp):
                    out = self.model(batch.images, batch.image_sizes, self.teacher_lines(batch) if use_tf else None)
                loss, parts = self.criterion(out, batch)
                self.scaler.scale(loss / tc.grad_accum_steps).backward()
                running["loss"].append(float(loss))
                for key, value in parts.items():
                    running[key].append(float(value))
                if (i + 1) % tc.grad_accum_steps:
                    continue
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                if self.ema is not None:
                    self.ema.update(self.model)
                self.step += 1
                running["grad_norm"].append(float(grad_norm))

                if self.step % tc.log_every == 0:
                    stats = {k: float(np.mean(v)) for k, v in running.items()}
                    stats.update(lr=self.scheduler.get_last_lr()[0], teacher_forcing=self.teacher_forcing_prob(),
                                 it_per_s=tc.log_every / (time.perf_counter() - timer))
                    self._log("train", stats)
                    running.clear()
                    timer = time.perf_counter()
                if self.step % tc.eval_every == 0:
                    last_metrics = self.validate()
                    self.model.train()
                if self.step % tc.save_every == 0:
                    self.save("last.pt")
                if self.step >= self.total_steps:
                    break
            self.epoch += 1
        last_metrics = self.validate()
        self.save("last.pt")
        return last_metrics

    def validate(self) -> dict[str, float]:
        tc = self.cfg.train
        result = evaluate(self.eval_model, self.valid_loader, self.device, tc.metrics, amp=tc.amp,
                          workers=self.cfg.data.num_workers)
        self._log("valid", result.metrics)
        score = result.metrics.get(tc.monitor, -math.inf)
        if score > self.best:
            self.best = score
            self.save("best.pt")
            log.info("New best %s = %.4f (step %d)", tc.monitor, score, self.step)
        return result.metrics

    def _log(self, phase: str, stats: dict[str, float]) -> None:
        log.info("[%s step %d] %s", phase, self.step, " | ".join(f"{k}={v:.4g}" for k, v in stats.items()))
        with open(self.out_dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"phase": phase, "step": self.step, "epoch": self.epoch, **stats}) + "\n")
        if self._wandb is not None:
            self._wandb.log({f"{phase}/{k}": v for k, v in stats.items()}, step=self.step)
