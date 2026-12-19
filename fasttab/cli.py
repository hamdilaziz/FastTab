"""Command line interface: ``fasttab <command> --help``.

    fasttab synth     --out data/synth                      # toy dataset, ready to train on
    fasttab prepare   --labels labels.pkl --split train --images data/fintabnet/train --out data/fintabnet/train.jsonl
    fasttab train     --config configs/fintabnet.yaml [--set train.lr=3e-5 ...]
    fasttab evaluate  --checkpoint runs/fintabnet/best.pt --split test [--out preds.json]
    fasttab predict   --checkpoint best.pt images/ --out preds.json --draw overlays/
    fasttab convert   --checkpoint old/best_19.pt --config configs/fintabnet.yaml --out fintabnet.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

log = logging.getLogger("fasttab")


def _add_config_args(parser: argparse.ArgumentParser, required: bool = False) -> None:
    parser.add_argument("--config", "-c", required=required, help="YAML experiment config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. train.lr=3e-5 data.root=/data/fintabnet")


def _load_cfg(args):
    from fasttab.config import load_config

    return load_config(args.config, args.set) if args.config or args.set else None


# --------------------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------------------


def _prepare_one(item, image_dir: Path, token_scale: float, snap: bool):
    from PIL import Image

    from fasttab.data.annotations import build_record, validate_record

    filename, html = item
    try:
        with Image.open(image_dir / filename) as image:
            record = build_record(html, image.convert("RGB"), filename, token_scale=token_scale, snap=snap)
        errors = validate_record(record)
        return (record, None) if not errors else (None, f"{filename}: {'; '.join(errors)}")
    except Exception as exc:  # report and skip broken annotations
        return None, f"{filename}: {exc}"


def cmd_prepare(args) -> None:
    from tqdm import tqdm

    from fasttab.data.annotations import iter_raw_labels

    image_dir = Path(args.images)
    items = [(f, h) for f, h in iter_raw_labels(args.labels, args.split) if (image_dir / f).exists()]
    if args.limit:
        items = items[: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = partial(_prepare_one, image_dir=image_dir, token_scale=args.token_scale, snap=not args.no_snap)
    n_ok, errors = 0, []
    with open(out, "w", encoding="utf-8") as f:
        if args.workers > 1:
            with ProcessPoolExecutor(args.workers) as pool:
                results = pool.map(work, items, chunksize=32)
                for record, error in tqdm(results, total=len(items), desc=f"prepare {args.split}"):
                    n_ok += _write(f, record, error, errors)
        else:
            for item in tqdm(items, desc=f"prepare {args.split}"):
                n_ok += _write(f, *work(item), errors)
    if errors:
        Path(str(out) + ".errors.txt").write_text("\n".join(errors), encoding="utf-8")
    log.info("Wrote %d records to %s (%d skipped)", n_ok, out, len(errors))


def _write(f, record, error, errors) -> int:
    if record is None:
        errors.append(error)
        return 0
    f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return 1


# --------------------------------------------------------------------------------------
# synth
# --------------------------------------------------------------------------------------


def cmd_synth(args) -> None:
    from fasttab.data.synthetic import write_synthetic_dataset

    splits = {"train": args.train, "valid": args.valid, "test": args.test}
    root = write_synthetic_dataset(args.out, splits, seed=args.seed)
    for split in splits:
        cmd_prepare(argparse.Namespace(
            labels=str(root / f"raw_{split}.jsonl"), split=split, images=str(root / split),
            out=str(root / f"{split}.jsonl"), token_scale=1.0, no_snap=False, workers=1, limit=None,
        ))
    log.info("Synthetic dataset ready in %s. Try: fasttab train -c configs/synthetic.yaml", root)


# --------------------------------------------------------------------------------------
# train / evaluate / predict / convert
# --------------------------------------------------------------------------------------


def cmd_train(args) -> None:
    from fasttab.engine import Trainer

    metrics = Trainer(_load_cfg(args)).train()
    print(json.dumps(metrics, indent=2))


def cmd_evaluate(args) -> None:
    from fasttab.checkpoint import load_model
    from fasttab.data import build_dataset, build_loader
    from fasttab.engine import evaluate
    from fasttab.engine.predictor import resolve_device

    device = resolve_device(args.device)
    model, cfg = load_model(args.checkpoint, _load_cfg(args), device)
    if args.data_root:
        cfg.data.root = args.data_root
    metrics = args.metrics or cfg.train.metrics
    dataset = build_dataset(cfg, args.split, max_samples=args.limit)
    loader = build_loader(cfg, dataset, args.batch_size, train=False)
    result = evaluate(model, loader, device, metrics, amp=args.amp, workers=cfg.data.num_workers,
                      keep_predictions=bool(args.out))
    print(json.dumps(result.metrics, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        payload = {"metrics": result.metrics, "predictions": result.per_sample}
        Path(args.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")
        log.info("Saved %d predictions to %s", len(result.per_sample), args.out)


def cmd_predict(args) -> None:
    from PIL import Image

    from fasttab.data.dataset import IMAGE_EXTENSIONS
    from fasttab.engine import Predictor
    from fasttab.engine.evaluation import prediction_record
    from fasttab.visualization import draw_structure

    paths: list[Path] = []
    for item in args.inputs:
        p = Path(item)
        paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTENSIONS) if p.is_dir() else [p]
    predictor = Predictor.from_checkpoint(args.checkpoint, _load_cfg(args), device=args.device, amp=args.amp)
    results = {}
    draw_dir = Path(args.draw) if args.draw else None
    if draw_dir:
        draw_dir.mkdir(parents=True, exist_ok=True)
    for path, table in zip(paths, predictor.predict_iter(paths, args.batch_size), strict=True):
        results[path.name] = prediction_record(table)
        if draw_dir:
            with Image.open(path) as image:
                draw_structure(image, table).save(draw_dir / f"{path.stem}.png")
    text = json.dumps(results, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        log.info("Saved %d predictions to %s", len(results), args.out)
    else:
        print(text)


def cmd_convert(args) -> None:
    from fasttab.checkpoint import load_model, save_checkpoint

    model, cfg = load_model(args.checkpoint, _load_cfg(args))
    save_checkpoint(args.out, cfg, model)
    log.info("Converted %s -> %s (%.1fM parameters)", args.checkpoint, args.out, model.count_parameters() / 1e6)


def cmd_info(args) -> None:
    from fasttab.models import FastTab

    cfg = _load_cfg(args)
    from fasttab.config import ExperimentConfig

    cfg = cfg or ExperimentConfig()
    model = FastTab(cfg.model)
    print(json.dumps(cfg.to_dict(), indent=2))
    print(f"parameters: {model.count_parameters() / 1e6:.2f}M")


# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fasttab", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="build training records (separators, spans) from tokenised HTML labels")
    p.add_argument("--labels", required=True, help="labels.pkl ({'ground_truth': {split: {file: {'text': html}}}}) or .jsonl")
    p.add_argument("--split", default="train")
    p.add_argument("--images", required=True, help="directory with the images of this split")
    p.add_argument("--out", required=True, help="output .jsonl")
    p.add_argument("--token-scale", type=float, default=1.0, help="pixels per location-token unit")
    p.add_argument("--no-snap", action="store_true", help="skip the global DP snapping pass (faster)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("synth", help="generate a small synthetic dataset (for tests and demos)")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--train", type=int, default=512)
    p.add_argument("--valid", type=int, default=64)
    p.add_argument("--test", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("train", help="train a model")
    _add_config_args(p, required=True)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="evaluate a checkpoint on an annotated split")
    p.add_argument("--checkpoint", required=True)
    _add_config_args(p)
    p.add_argument("--split", default="test")
    p.add_argument("--data-root", help="override data.root")
    p.add_argument("--metrics", nargs="*", help="e.g. S-TEDS GriTS_Top (default: the config's)")
    p.add_argument("--batch-size", type=int, default=11, help="11 is the paper's speed protocol")
    p.add_argument("--limit", type=int, help="evaluate a fixed random subset")
    p.add_argument("--amp", default="none", choices=["none", "bf16", "fp16"])
    p.add_argument("--device", default="auto")
    p.add_argument("--out", help="save metrics and per-table predictions as JSON")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("predict", help="predict the structure of table images")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("inputs", nargs="+", help="image files or directories")
    _add_config_args(p)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--amp", default="none", choices=["none", "bf16", "fp16"])
    p.add_argument("--device", default="auto")
    p.add_argument("--out", help="JSON output (stdout if omitted)")
    p.add_argument("--draw", help="directory where overlays of the predicted cells are written")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("convert", help="convert a checkpoint of the original exploration code")
    p.add_argument("--checkpoint", required=True)
    _add_config_args(p, required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("info", help="print the resolved config and the parameter count")
    _add_config_args(p)
    p.set_defaults(func=cmd_info)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
