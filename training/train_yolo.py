"""Train a reproducible Ultralytics YOLO experiment for SMART_RETAIL_AI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import EXPERIMENTS


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "dataset/processed/vietnamese_retail/data.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="E1")
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--name", default=None)
    parser.add_argument("--project", type=Path, default=ROOT / "runs/smart_retail")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="CUDA device, for example 0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def build_train_kwargs(args: argparse.Namespace) -> dict:
    kwargs = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "patience": 20,
        "seed": args.seed,
        "deterministic": True,
        "project": str(args.project),
        "name": args.name,
    }
    if args.augment:
        kwargs.update({
            "hsv_h": 0.015,
            "hsv_s": 0.7,
            "hsv_v": 0.4,
            "degrees": 10.0,
            "translate": 0.1,
            "scale": 0.3,
            "fliplr": 0.5,
            "mosaic": 1.0,
            "close_mosaic": 10,
        })
    else:
        kwargs.update({
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.0,
            "scale": 0.0,
            "fliplr": 0.0,
            "flipud": 0.0,
            "mosaic": 0.0,
            "mixup": 0.0,
        })
    return kwargs


def validate_dataset(data_path: Path) -> dict:
    from ultralytics.data.utils import check_det_dataset

    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_path}. For E3 run "
            "`python training/prepare_clahe_dataset.py` first."
        )
    return check_det_dataset(str(data_path.resolve()), autodownload=False)


def main() -> None:
    args = build_parser().parse_args()
    experiment = EXPERIMENTS[args.experiment]
    args.model = experiment.model
    args.augment = experiment.augmentation
    if experiment.clahe:
        args.data = ROOT / "dataset/derived/vietnamese_retail_clahe/data.yaml"
    if args.name is None:
        args.name = f"{experiment.code}_{args.model.removesuffix('.pt')}"
    dataset = validate_dataset(args.data)
    print(f"Dataset: {args.data.resolve()}")
    print(f"Train images: {dataset['train']}")
    print(f"Validation images: {dataset['val']}")
    print(f"Test images: {dataset['test']}")
    print(f"Model: {args.model} | experiment: {args.name}")

    if args.dry_run:
        print("Dry run successful. No model was downloaded or trained.")
        return

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(**build_train_kwargs(args))


if __name__ == "__main__":
    main()
