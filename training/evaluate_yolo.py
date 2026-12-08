"""Evaluate a trained checkpoint on the held-out test split."""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "dataset/processed/vietnamese_retail/data.yaml")
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="test_evaluation")
    args = parser.parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    metrics = YOLO(str(args.weights)).val(
        data=str(args.data), split="test", imgsz=640, batch=16, device=args.device,
        project=str(ROOT / "reports/training"), name=args.name, plots=True,
    )
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
