"""Evaluate a checkpoint on label-preserving corrupted copies of the test set."""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dataset/processed/vietnamese_retail"


def transform(image, condition):
    if condition == "dark":
        return cv2.convertScaleAbs(image, alpha=0.7, beta=-25)
    if condition == "bright":
        return cv2.convertScaleAbs(image, alpha=1.2, beta=25)
    if condition == "blur":
        return cv2.GaussianBlur(image, (5, 5), 0)
    if condition == "noise":
        noise = np.random.default_rng(42).normal(0, 15, image.shape)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if condition == "resize":
        h, w = image.shape[:2]
        return cv2.resize(cv2.resize(image, (w // 2, h // 2)), (w, h))
    raise ValueError(f"Unknown condition: {condition}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--condition", choices=["dark", "bright", "blur", "noise", "resize"], required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    target = ROOT / "dataset/derived/robustness" / args.condition
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(SOURCE, target)
    for path in (target / "test/images").iterdir():
        image = cv2.imread(str(path))
        cv2.imwrite(str(path), transform(image, args.condition))
    metrics = YOLO(str(args.weights)).val(data=str(target / "data.yaml"), split="test", device=args.device, plots=False)
    print(f"{args.condition}: mAP50={metrics.box.map50:.4f}, mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
